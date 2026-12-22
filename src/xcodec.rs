//! v0.4 tensor coding: delta against a base of any supported format, optional low-rank
//! prediction, and exponent coding without a base.
//!
//! Delta payload:  target fmt | coded fmt | base fmt | flags | [low-rank factors] | chunks
//! Exponent payload: target fmt | coded fmt | chunks
//! "Coded fmt" is narrower than the target's when a fp32 tensor only holds bf16 or fp16 values.

use crate::fmt::{half_step, narrow_exact, ord, predict, El, Fmt};
use crate::lowrank::{self, LowRank, MAX_K};
use crate::{encode_tokens16, get_blob, get_u16, get_u32, pack_chunks, par_map, put_u16, put_u32, unpack_chunks, BitR, BitW, Buf, Res, TokHead, CHUNK};

const FLAG_LOWRANK: u8 = 1;
const XSYM: usize = 31 + 28 * 4;
const FCTX: usize = 64; // contexts for low-rank factor magnitudes

/// Delta to (token, extra bits, extra bit count). |d| <= 15 exact; above, sign, bit length and
/// the bit after the leading one, with the remaining bits stored as they are.
#[inline(always)]
fn tok(d: i64) -> (u8, u32, u32) {
    let a = d.unsigned_abs() as u32;
    if a <= 15 { return ((d + 15) as u8, 0, 0); }
    let k = 32 - a.leading_zeros(); // 5..=32
    let sub = (a >> (k - 2)) & 1;
    ((31 + (k - 5) * 4 + sub * 2 + (d < 0) as u32) as u8, a & ((1 << (k - 2)) - 1), k - 2)
}
#[inline(always)]
fn untok(s: u8, bits: &mut BitR) -> i64 {
    if s < 31 { return s as i64 - 15; }
    let s = s as u32 - 31;
    let k = 5 + (s >> 2);
    let a = (1i64 << (k - 1)) | (((s >> 1) & 1) as i64) << (k - 2) | bits.get(k - 2) as i64;
    if s & 1 == 1 { -a } else { a }
}

/// One delta stream: tokens with a table per context, then the extra bits.
fn put_stream(out: &mut Vec<u8>, toks: &[u8], ctx: &[u16], nctx: usize, extra: BitW) {
    encode_tokens16(out, toks, ctx, nctx, XSYM);
    let b = extra.finish();
    put_u32(out, b.len() as u32);
    out.extend_from_slice(&b);
}

/// Everything needed to predict a target weight from its base weight.
struct Pred<'a> { f: Fmt, bf: Fmt, base: Src<'a>, lr: Option<&'a LowRank>, fine: bool }
#[derive(Clone, Copy)]
pub enum Src<'a> { H(&'a [u16]), W(&'a [u32]) }
impl Src<'_> {
    pub fn len(&self) -> usize { match self { Src::H(x) => x.len(), Src::W(x) => x.len() } }
    #[inline(always)]
    pub fn at(&self, i: usize) -> u32 { match self { Src::H(x) => x[i] as u32, Src::W(x) => x[i] } }
    fn of(buf: &Buf, f: Fmt) -> Option<Src<'_>> {
        match (buf, f) { (Buf::W(v), Fmt::BF16 | Fmt::F16) => Some(Src::H(v)), (Buf::D(v), Fmt::F32) => Some(Src::W(v)), _ => None }
    }
}

impl<'a> Pred<'a> {
    fn new(f: Fmt, bf: Fmt, base: Src<'a>, lr: Option<&'a LowRank>) -> Self {
        // the position in the rounding cell only tells something if the prediction is finer than the target
        Pred { f, bf, base, lr, fine: lr.is_some() || bf.mant() > f.mant() }
    }
    fn nctx(&self) -> usize { if self.fine { 2048 } else { 256 } }
    /// Predicted values and contexts for elements lo..lo + refs.len().
    fn fill(&self, lo: usize, refs: &mut [u32], ctx: &mut [u16]) { self.fill_row(lo, self.lr.map_or(0, |l| lo / l.n), refs, ctx) }
    /// As `fill`, with the first element on row `lrow` of the low-rank prediction.
    fn fill_row(&self, lo: usize, lrow: usize, refs: &mut [u32], ctx: &mut [u16]) {
        let (f, bf) = (self.f, self.bf);
        if f == bf && self.lr.is_none() {
            for i in 0..refs.len() { let r = self.base.at(lo + i); refs[i] = r; ctx[i] = f.exp(r) as u16; }
            return;
        }
        // written out per format so each loop is compiled for one conversion
        macro_rules! go { ($f:expr, $d:expr, $lo:expr, $r:expr, $c:expr) => { for i in 0..$r.len() {
            let (r, fr) = predict($f, bf.to_f32(self.base.at($lo + i)), $d(i));
            $r[i] = r;
            $c[i] = if self.fine { ($f.exp(r) * 8 + fr) as u16 } else { $f.exp(r) as u16 };
        } } }
        macro_rules! each { ($d:expr, $lo:expr, $r:expr, $c:expr) => { match f { Fmt::BF16 => go!(Fmt::BF16, $d, $lo, $r, $c), Fmt::F16 => go!(Fmt::F16, $d, $lo, $r, $c), Fmt::F32 => go!(Fmt::F32, $d, $lo, $r, $c) } } }
        match self.lr {
            None => each!(|_| 0.0, lo, refs, ctx),
            Some(l) => {
                let mut row = vec![0f32; l.n];
                for (k, (r, c)) in refs.chunks_mut(l.n).zip(ctx.chunks_mut(l.n)).enumerate() {
                    l.row(lrow + k, &mut row);
                    let at = lo + k * l.n;
                    each!(|i: usize| row[i], at, r, c);
                }
            }
        }
    }
}

/// Signed distance from prediction to target, positive when moving away from zero.
#[inline(always)]
fn dist<E: El>(t: u32, r: u32) -> i64 { let d = ord::<E>(t) - ord::<E>(r); if r >> (E::BITS - 1) != 0 { -d } else { d } }
/// Inverse of `dist`: the weight d steps from r. Moving away from zero is adding to the magnitude
/// bits; only a step across zero changes the sign (-0 and +0 are one step apart).
#[inline(always)]
fn step<E: El>(r: u32, d: i64) -> u32 {
    let h = 1u32 << (E::BITS - 1);
    let x = (r & (h - 1)) as i64 + d;
    if x >= 0 { (r & h) | (x as u32 & (h - 1)) } else { ((r ^ h) & h) | (!x as u32 & (h - 1)) }
}

fn chunk_len(lr: Option<(usize, usize)>) -> usize { match lr { Some((_, n)) => (CHUNK / n).max(1) * n, None => CHUNK } }

fn encode_chunks<E: El>(t: &[E], p: &Pred) -> Vec<u8> {
    let cl = chunk_len(p.lr.map(|l| (l.m, l.n)));
    pack_chunks(par_map(t.len().div_ceil(cl), |i| {
        let lo = i * cl;
        let t = &t[lo..(lo + cl).min(t.len())];
        let (mut refs, mut ctx, mut toks) = (vec![0u32; t.len()], vec![0u16; t.len()], vec![0u8; t.len()]);
        p.fill(lo, &mut refs, &mut ctx);
        let mut bits = BitW::new();
        for i in 0..t.len() { let (s, ev, eb) = tok(dist::<E>(t[i].get(), refs[i])); toks[i] = s; bits.put(ev, eb); }
        let mut out = Vec::new();
        put_stream(&mut out, &toks, &ctx, p.nctx(), bits);
        out
    }))
}

fn decode_chunks<E: El>(data: &[u8], nel: usize, p: &Pred) -> Res<Vec<E>> {
    let cl = chunk_len(p.lr.map(|l| (l.m, l.n)));
    unpack_chunks(data, nel, cl, |d, lo, out: &mut [E]| {
        let mut pos = 0;
        let h = TokHead::read(d, &mut pos, p.nctx(), XSYM)?;
        let mut bits = BitR::new(get_blob(d, &mut pos)?);
        if p.f == p.bf && p.lr.is_none() {
            // one loop per format, so the format is not looked up for every weight
            macro_rules! go { ($f:expr, $b:expr) => {{
                let b = &$b[lo..lo + out.len()];
                h.decode(b.len(), |i| $f.exp(b[i] as u32) as usize, |i, s| { out[i] = E::put(step::<E>(b[i] as u32, untok(s, &mut bits))); })
            }} }
            return match (p.f, p.base) {
                (Fmt::BF16, Src::H(b)) => go!(Fmt::BF16, b),
                (Fmt::F16, Src::H(b)) => go!(Fmt::F16, b),
                (_, Src::W(b)) => go!(Fmt::F32, b),
                _ => Err("bad format".into()),
            };
        }
        let (mut refs, mut ctx) = (vec![0u32; out.len()], vec![0u16; out.len()]);
        p.fill(lo, &mut refs, &mut ctx);
        h.decode(out.len(), |i| ctx[i] as usize, |i, s| { out[i] = E::put(step::<E>(refs[i], untok(s, &mut bits))); })
    })
}

// ------------------------------------------------------------------ low-rank factors

/// Context per component: how large its entries are, in quarter octaves.
fn comp_ctx(x: impl Iterator<Item = i32>) -> u8 {
    let (mut s, mut n) = (0f64, 0u32);
    for v in x { s += v as f64 * v as f64; n += 1; }
    if s == 0.0 { return 0; }
    (((s / n as f64).log2() * 1.5) as i32 + 4).clamp(1, FCTX as i32 - 1) as u8
}

fn put_factors(out: &mut Vec<u8>, l: &LowRank) {
    put_u32(out, l.m as u32); put_u32(out, l.n as u32); put_u16(out, l.k as u16); put_u32(out, l.step.to_bits());
    let cu: Vec<u8> = (0..l.k).map(|c| comp_ctx((0..l.m).map(|i| l.u[i * l.k + c]))).collect();
    let cv: Vec<u8> = l.v.chunks(l.n).map(|r| comp_ctx(r.iter().copied())).collect();
    out.extend_from_slice(&cu); out.extend_from_slice(&cv);
    let (mut toks, mut ctx, mut bits) = (Vec::new(), Vec::new(), BitW::new());
    for (i, &x) in l.u.iter().enumerate() { let (s, ev, eb) = tok(x as i64); toks.push(s); ctx.push(cu[i % l.k] as u16); bits.put(ev, eb); }
    for (i, &x) in l.v.iter().enumerate() { let (s, ev, eb) = tok(x as i64); toks.push(s); ctx.push(cv[i / l.n] as u16); bits.put(ev, eb); }
    put_stream(out, &toks, &ctx, FCTX, bits);
}

fn get_factors(d: &[u8], p: &mut usize, nel: usize) -> Res<LowRank> {
    let (m, n, k) = (get_u32(d, p)? as usize, get_u32(d, p)? as usize, get_u16(d, p)? as usize);
    let step = f32::from_bits(get_u32(d, p)?);
    if m == 0 || n == 0 || m.checked_mul(n) != Some(nel) || k == 0 || k > MAX_K || k > m.min(n) || !step.is_finite() { return Err("bad low-rank header".into()); }
    let c = d.get(*p..*p + 2 * k).ok_or("truncated")?; *p += 2 * k;
    if c.iter().any(|&x| x as usize >= FCTX) { return Err("bad low-rank header".into()); }
    let h = TokHead::read(d, p, FCTX, XSYM)?;
    let mut bits = BitR::new(get_blob(d, p)?);
    let (mut u, mut v) = (vec![0i32; m * k], vec![0i32; k * n]);
    let nu = m * k;
    h.decode(nu + k * n, |i| if i < nu { c[i % k] as usize } else { c[k + (i - nu) / n] as usize },
             |i, s| { let x = untok(s, &mut bits) as i32; if i < nu { u[i] = x } else { v[i - nu] = x } })?;
    Ok(LowRank::new(m, n, k, step, u, v))
}

/// Estimated size in bits of coding `t` with prediction `p`, from a sample of its rows.
/// `at[i]` is the tensor row that row i of the low-rank prediction stands for.
fn estimate<E: El>(t: &[E], p: &Pred, n: usize, at: &[usize]) -> f64 {
    let m = at.len();
    let every = (m * n / 1_000_000).max(1);
    let rows: Vec<usize> = (0..m).step_by(every).collect();
    let nc = p.nctx();
    let parts = rows.len().min(4);
    let res = par_map(parts, |q| {
        let (mut cnt, mut extra) = (vec![0u32; nc * XSYM], 0u64);
        let (mut refs, mut ctx) = (vec![0u32; n], vec![0u16; n]);
        for &r in rows.iter().skip(q).step_by(parts) {
            let o = at[r] * n;
            p.fill_row(o, r, &mut refs, &mut ctx);
            for j in 0..n { let (s, _, eb) = tok(dist::<E>(t[o + j].get(), refs[j])); cnt[ctx[j] as usize * XSYM + s as usize] += 1; extra += eb as u64; }
        }
        (cnt, extra)
    });
    let mut bits = 0f64;
    let mut cnt = vec![0u64; nc * XSYM];
    for (c, e) in res { bits += e as f64; for (a, b) in cnt.iter_mut().zip(c) { *a += b as u64; } }
    for c in cnt.chunks(XSYM) {
        let tot: u64 = c.iter().sum();
        for &x in c { if x > 0 { bits -= x as f64 * (x as f64 / tot as f64).log2(); } }
    }
    bits * m as f64 / rows.len() as f64
}

// ------------------------------------------------------------------ tensor level

/// A fp32 tensor that only holds bf16 or fp16 values can be coded as such without loss.
fn narrowed(t: &[u32]) -> Option<(Fmt, Vec<u16>)> {
    [Fmt::BF16, Fmt::F16].into_iter().find_map(|f| {
        if t.iter().take(4096).any(|&u| narrow_exact(u, f).is_none()) { return None; }
        t.iter().map(|&u| narrow_exact(u, f)).collect::<Option<Vec<u16>>>().map(|v| (f, v))
    })
}
fn widen(f: Fmt, v: Vec<u16>) -> Vec<u32> { v.into_iter().map(|x| f.to_f32(x as u32).to_bits()).collect() }

fn delta_payload<E: El>(tf: Fmt, f: Fmt, t: &[E], bf: Fmt, b: Src, rows: usize) -> Vec<u8> {
    let head = |flags: u8| vec![tf as u8, f as u8, bf as u8, flags];
    let p = Pred::new(f, bf, b, None);
    let mut out = head(0);
    out.extend_from_slice(&encode_chunks(t, &p));
    // very large tables (embeddings) are left out to bound memory use
    if rows < 64 || t.len() % rows != 0 || t.len() > 100 << 20 { return out; }
    let (m, n) = (rows, t.len() / rows);
    let diff = |i: usize| -> f32 {
        let d = f.to_f32(t[i].get()) - bf.to_f32(b.at(i));
        if d.is_finite() { d } else { 0.0 }
    };
    if !lowrank::looks_low_rank(&|i, j| diff(i * n + j), m, n) { return out; }
    let fill = |g: &(dyn Fn(usize) -> f32 + Sync)| -> Vec<f32> { par_map(m, |i| (i * n..(i + 1) * n).map(g).collect::<Vec<f32>>()).concat() };
    let d = fill(&diff);
    let h = fill(&|i| half_step(f, t[i].get()));
    let cost = |l: &LowRank, rows: &[usize]| -> f64 {
        let mut fb = Vec::new();
        put_factors(&mut fb, l);
        fb.len() as f64 * 8.0 + estimate(t, &Pred::new(f, bf, b, Some(l)), n, rows)
    };
    if let Some((l, c)) = lowrank::fit(&d, &h, m, n, out.len() as f64 * 8.0, &cost) {
        if std::env::var("WDELTA_PROF").is_ok() { eprintln!("  low rank: {m} x {n}, rank {}, {:.2}% -> about {:.2}%", l.k, 100.0 * out.len() as f64 / (t.len() * f.size()) as f64, c / 8.0 / (t.len() * f.size()) as f64 * 100.0); }
        if c / 8.0 < out.len() as f64 {
            let mut o = head(FLAG_LOWRANK);
            put_factors(&mut o, &l);
            o.extend_from_slice(&encode_chunks(t, &Pred::new(f, bf, b, Some(&l))));
            if o.len() < out.len() { return o; }
        }
    }
    out
}

/// Encode tensor `t` against `b`. `rows` is the tensor's first dimension.
pub fn encode_xdelta(tf: Fmt, t: &Buf, bf: Fmt, b: &Buf, rows: usize) -> Option<Vec<u8>> {
    let (mut b, mut bf) = (Src::of(b, bf)?, bf);
    let nb; // a widened base is narrowed too, so equal weights compare as equal
    if let Src::W(x) = b { if let Some((f, v)) = narrowed(x) { nb = v; b = Src::H(&nb); bf = f; } }
    // the decoder narrows the base the same way, so it needs no extra information
    Some(match t {
        Buf::W(v) => delta_payload(tf, tf, v, bf, b, rows),
        Buf::D(v) => match narrowed(v) { Some((f, v)) => delta_payload(tf, f, &v, bf, b, rows), None => delta_payload(tf, tf, v, bf, b, rows) },
        Buf::B(_) => return None,
    })
}

pub fn decode_xdelta(d: &[u8], b: &Buf, nbytes: u64) -> Res<Buf> {
    let h = d.get(..4).ok_or("truncated")?;
    let f = |x| Fmt::of_u8(x).ok_or("bad format");
    let (tf, cf, bf, flags) = (f(h[0])?, f(h[1])?, f(h[2])?, h[3]);
    if cf != tf && tf != Fmt::F32 || flags > 1 { return Err("bad delta header".into()); }
    let nb;
    let b = match (Src::of(b, bf), b) {
        (Some(s), _) => s,
        (None, Buf::D(x)) => {
            nb = x.iter().map(|&u| narrow_exact(u, bf)).collect::<Option<Vec<u16>>>().ok_or("base format mismatch")?;
            Src::H(&nb)
        }
        _ => return Err("base format mismatch".into()),
    };
    if (b.len() * tf.size()) as u64 != nbytes { return Err("damaged record".into()); }
    let mut p = 4;
    let lr = if flags & FLAG_LOWRANK != 0 { Some(get_factors(d, &mut p, b.len())?) } else { None };
    let pr = Pred::new(cf, bf, b, lr.as_ref());
    Ok(match (tf, cf) {
        (Fmt::F32, Fmt::F32) => Buf::D(decode_chunks::<u32>(&d[p..], b.len(), &pr)?),
        (Fmt::F32, _) => Buf::D(widen(cf, decode_chunks::<u16>(&d[p..], b.len(), &pr)?)),
        _ => Buf::W(decode_chunks::<u16>(&d[p..], b.len(), &pr)?),
    })
}

/// Without a base: code the exponent, store sign and mantissa as they are.
fn exp_chunks<E: El>(f: Fmt, t: &[E]) -> Vec<u8> {
    let m = f.mant();
    pack_chunks(par_map(t.len().div_ceil(CHUNK), |i| {
        let t = &t[i * CHUNK..((i + 1) * CHUNK).min(t.len())];
        let toks: Vec<u8> = t.iter().map(|x| f.exp(x.get()) as u8).collect();
        let mut bits = BitW::new();
        for x in t { let u = x.get(); bits.put((u & ((1 << m) - 1)) | (u >> (E::BITS - 1)) << m, m + 1); }
        let mut out = Vec::new();
        encode_tokens16(&mut out, &toks, &vec![0; t.len()], 1, 256);
        let b = bits.finish();
        put_u32(&mut out, b.len() as u32); out.extend_from_slice(&b);
        out
    }))
}
fn unexp_chunks<E: El>(f: Fmt, d: &[u8], nel: usize) -> Res<Vec<E>> {
    let m = f.mant();
    unpack_chunks(d, nel, CHUNK, |d, _, out: &mut [E]| {
        let mut p = 0;
        let h = TokHead::read(d, &mut p, 1, 256)?;
        let b = get_blob(d, &mut p)?;
        if (b.len() as u64) * 8 < out.len() as u64 * (m as u64 + 1) { return Err("short mantissa stream".into()); }
        let mut bits = BitR::new(b);
        h.decode(out.len(), |_| 0, |i, s| { let x = bits.get(m + 1); out[i] = E::put((x >> m) << (E::BITS - 1) | (s as u32) << m | (x & ((1 << m) - 1))); })
    })
}
pub fn encode_xexp(tf: Fmt, t: &Buf) -> Option<Vec<u8>> {
    let (cf, c) = match t {
        Buf::W(v) => (tf, exp_chunks(tf, v)),
        Buf::D(v) => match narrowed(v) { Some((f, v)) => (f, exp_chunks(f, &v)), None => (tf, exp_chunks(tf, v)) },
        Buf::B(_) => return None,
    };
    Some([&[tf as u8, cf as u8][..], &c].concat())
}
pub fn decode_xexp(d: &[u8], nbytes: u64) -> Res<Buf> {
    let h = d.get(..2).ok_or("truncated")?;
    let (tf, cf) = (Fmt::of_u8(h[0]).ok_or("bad format")?, Fmt::of_u8(h[1]).ok_or("bad format")?);
    if cf != tf && tf != Fmt::F32 || nbytes % tf.size() as u64 != 0 { return Err("bad exponent header".into()); }
    let nel = (nbytes / tf.size() as u64) as usize;
    if nel > d.len() { return Err("damaged record".into()); } // at least one byte per weight is stored
    Ok(match (tf, cf) {
        (Fmt::F32, Fmt::F32) => Buf::D(unexp_chunks::<u32>(cf, &d[2..], nel)?),
        (Fmt::F32, _) => Buf::D(widen(cf, unexp_chunks::<u16>(cf, &d[2..], nel)?)),
        _ => Buf::W(unexp_chunks::<u16>(cf, &d[2..], nel)?),
    })
}

#[cfg(test)]
#[path = "xcodec_tests.rs"]
mod tests;
