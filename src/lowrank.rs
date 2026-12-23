//! Low-rank prediction of a fine-tune's change.
//!
//! Merging a LoRA adapter (or removing a direction, "abliteration") changes a weight matrix by
//! U * V with few columns in U. Given that product, almost every fine-tuned weight can be computed
//! from the base weight, and only rare off-by-one rounding errors remain to be coded.
//!
//! The factors are not in the file, only the rounded result is. Rounding tells us an interval that
//! contains each true change, so the fit alternates between (1) the best rank-k matrix and
//! (2) moving every entry back into its interval. This recovers the factors far better than a
//! plain SVD of the rounded difference.
//!
//! `LowRank::row` is used by the decoder and is deterministic: a fixed order of plain IEEE
//! additions and multiplications. Fitting only runs in the encoder and need not be.

use crate::par_map;

pub struct LowRank { pub m: usize, pub n: usize, pub k: usize, pub step: f32, pub u: Vec<i32>, pub v: Vec<i32>, vf: Vec<f32> }

impl LowRank {
    /// u is m x k, v is k x n, both row-major integers in units of `step`.
    pub fn new(m: usize, n: usize, k: usize, step: f32, u: Vec<i32>, v: Vec<i32>) -> LowRank {
        let vf = v.iter().map(|&x| x as f32 * step).collect();
        LowRank { m, n, k, step, u, v, vf }
    }
    /// Predicted change of row i.
    pub fn row(&self, i: usize, out: &mut [f32]) {
        let mut uf = [0f32; MAX_K];
        for (a, &x) in uf.iter_mut().zip(&self.u[i * self.k..(i + 1) * self.k]) { *a = x as f32 * self.step; }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") { return unsafe { row_avx2(&uf[..self.k], &self.vf, self.n, out) }; }
        row_any(&uf[..self.k], &self.vf, self.n, out)
    }
}

pub const MAX_K: usize = 256;

#[inline(always)]
fn row_any(uf: &[f32], vf: &[f32], n: usize, out: &mut [f32]) {
    const T: usize = 1024; // column tile, so the needed part of v stays in cache
    out.fill(0.0);
    for lo in (0..n).step_by(T) {
        let hi = (lo + T).min(n);
        let o = &mut out[lo..hi];
        let mut c = 0;
        while c + 4 <= uf.len() {
            let (a, b, d, e) = (&vf[c * n + lo..c * n + hi], &vf[(c + 1) * n + lo..(c + 1) * n + hi], &vf[(c + 2) * n + lo..(c + 2) * n + hi], &vf[(c + 3) * n + lo..(c + 3) * n + hi]);
            for j in 0..o.len() { o[j] = (((o[j] + uf[c] * a[j]) + uf[c + 1] * b[j]) + uf[c + 2] * d[j]) + uf[c + 3] * e[j]; }
            c += 4;
        }
        while c < uf.len() { let a = &vf[c * n + lo..c * n + hi]; for j in 0..o.len() { o[j] += uf[c] * a[j]; } c += 1; }
    }
}
/// The same operations in the same order, compiled for 8-wide vectors (no fused multiply-add,
/// which would round differently).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_avx2(uf: &[f32], vf: &[f32], n: usize, out: &mut [f32]) { row_any(uf, vf, n, out) }

// ------------------------------------------------------------------ fitting (encoder only)

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; self.0.wrapping_mul(0x2545F4914F6CDD1D) }
    fn f(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }
}

struct Ptr(*mut f32);
unsafe impl Sync for Ptr {}

/// c (m x n, row-major) = op(a) * b, split over rows of the result. `ta`: use a transposed.
/// a has `ac` columns as stored; b is k x n, given with its row and column strides.
fn mul(m: usize, k: usize, n: usize, a: &[f32], ac: usize, ta: bool, b: &[f32], bs: (usize, usize)) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    let p = Ptr(c.as_mut_ptr());
    let (ra, ca) = if ta { (1, ac) } else { (ac, 1) };
    let parts = 8.min(m);
    par_map(parts, |t| {
        let p = &p;
        let (lo, hi) = (m * t / parts, m * (t + 1) / parts);
        // SAFETY: each part writes its own rows lo..hi of c; a and b are only read, within bounds
        unsafe { matrixmultiply::sgemm(hi - lo, k, n, 1.0, a.as_ptr().add(lo * ra), ra as isize, ca as isize, b.as_ptr(), bs.0 as isize, bs.1 as isize, 0.0, p.0.add(lo * n), n as isize, 1); }
    });
    c
}

/// Orthonormalise the k columns of a (m x k) by Gram-Schmidt, twice for accuracy.
fn orth(a: &mut [f32], m: usize, k: usize) {
    let mut t = vec![0f32; m * k];
    for i in 0..m { for c in 0..k { t[c * m + i] = a[i * k + c]; } }
    for c in 0..k {
        let (done, rest) = t.split_at_mut(c * m);
        let x = &mut rest[..m];
        let n0 = dot(x, x).sqrt();
        for _ in 0..2 { for q in done.chunks(m) { let s = dot(q, x) as f32; for (x, q) in x.iter_mut().zip(q) { *x -= s * q; } } }
        let nn = dot(x, x).sqrt();
        let s = if nn > 1e-6 * n0 && nn > 0.0 { (1.0 / nn) as f32 } else { 0.0 };
        for x in x.iter_mut() { *x *= s; }
    }
    for i in 0..m { for c in 0..k { a[i * k + c] = t[c * m + i]; } }
}
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = 0f64;
    for (a, b) in a.chunks(256).zip(b.chunks(256)) {
        let mut l = [0f32; 8];
        let (mut x, mut y) = (a.chunks_exact(8), b.chunks_exact(8));
        for (x, y) in (&mut x).zip(&mut y) { for i in 0..8 { l[i] += x[i] * y[i]; } }
        s += l.iter().map(|&v| v as f64).sum::<f64>();
        for (x, y) in x.remainder().iter().zip(y.remainder()) { s += (*x * *y) as f64; }
    }
    s
}

/// Eigenvalues (descending) and eigenvectors (columns of the k x k result) of w^T w, by Jacobi rotations.
fn gram_eig(w: &[f32], n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let g = mul(k, n, k, w, k, true, w, (k, 1));
    let mut a: Vec<f64> = g.iter().map(|&x| x as f64).collect();
    let mut v = vec![0f64; k * k]; // rows are eigenvectors
    for i in 0..k { v[i * k + i] = 1.0; }
    let tr: f64 = (0..k).map(|i| a[i * k + i]).sum();
    for _ in 0..12 {
        let mut off = 0f64;
        for p in 0..k { for q in p + 1..k {
            let apq = a[p * k + q];
            off += apq * apq;
            if apq * apq <= 1e-18 * a[p * k + p].abs() * a[q * k + q].abs() || apq == 0.0 { continue; }
            let th = (a[q * k + q] - a[p * k + p]) / (2.0 * apq);
            let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
            let t = if th == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt(); let s = t * c;
            rot(&mut a, k, p, q, c, s);
            for i in 0..k { let (x, y) = (a[i * k + p], a[i * k + q]); a[i * k + p] = c * x - s * y; a[i * k + q] = s * x + c * y; }
            rot(&mut v, k, p, q, c, s);
        } }
        if off <= 1e-16 * tr * tr { break; }
    }
    let mut o: Vec<usize> = (0..k).collect();
    o.sort_by(|&x, &y| a[y * k + y].total_cmp(&a[x * k + x]));
    let ev = o.iter().map(|&i| a[i * k + i].max(0.0)).collect();
    let mut r = vec![0f64; k * k];
    for (c, &i) in o.iter().enumerate() { for j in 0..k { r[j * k + c] = v[i * k + j]; } }
    (ev, r)
}
fn rot(a: &mut [f64], k: usize, p: usize, q: usize, c: f64, s: f64) {
    let (x, y) = a.split_at_mut(q * k);
    for (x, y) in x[p * k..(p + 1) * k].iter_mut().zip(&mut y[..k]) { let (a, b) = (*x, *y); *x = c * a - s * b; *y = s * a + c * b; }
}

/// Position of a sharp drop in the singular values (after which only noise remains).
fn knee(ev: &[f64], ratio: f64) -> Option<usize> {
    let floor = ev.first()? * 1e-12;
    let (k, g) = (1..ev.len()).map(|i| (i, (ev[i - 1] / ev[i].max(floor)).sqrt())).max_by(|a, b| a.1.total_cmp(&b.1))?;
    (g >= ratio).then_some(k)
}

/// Quick look at a random 1024 x 1024 part of the change: is it worth trying a low-rank fit?
/// Ordinary fine-tunes put under a sixth of the change's energy in 8 directions and show no sharp drop.
pub fn looks_low_rank(d: &(dyn Fn(usize, usize) -> f32 + Sync), m: usize, n: usize) -> bool {
    if m < 64 || n < 64 { return false; }
    let mut r = Rng(0x9E3779B97F4A7C15);
    let mut pick = |t: usize| -> Vec<usize> { let s = t.min(1024); (0..s).map(|i| { let (a, b) = (t * i / s, t * (i + 1) / s); a + r.next() as usize % (b - a) }).collect() };
    let (ri, ci) = (pick(m), pick(n));
    let (sm, sn) = (ri.len(), ci.len());
    let x: Vec<f32> = ri.iter().flat_map(|&i| ci.iter().map(move |&j| d(i, j))).collect();
    let tot = dot(&x, &x);
    if tot == 0.0 || !tot.is_finite() { return false; }
    let k = 72.min(sm.min(sn) / 2);
    let mut w: Vec<f32> = (0..sn * k).map(|_| r.f()).collect();
    for _ in 0..3 { orth(&mut w, sn, k); let mut u = mul(sm, sn, k, &x, sn, false, &w, (k, 1)); orth(&mut u, sm, k); w = mul(sn, sm, k, &x, sn, true, &u, (k, 1)); }
    let (ev, _) = gram_eig(&w, sn, k);
    let e8: f64 = ev.iter().take(8).sum::<f64>() / tot;
    // random numbers alone would show some structure in a small matrix; ask for clearly more
    let noise8 = 8.0 * ((sm as f64).sqrt() + (sn as f64).sqrt()).powi(2) / (sm * sn) as f64;
    // the last few computed values are inaccurate, so ignore them when looking for a drop
    e8 > 0.25 + noise8 || knee(&ev[..k * 15 / 16], 1.5).is_some()
}

struct Fit<'a> { d: &'a [f32], h: &'a [f32], m: usize, n: usize, k: usize, x: Vec<f32>, u: Vec<f32>, w: Vec<f32> }
impl Fit<'_> {
    /// Best rank-k matrix near x: one step of subspace iteration from the current factors.
    fn project(&mut self) {
        let (m, n, k) = (self.m, self.n, self.k);
        orth(&mut self.w, n, k);
        self.u = mul(m, n, k, &self.x, n, false, &self.w, (k, 1));
        orth(&mut self.u, m, k);
        self.w = mul(n, m, k, &self.x, n, true, &self.u, (k, 1));
    }
    /// x = the low-rank matrix, moved into (and a little beyond, for speed) each entry's interval.
    fn constrain(&mut self) {
        let (m, n, k) = (self.m, self.n, self.k);
        let p = Ptr(self.x.as_mut_ptr());
        let (u, w, d, h) = (&self.u, &self.w, self.d, self.h);
        const B: usize = 64;
        par_map(m.div_ceil(B), |t| {
            let p = &p;
            let (lo, hi) = (t * B, ((t + 1) * B).min(m));
            // SAFETY: each block writes its own rows lo..hi of x
            let x = unsafe { std::slice::from_raw_parts_mut(p.0.add(lo * n), (hi - lo) * n) };
            unsafe { matrixmultiply::sgemm(hi - lo, k, n, 1.0, u.as_ptr().add(lo * k), k as isize, 1, w.as_ptr(), 1, k as isize, 0.0, x.as_mut_ptr(), n as isize, 1); }
            for ((x, &d), &h) in x.iter_mut().zip(&d[lo * n..hi * n]).zip(&h[lo * n..hi * n]) { *x += 1.9 * ((*x).clamp(d - h, d + h) - *x); }
        });
    }
    fn run(&mut self, iters: usize) { for _ in 0..iters { self.constrain(); self.project(); } }
    /// Rotate the factors so components are independent and ordered by strength.
    fn rotate(&mut self, keep: usize) -> Vec<f64> {
        let (ev, r) = gram_eig(&self.w, self.n, self.k);
        let rf: Vec<f32> = r.iter().map(|&x| x as f32).collect();
        self.u = mul(self.m, self.k, keep, &self.u, self.k, false, &rf, (self.k, 1));
        self.w = mul(self.n, self.k, keep, &self.w, self.k, false, &rf, (self.k, 1));
        self.k = keep;
        ev
    }
    fn quantise(&self, ev: &[f64], step: f32) -> Option<LowRank> {
        let (m, n, k) = (self.m, self.n, self.k);
        let s: Vec<f32> = ev.iter().take(k).map(|&e| e.sqrt().sqrt() as f32).collect(); // sqrt of the singular value
        let q = |x: f32| { let v = (x / step).round(); (v.abs() < (1 << 23) as f32).then_some(v as i32) };
        let mut u = vec![0i32; m * k]; let mut v = vec![0i32; k * n];
        for i in 0..m { for c in 0..k { u[i * k + c] = q(self.u[i * k + c] * s[c])?; } }
        for j in 0..n { for c in 0..k { v[c * n + j] = if s[c] > 0.0 { q(self.w[j * k + c] / s[c])? } else { 0 }; } }
        Some(LowRank::new(m, n, k, step, u, v))
    }
    /// Try several precisions for the stored factors; return the cheapest and its cost.
    fn best_quant(&self, ev: &[f64], cost: &dyn Fn(&LowRank) -> f64, tol: f32, wide: bool) -> Option<(LowRank, f64)> {
        let sum: f64 = ev.iter().take(self.k).map(|e| e.sqrt()).sum();
        let row2 = sum * (1.0 / self.m as f64 + 1.0 / self.n as f64); // mean squared row norm of both factors
        if row2 <= 0.0 { return None; }
        let s0 = tol / (row2 as f32).sqrt();
        let mut best: Option<(LowRank, f64)> = None;
        let mut worse = 0;
        for i in 0..if wide { 9 } else { 5 } {
            let Some(l) = self.quantise(ev, s0 * 4.0 / (1 << i) as f32) else { break };
            let c = cost(&l);
            if best.as_ref().is_none_or(|b| c < b.1) { best = Some((l, c)); worse = 0; } else { worse += 1; if worse == 2 { break; } }
        }
        best
    }
}

/// Search on at most this many rows; the final refinement uses all of them.
const SEARCH_ROWS: usize = 1536;

/// Fit the change `d` (each entry known to within +-`h`) by a low-rank matrix, choosing rank and
/// precision by `cost(fit, rows)`: the estimated bits for coding those rows, factors included.
/// `direct` is the cost of the whole tensor without a fit; the search stops early if low ranks save
/// almost nothing. Returns the cheapest fit found and its estimated cost.
pub fn fit(d: &[f32], h: &[f32], m: usize, n: usize, direct: f64, cost: &dyn Fn(&LowRank, &[usize]) -> f64) -> Option<(LowRank, f64)> {
    let mut hs: Vec<f32> = h.iter().step_by((h.len() / 4096).max(1)).copied().collect();
    hs.sort_by(f32::total_cmp);
    let tol = hs[hs.len() / 2];
    let all: Vec<usize> = (0..m).collect();
    let (k, w) = if m > SEARCH_ROWS * 3 / 2 {
        let mut r = Rng(0xA0761D6478BD642F);
        let rows: Vec<usize> = (0..SEARCH_ROWS).map(|i| { let (a, b) = (m * i / SEARCH_ROWS, m * (i + 1) / SEARCH_ROWS); a + r.next() as usize % (b - a) }).collect();
        let part = |x: &[f32]| rows.iter().flat_map(|&i| x[i * n..(i + 1) * n].iter().copied()).collect::<Vec<f32>>();
        search(&part(d), &part(h), SEARCH_ROWS, n, tol, direct, m as f64 / SEARCH_ROWS as f64, &rows, cost)?
    } else { search(d, h, m, n, tol, direct, 1.0, &all, cost)? };
    let mut f = Fit { d, h, m, n, k, x: d.to_vec(), u: vec![], w };
    f.project();
    f.run(if k <= 16 { 24 } else { 12 }); // small ranks are cheap to refine
    let ev = f.rotate(k);
    f.best_quant(&ev, &|l| cost(l, &all), tol, true)
}

/// Find the best rank on the given rows, which stand for `scale` times as many.
/// Returns it with the matching factor over the columns.
#[allow(clippy::too_many_arguments)]
fn search(d: &[f32], h: &[f32], m: usize, n: usize, tol: f32, direct: f64, scale: f64, rows: &[usize], cost: &dyn Fn(&LowRank, &[usize]) -> f64) -> Option<(usize, Vec<f32>)> {
    // factors over the columns are shared by all rows: charge them once, not `scale` times
    let cost = |l: &LowRank| -> f64 {
        let v_bits: f64 = if scale > 1.0 { l.v.iter().map(|&x| 1.5 + (1.0 + x.unsigned_abs() as f64).log2()).sum() } else { 0.0 };
        cost(l, rows) * scale - v_bits * (scale - 1.0)
    };
    let kmax = MAX_K.min(m.min(n) / 4);
    let mut r = Rng(0xD1B54A32D192ED03);
    let mut f = Fit { d, h, m, n, k: 8.min(kmax), x: d.to_vec(), u: vec![], w: vec![] };
    f.w = (0..n * f.k).map(|_| r.f()).collect();
    f.project(); f.project();
    let mut best: Option<(f64, usize)> = None;
    let mut saved: Vec<f32> = vec![];
    loop {
        f.run(3);
        let ev = f.rotate(f.k);
        let mut found = false;
        // a sharp drop shows the true rank: drop the rest, refit and compare
        let drop = knee(&ev, 1.5).filter(|&t| t < f.k);
        if let Some(t) = drop {
            let (u, w, k) = (f.u.clone(), f.w.clone(), f.k);
            f.rotate(t);
            f.run(3);
            let ev = f.rotate(t);
            if let Some((_, c)) = f.best_quant(&ev, &cost, tol, false) && best.is_none_or(|b| c < b.0) { best = Some((c, t)); saved = f.w.clone(); found = true; }
            (f.u, f.w, f.k) = (u, w, k);
        }
        let c = f.best_quant(&ev, &cost, tol, false).map(|b| b.1).unwrap_or(f64::INFINITY);
        if best.is_none_or(|b| c < b.0) { best = Some((c, f.k)); saved = f.w.clone(); found = true; }
        else if drop.is_some_and(|t| best.is_some_and(|b| b.1 == t)) { break; } // the true rank is found
        if f.k >= 16 && best.is_some_and(|b| b.0 > 0.95 * direct) { return None; }
        if !found || f.k * 2 > kmax { break; }
        // double the rank: keep the factors, add random directions
        let k = f.k;
        let s = (ev[k - 1].sqrt() / (n as f64).sqrt()) as f32 + f32::MIN_POSITIVE;
        f.w = (0..n).flat_map(|j| { let mut v = f.w[j * k..(j + 1) * k].to_vec(); v.extend((0..k).map(|_| r.f() * s)); v }).collect();
        // x is still the constrained matrix of the previous rank, so this picks up what it missed
        f.k = 2 * k;
        f.project();
    }
    best.filter(|b| b.0 < direct).map(|b| (b.1, saved))
}
