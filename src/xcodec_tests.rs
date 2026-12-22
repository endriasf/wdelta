use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; self.0.wrapping_mul(0x2545F4914F6CDD1D) }
    /// Roughly normal, unit variance.
    fn g(&mut self) -> f32 { (0..6).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).sum::<f32>() * 1.414 }
}
const ALL: [Fmt; 3] = [Fmt::BF16, Fmt::F16, Fmt::F32];

fn buf(f: Fmt, v: &[u32]) -> Buf { if f == Fmt::F32 { Buf::D(v.to_vec()) } else { Buf::W(v.iter().map(|&x| x as u16).collect()) } }
fn of_f32(f: Fmt, v: &[f32]) -> Buf { buf(f, &v.iter().map(|&x| predict(f, x, 0.0).0).collect::<Vec<_>>()) }

/// Round trip; returns (payload size / raw size, whether a low-rank prediction was used).
fn trip(tf: Fmt, t: &Buf, bf: Fmt, b: &Buf, rows: usize) -> (f64, bool) {
    let e = encode_xdelta(tf, t, bf, b, rows).unwrap();
    let d = decode_xdelta(&e, b, t.bytes().len() as u64).unwrap_or_else(|e| panic!("{tf:?} vs {bf:?}: {e}"));
    assert!(d.bytes() == t.bytes(), "{tf:?} vs {bf:?} differs after the round trip");
    (e.len() as f64 / t.bytes().len() as f64, e[3] & FLAG_LOWRANK != 0)
}

/// Bit patterns that cover every exponent, both signs, zeros, subnormals, infinities and NaNs.
fn patterns(f: Fmt, n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng(seed);
    let special: Vec<u32> = match f {
        Fmt::BF16 => vec![0, 0x8000, 1, 0x8001, 0x7F, 0x80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0xFFFF],
        Fmt::F16 => vec![0, 0x8000, 1, 0x8001, 0x3FF, 0x400, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFFFF],
        Fmt::F32 => vec![0, 1 << 31, 1, 0x8000_0001, 0x7F_FFFF, 0x80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7F80_0001, 0xFFFF_FFFF],
    };
    (0..n).map(|i| if i % 3 == 0 { special[r.next() as usize % special.len()] } else { r.next() as u32 & (f.sign() | (f.sign() - 1)) }).collect()
}

#[test]
fn tokens_round_trip() {
    let mut v: Vec<i64> = (-70_000..=70_000).collect();
    for k in 4..32 { for o in -2i64..=2 { v.push((1 << k) + o); v.push(-(1 << k) - o); } }
    v.extend([u32::MAX as i64, -(u32::MAX as i64), u32::MAX as i64 - 1]);
    let mut b = BitW::new();
    let t: Vec<u8> = v.iter().map(|&d| { let (s, e, n) = tok(d); assert!((s as usize) < XSYM); assert!(n == 0 || (e as u64) < 1 << n); b.put(e, n); s }).collect();
    let b = b.finish();
    let mut r = BitR::new(&b);
    for (s, d) in t.iter().zip(&v) { assert_eq!(untok(*s, &mut r), *d); }
}

#[test]
fn step_inverts_dist_for_all_values() {
    for r in (0..=0xFFFFu32).step_by(7).chain([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF]) {
        for t in (0..=0xFFFFu32).step_by(11).chain([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF]) { assert_eq!(step::<u16>(r, dist::<u16>(t, r)), t); }
    }
    let p = patterns(Fmt::F32, 3000, 2);
    for &r in &p { for &t in &p { assert_eq!(step::<u32>(r, dist::<u32>(t, r)), t); } }
    step::<u16>(5, 1 << 40); step::<u32>(5, -(1 << 40)); // damaged input must not overflow
}

#[test]
fn any_bit_pattern_round_trips_in_every_format_pair() {
    for tf in ALL { for bf in ALL {
        trip(tf, &buf(tf, &patterns(tf, 60_000, 3)), bf, &buf(bf, &patterns(bf, 60_000, 4)), 200);
        for n in [1usize, 2, 3, 5, 4097] { trip(tf, &buf(tf, &patterns(tf, n, 5)), bf, &buf(bf, &patterns(bf, n, 6)), 1); }
    } }
}

#[test]
fn every_16_bit_value_round_trips() {
    let all: Vec<u32> = (0..65536).collect();
    let rev: Vec<u32> = (0..65536).rev().collect();
    for tf in [Fmt::BF16, Fmt::F16] { for bf in ALL {
        let b: Vec<u32> = if bf == Fmt::F32 { patterns(bf, 65536, 9) } else { rev.clone() };
        trip(tf, &buf(tf, &all), bf, &buf(bf, &b), 256);
    } }
}

#[test]
fn exponent_mode_round_trips_in_every_format() {
    for f in ALL { for n in [1usize, 3, 4096, 70_001] {
        let t = buf(f, &patterns(f, n, 7));
        let e = encode_xexp(f, &t).unwrap();
        assert!(decode_xexp(&e, t.bytes().len() as u64).unwrap().bytes() == t.bytes());
    } }
}

#[test]
fn fp32_files_holding_narrow_values_are_coded_as_narrow() {
    let mut r = Rng(11);
    let b: Vec<f32> = (0..200_000).map(|_| r.g() * 0.02).collect();
    let t: Vec<f32> = b.iter().map(|x| x + r.g() * 1e-4).collect();
    for f in [Fmt::BF16, Fmt::F16] {
        let wide = |v: &[f32]| Buf::D(v.iter().map(|&x| f.to_f32(predict(f, x, 0.0).0).to_bits()).collect());
        let e = encode_xdelta(Fmt::F32, &wide(&t), Fmt::F32, &wide(&b), 400).unwrap();
        assert_eq!((e[1], e[2]), (f as u8, f as u8));
        trip(Fmt::F32, &wide(&t), Fmt::F32, &wide(&b), 400);
        trip(Fmt::F32, &wide(&t), f, &of_f32(f, &b), 400);
        let e = encode_xexp(Fmt::F32, &wide(&t)).unwrap();
        assert!(decode_xexp(&e, 800_000).unwrap().bytes() == wide(&t).bytes());
        assert!(e.len() < 800_000 / 2);
    }
}

/// A base matrix plus `scale * U * V` of the given rank, merged in fp32 as LoRA tools do.
fn lora(m: usize, n: usize, k: usize, scale: f32, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut r = Rng(seed);
    let b: Vec<f32> = (0..m * n).map(|_| r.g() * 0.02).collect();
    let u: Vec<f32> = (0..m * k).map(|_| r.g()).collect();
    let v: Vec<f32> = (0..k * n).map(|_| r.g()).collect();
    let t = (0..m * n).map(|i| b[i] + scale / (k as f32).sqrt() * (0..k).map(|c| u[i / n * k + c] * v[c * n + i % n]).sum::<f32>()).collect();
    (b, t)
}

#[test]
fn merged_lora_is_found_and_shrinks_in_every_format_pair() {
    for (k, m, n) in [(1usize, 600usize, 500usize), (8, 1024, 768)] {
        let (b, t) = lora(m, n, k, 5e-4, 20 + k as u64);
        for f in ALL { for g in ALL {
            // the merge happens on the stored base, so round that first
            let bb = of_f32(g, &b);
            let bs = Src::of(&bb, g).unwrap();
            let t: Vec<f32> = (0..t.len()).map(|i| g.to_f32(bs.at(i)) + (t[i] - b[i])).collect();
            let tt = of_f32(f, &t);
            let (r, low) = trip(f, &tt, g, &bb, m);
            assert!(low, "rank {k} {f:?} vs {g:?}: low rank not used ({:.1}%)", r * 100.0);
            // the same data without its shape cannot use the low-rank path
            let (plain, _) = trip(f, &tt, g, &bb, 1);
            assert!(r < plain * 0.6, "rank {k} {f:?} vs {g:?}: {:.2}% vs {:.2}%", r * 100.0, plain * 100.0);
        } }
    }
}

#[test]
fn low_rank_change_with_special_values_and_outliers_round_trips() {
    let (b, t) = lora(700, 512, 4, 1e-3, 33);
    for f in ALL {
        let (bb, tt) = (of_f32(f, &b), of_f32(f, &t));
        let sp = patterns(f, 3000, 8);
        let mix = |x: &Buf, o: usize| -> Buf { let s = Src::of(x, f).unwrap(); buf(f, &(0..s.len()).map(|i| if (i + o) % 997 == 0 { sp[i / 997 + o] } else { s.at(i) }).collect::<Vec<_>>()) };
        trip(f, &mix(&tt, 0), f, &mix(&bb, 5), 700);
        trip(f, &mix(&tt, 0), f, &mix(&bb, 0), 700);
    }
}

#[test]
fn random_changes_do_not_use_the_low_rank_path() {
    let mut r = Rng(40);
    let b: Vec<f32> = (0..1 << 20).map(|_| r.g() * 0.02).collect();
    let t: Vec<f32> = b.iter().map(|x| x + r.g() * 3e-4).collect();
    let d = |i: usize, j: usize| t[i * 1024 + j] - b[i * 1024 + j];
    assert!(!lowrank::looks_low_rank(&d, 1024, 1024));
}

#[test]
fn row_prediction_is_the_same_with_and_without_vector_instructions() {
    // the values the decoder must reproduce on every machine, computed one element at a time
    let mut r = Rng(50);
    for k in [1usize, 3, 4, 7, 64] {
        let (m, n) = (3, 1500);
        let u: Vec<i32> = (0..m * k).map(|_| (r.next() % 2001) as i32 - 1000).collect();
        let v: Vec<i32> = (0..n * k).map(|_| (r.next() % 2001) as i32 - 1000).collect();
        let s = 1.234e-5f32;
        let l = LowRank::new(m, n, k, s, u.clone(), v.clone());
        let mut out = vec![0f32; n];
        for i in 0..m {
            l.row(i, &mut out);
            for j in 0..n {
                let mut x = 0f32;
                for c in 0..k { x += std::hint::black_box(u[i * k + c] as f32 * s) * std::hint::black_box(v[c * n + j] as f32 * s); }
                assert_eq!(out[j].to_bits(), x.to_bits());
            }
        }
    }
}

#[test]
fn damaged_payloads_never_panic() {
    let (b, t) = lora(256, 300, 2, 1e-3, 60);
    let mut r = Rng(61);
    for f in ALL {
        let (bb, tt) = (of_f32(f, &b), of_f32(f, &t));
        let nb = tt.bytes().len() as u64;
        let good = encode_xdelta(f, &tt, f, &bb, 256).unwrap();
        assert!(good[3] & 1 == 1);
        let ge = encode_xexp(f, &tt).unwrap();
        for i in 0..1500usize {
            for (g, delta) in [(&good, true), (&ge, false)] {
                let mut v = g.clone();
                match i % 4 {
                    0 => v.truncate(r.next() as usize % v.len()),
                    1 => { let n = v.len(); for x in v[r.next() as usize % n..].iter_mut().take(4) { *x = 0xFF; } }
                    // damage the headers more often than chance would
                    2 => { let n = v.len().min(600); v[r.next() as usize % n] ^= 1 << (r.next() % 8); }
                    _ => { let n = v.len(); v[r.next() as usize % n] ^= 1 << (r.next() % 8); }
                }
                let _ = if delta { decode_xdelta(&v, &bb, nb) } else { decode_xexp(&v, nb) };
            }
        }
    }
}
