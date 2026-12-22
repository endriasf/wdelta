//! Number formats (bf16, fp16, fp32) and the prediction step of the v0.4 delta coder.
//!
//! Everything here runs in the decoder, so it must give the same bits on every platform:
//! only integer operations and plain IEEE add/multiply are used, and NaNs never reach arithmetic.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fmt { BF16 = 1, F16 = 2, F32 = 3 }

impl Fmt {
    pub fn of_dtype(d: &str) -> Option<Fmt> { match d { "BF16" => Some(Fmt::BF16), "F16" => Some(Fmt::F16), "F32" => Some(Fmt::F32), _ => None } }
    pub fn of_u8(x: u8) -> Option<Fmt> { match x { 1 => Some(Fmt::BF16), 2 => Some(Fmt::F16), 3 => Some(Fmt::F32), _ => None } }
    pub fn size(self) -> usize { if self == Fmt::F32 { 4 } else { 2 } }
    #[inline(always)]
    pub fn mant(self) -> u32 { match self { Fmt::BF16 => 7, Fmt::F16 => 10, Fmt::F32 => 23 } }
    #[inline(always)]
    pub fn sign(self) -> u32 { if self as u8 == Fmt::F32 as u8 { 1 << 31 } else { 1 << 15 } }
    /// Exponent field, used as coding context.
    #[inline(always)]
    pub fn exp(self, u: u32) -> u32 { (u & (self.sign() - 1)) >> self.mant() }
    #[inline(always)]
    pub fn to_f32(self, u: u32) -> f32 {
        match self { Fmt::BF16 => f32::from_bits(u << 16), Fmt::F32 => f32::from_bits(u), Fmt::F16 => f16_to_f32(u) }
    }
}

/// Storage element of a format.
pub trait El: Copy + Send + Sync + Default + PartialEq { const BITS: u32; fn get(self) -> u32; fn put(u: u32) -> Self; }
impl El for u16 { const BITS: u32 = 16; #[inline(always)] fn get(self) -> u32 { self as u32 } #[inline(always)] fn put(u: u32) -> u16 { u as u16 } }
impl El for u32 { const BITS: u32 = 32; #[inline(always)] fn get(self) -> u32 { self } #[inline(always)] fn put(u: u32) -> u32 { u } }

/// Order-preserving map of a sign-magnitude float pattern to 0..2^BITS, and its inverse.
#[inline(always)]
pub fn ord<E: El>(u: u32) -> i64 { let h = 1u32 << (E::BITS - 1); if u & h != 0 { (h - 1 - (u & (h - 1))) as i64 } else { u as i64 + h as i64 } }
#[inline(always)]
pub fn unord<E: El>(o: i64) -> u32 {
    let h = 1i64 << (E::BITS - 1);
    let o = o & (2 * h - 1); // a damaged file can point outside the range; wrap instead of overflowing
    if o >= h { (o - h) as u32 } else { (h | (h - 1 - o)) as u32 }
}

pub fn f16_to_f32(u: u32) -> f32 {
    let (s, m) = ((u & 0x8000) << 16, u & 0x7FFF);
    if m >= 0x7C00 { return f32::from_bits(s | 0x7F80_0000 | ((m & 0x3FF) << 13)); }
    if m >= 0x0400 { return f32::from_bits(s | ((m << 13) + (112 << 23))); }
    let v = m as f32 * f32::from_bits((127 - 24) << 23); // subnormal: m * 2^-24, exact
    f32::from_bits(s | v.to_bits())
}

/// Narrow a fp32 pattern to `f` if that loses nothing (NaNs excluded).
pub fn narrow_exact(u: u32, f: Fmt) -> Option<u16> {
    match f {
        Fmt::BF16 => (u & 0xFFFF == 0).then_some((u >> 16) as u16),
        Fmt::F16 => {
            if u & 0x7F80_0000 == 0x7F80_0000 { return None; }
            let (r, _) = predict(Fmt::F16, f32::from_bits(u), 0.0);
            (f16_to_f32(r).to_bits() == u).then_some(r as u16)
        }
        Fmt::F32 => None,
    }
}

/// Round `base + delta` to format `f`. Also returns where in the rounding cell the sum fell,
/// in eighths (0..8, moving away from zero); near 0 or 7 the true value is more likely one step off.
#[inline(always)]
pub fn predict(f: Fmt, base: f32, delta: f32) -> (u32, u32) {
    match f {
        Fmt::F32 => {
            let b = base.to_bits();
            let p = base as f64 + delta as f64;
            let x = p.to_bits();
            let e = (x >> 52) & 0x7FF;
            // only for results in the normal fp32 range; otherwise keep the base value
            if !(898..=1149).contains(&e) || !base.is_finite() || !delta.is_finite() { return (b, 4); }
            let y = x + (1 << 28);
            (((y >> 32) as u32 & 0x8000_0000) | (((y & 0x7FFF_FFFF_FFFF_FFFF) >> 29) - (896 << 23)) as u32, ((y >> 26) & 7) as u32)
        }
        _ => {
            let mut p = base + delta;
            if p.is_nan() || delta == 0.0 { p = base; } // -0 + 0 would lose the sign
            let x = p.to_bits();
            let (s, m) = ((x >> 16) & 0x8000, x & 0x7FFF_FFFF);
            if f as u8 == Fmt::BF16 as u8 {
                if m >= 0x7F80_0000 { return (x >> 16, 4); }
                let y = m + 0x8000;
                return (s | (y >> 16), (y >> 13) & 7);
            }
            if m > 0x7F80_0000 { return (s | 0x7E00, 4); }
            if m >= 0x477F_F000 { return (s | 0x7C00, 4); }
            if m >= 113 << 23 {
                let y = m - (112 << 23) + 0x1000;
                return (s | (y >> 13), (y >> 10) & 7);
            }
            let t = (f32::from_bits(m) * f32::from_bits((127 + 27) << 23) + 4.0) as u32; // |p| * 2^24, in eighths
            (s | (t >> 3), t & 7)
        }
    }
}

/// Half of the gap between `u` and its neighbours: how far the value was rounded at most.
#[inline(always)]
pub fn half_step(f: Fmt, u: u32) -> f32 {
    let (e, bias) = (f.exp(u).max(1) as i32, if f as u8 == Fmt::F16 as u8 { 15 } else { 127 });
    let k = e - bias - f.mant() as i32 - 1 + 127;
    if k > 0 { f32::from_bits((k as u32) << 23) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_is_exact_both_ways() {
        for u in 0..=0xFFFFu32 {
            let v = f16_to_f32(u);
            if u & 0x7C00 == 0x7C00 { assert!(!v.is_finite()); continue; }
            assert_eq!(narrow_exact(v.to_bits(), Fmt::F16), Some(u as u16), "{u:#06x}");
        }
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    }

    #[test]
    fn predicting_a_value_without_a_change_returns_it() {
        for u in 0..=0xFFFFu32 {
            let v = Fmt::BF16.to_f32(u);
            if !v.is_nan() { assert_eq!(predict(Fmt::BF16, v, 0.0).0, u); }
            let v = Fmt::F16.to_f32(u);
            if !v.is_nan() { assert_eq!(predict(Fmt::F16, v, 0.0).0, u); }
        }
        for i in 0..2_000_000u32 {
            let u = i.wrapping_mul(2_654_435_761);
            assert_eq!(predict(Fmt::F32, f32::from_bits(u), 0.0).0, u);
        }
    }

    #[test]
    fn prediction_rounds_to_the_nearest_value() {
        let mut x = 1u32;
        for _ in 0..500_000 {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            let b = f32::from_bits((x & 0x807F_FFFF) | ((100 + (x >> 23) % 40) << 23));
            let d = b * ((x % 1000) as f32 - 500.0) * 1e-4;
            for f in [Fmt::BF16, Fmt::F16] {
                let (r, fr) = predict(f, b, d);
                assert!(fr < 8);
                if f == Fmt::F16 && (b + d).abs() > 65000.0 { continue; }
                let err = (f.to_f32(r) as f64 - (b + d) as f64).abs();
                let hs = half_step(f, r) as f64;
                assert!(err <= hs * 1.0001, "{f:?} {b} {d} err {err} half {hs}");
            }
            let (r, _) = predict(Fmt::F32, b, d);
            assert!((f32::from_bits(r) as f64 - (b as f64 + d as f64)).abs() <= half_step(Fmt::F32, r) as f64 * 1.0001);
        }
    }

    #[test]
    fn ord_round_trips_and_wraps_safely() {
        for u in 0..=0xFFFFu32 { assert_eq!(unord::<u16>(ord::<u16>(u)), u); }
        for u in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x3F80_0000] { assert_eq!(unord::<u32>(ord::<u32>(u)), u); }
        unord::<u32>(-5); unord::<u16>(1 << 40);
    }
}
