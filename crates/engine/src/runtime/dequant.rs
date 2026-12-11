#[inline]
pub fn fp8_e4m3fn_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    let val = if exp == 0 {
        f32::from(mant) * (1.0f32 / 512.0f32)
    } else {
        let shift = i32::from(exp) - 7;
        let scale = f32::from_bits(((shift + 127) as u32) << 23);
        scale * (1.0 + f32::from(mant) * 0.125)
    };
    if sign != 0 { -val } else { val }
}
