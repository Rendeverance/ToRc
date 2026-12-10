// SPDX-License-Identifier: MIT
//! ksigns.rs - ggml's sign tables, unchanged (ggml/src/ggml-common.h; MIT, Copyright (c) 2023-2026 The ggml
//! authors): the eight bit positions of a sub-block, and the byte of signs each of the 128 seven-bit codes
//! IQ2_XXS, IQ2_XS and IQ3_XXS stores picks.

#[rustfmt::skip]
pub static KMASK_IQ2XS: [u8; 8] = [
    1, 2, 4, 8, 16, 32, 64, 128,
];

#[rustfmt::skip]
pub static KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

/// The same 128 codes (seven bits and their parity) as eight bytes each, -1 where the weight is negative and 1
/// elsewhere (ggml's keven_signs_q2xs): one load gives the bytes a vector kernel multiplies or signs by.
pub static KSIGNS64: [u64; 128] = {
    let mut t = [0u64; 128];
    let mut k = 0;
    while k < 128 {
        let s = k as u32 | ((k as u32).count_ones() & 1) << 7;
        let mut j = 0;
        while j < 8 {
            t[k] |= (if (s >> j) & 1 == 1 { 0xff } else { 1 }) << (8 * j);
            j += 1;
        }
        k += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    /// KSIGNS64 is KSIGNS_IQ2XS byte for byte: -1 where the code's byte has the bit, 1 elsewhere.
    #[test]
    fn ksigns64_match_ksigns() {
        for (k, &v) in KSIGNS64.iter().enumerate() {
            for j in 0..8 {
                let want = if (KSIGNS_IQ2XS[k] >> j) & 1 == 1 { 0xff } else { 1 };
                assert_eq!((v >> (8 * j)) as u8, want, "code {k} byte {j}");
            }
        }
    }
}
