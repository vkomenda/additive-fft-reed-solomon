use super::{Dit2Node, Dit4Node, Kernel};
use crate::{
    gf2p8lut::{Gf2p8Lut, SubspaceBasisLut},
    poly_11d_lut::{
        CantorBasisLut11d, StandardBasisLut11d,
        generated::{GFNI_MUL_BY_LOG, cantor, standard},
    },
};
use additive_fft_reed_solomon_gf2p8::{Gf2p8, Gf2p8_11d, Z255};
use core::arch::x86_64::*;
use std::marker::PhantomData;

const W: usize = 64;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn load<T: Copy>(chunk: &[T; W]) -> __m512i {
    // Panic at compile time if the element type is not a byte.
    const { assert!(size_of::<T>() == 1) };
    // SAFETY: `chunk` is a valid reference to 64 bytes. loadu has no alignment requirement.
    unsafe { _mm512_loadu_si512(chunk.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn store<G: Gf2p8>(chunk: &mut [G; W], v: __m512i) {
    // SAFETY: `chunk` is a valid reference to 64 bytes. storeu has no alignment requirement.
    unsafe { _mm512_storeu_si512(chunk.as_mut_ptr().cast(), v) }
}

/// Mask enabling the first `min(len, 64)` byte lanes.
#[inline]
fn lane_mask(len: usize) -> u64 {
    let n = len.min(W) as u32;
    // For n = 0 the shift is 64, for which checked_shr returns None, the mask is 0 and no bytes are
    // accessed. For n = 64 the shift is 0 and all bytes are accessed.
    u64::MAX.checked_shr(W as u32 - n).unwrap_or(0)
}

/// Loads the first `min(tail.len(), 64)` elements, zeroing the remaining lanes.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn load_partial<T: Copy>(tail: &[T]) -> __m512i {
    const { assert!(size_of::<T>() == 1) };
    // SAFETY: the mask, computed from `tail.len()`, makes the load read only bytes that lie within
    // `tail`, one byte per element, asserted above. loadu has no alignment requirement.
    unsafe { _mm512_maskz_loadu_epi8(lane_mask(tail.len()), tail.as_ptr().cast()) }
}

/// Stores the first `min(tail.len(), 64)` lanes of `v` into `tail`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn store_partial<G: Gf2p8>(tail: &mut [G], v: __m512i) {
    // SAFETY: the mask, computed from `tail.len()`, makes the store write only into bytes that lie
    // within `tail`, one byte per element. storeu has no alignment requirement.
    unsafe { _mm512_mask_storeu_epi8(tail.as_mut_ptr().cast(), lane_mask(tail.len()), v) }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn butterfly_fwd_dit2<G: Gf2p8>(node: Dit2Node<'_, G>, m: u64) {
    let m = _mm512_set1_epi64(m as i64);

    for tup in node.split() {
        let (chunks, [tail0, tail1]) = tup.into_chunks::<W>();
        for [p0, p1] in chunks {
            let mut w1 = load(p1);
            let t = _mm512_gf2p8affine_epi64_epi8(w1, m, 0);
            let w0 = _mm512_xor_si512(load(p0), t);
            w1 = _mm512_xor_si512(w1, w0);
            store(p0, w0);
            store(p1, w1);
        }
        if !tail0.is_empty() {
            let mut w1 = load_partial(tail1);
            let t = _mm512_gf2p8affine_epi64_epi8(w1, m, 0);
            let w0 = _mm512_xor_si512(load_partial(tail0), t);
            w1 = _mm512_xor_si512(w1, w0);
            store_partial(tail0, w0);
            store_partial(tail1, w1);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn butterfly_fwd_dit2_zero<G: Gf2p8>(node: Dit2Node<'_, G>) {
    for tup in node.split() {
        let (chunks, [tail0, tail1]) = tup.into_chunks::<W>();
        for [p0, p1] in chunks {
            let w1 = _mm512_xor_si512(load(p0), load(p1));
            store(p1, w1);
        }
        if !tail0.is_empty() {
            let w1 = _mm512_xor_si512(load_partial(tail0), load_partial(tail1));
            store_partial(tail1, w1);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn butterfly_inv_dit2<G: Gf2p8>(node: Dit2Node<'_, G>, m: u64) {
    let m = _mm512_set1_epi64(m as i64);

    for tup in node.split() {
        let (chunks, [tail0, tail1]) = tup.into_chunks::<W>();
        for [p0, p1] in chunks {
            let mut w0 = load(p0);
            let w1 = _mm512_xor_si512(load(p1), w0);
            let t = _mm512_gf2p8affine_epi64_epi8(w1, m, 0);
            w0 = _mm512_xor_si512(w0, t);
            store(p0, w0);
            store(p1, w1);
        }
        if !tail0.is_empty() {
            let mut w0 = load_partial(tail0);
            let w1 = _mm512_xor_si512(load_partial(tail1), w0);
            let t = _mm512_gf2p8affine_epi64_epi8(w1, m, 0);
            w0 = _mm512_xor_si512(w0, t);
            store_partial(tail0, w0);
            store_partial(tail1, w1);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn fwd_dit4(
    [mut w0, mut w1, mut w2, mut w3]: [__m512i; 4],
    m01: __m512i,
    m23: __m512i,
    m02: __m512i,
) -> [__m512i; 4] {
    // Wide level: (w0, w2) and (w1, w3), both with m02. The two chains are independent, so the
    // multiplies are issued together.
    w0 = _mm512_xor_si512(w0, _mm512_gf2p8affine_epi64_epi8(w2, m02, 0));
    w1 = _mm512_xor_si512(w1, _mm512_gf2p8affine_epi64_epi8(w3, m02, 0));
    w2 = _mm512_xor_si512(w2, w0);
    w3 = _mm512_xor_si512(w3, w1);

    // Narrow level: (w0, w1) with m01, (w2, w3) with m23.
    w0 = _mm512_xor_si512(w0, _mm512_gf2p8affine_epi64_epi8(w1, m01, 0));
    w2 = _mm512_xor_si512(w2, _mm512_gf2p8affine_epi64_epi8(w3, m23, 0));
    w1 = _mm512_xor_si512(w1, w0);
    w3 = _mm512_xor_si512(w3, w2);

    [w0, w1, w2, w3]
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn butterfly_fwd_dit4<G: Gf2p8>(node: Dit4Node<'_, G>, m01: u64, m23: u64, m02: u64) {
    let m01 = _mm512_set1_epi64(m01 as i64);
    let m23 = _mm512_set1_epi64(m23 as i64);
    let m02 = _mm512_set1_epi64(m02 as i64);

    for tup in node.split() {
        let (chunks, tails) = tup.into_chunks::<W>();
        for chunk in chunks {
            let words = fwd_dit4(chunk.each_ref().map(|p| load(p)), m01, m23, m02);
            for (p, w) in chunk.into_iter().zip(words) {
                store(p, w);
            }
        }
        if !tails[0].is_empty() {
            let words = fwd_dit4(tails.each_ref().map(|t| load_partial(t)), m01, m23, m02);
            for (tail, w) in tails.into_iter().zip(words) {
                store_partial(tail, w);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn fwd_dit4_zero([w0, mut w1, mut w2, mut w3]: [__m512i; 4], m23: __m512i) -> [__m512i; 3] {
    // Wide level
    w2 = _mm512_xor_si512(w2, w0);
    w3 = _mm512_xor_si512(w3, w1);

    // Narrow level
    w2 = _mm512_xor_si512(w2, _mm512_gf2p8affine_epi64_epi8(w3, m23, 0));
    w1 = _mm512_xor_si512(w1, w0);
    w3 = _mm512_xor_si512(w3, w2);

    [w1, w2, w3]
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn butterfly_fwd_dit4_zero<G: Gf2p8>(node: Dit4Node<'_, G>, m23: u64) {
    let m23 = _mm512_set1_epi64(m23 as i64);

    for tup in node.split() {
        let (chunks, tails) = tup.into_chunks::<W>();
        for chunk in chunks {
            let words = fwd_dit4_zero(chunk.each_ref().map(|p| load(p)), m23);
            for (p, w) in chunk.into_iter().skip(1).zip(words) {
                store(p, w);
            }
        }
        if !tails[0].is_empty() {
            let words = fwd_dit4_zero(tails.each_ref().map(|t| load_partial(t)), m23);
            for (tail, w) in tails.into_iter().skip(1).zip(words) {
                store_partial(tail, w);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn inv_dit4(
    [mut w0, mut w1, mut w2, mut w3]: [__m512i; 4],
    m01: __m512i,
    m23: __m512i,
    m02: __m512i,
) -> [__m512i; 4] {
    // Narrow level: (w0, w1) with m01, (w2, w3) with m23.
    w3 = _mm512_xor_si512(w3, w2);
    w1 = _mm512_xor_si512(w1, w0);
    w2 = _mm512_xor_si512(w2, _mm512_gf2p8affine_epi64_epi8(w3, m23, 0));
    w0 = _mm512_xor_si512(w0, _mm512_gf2p8affine_epi64_epi8(w1, m01, 0));

    // Wide level: (w0, w2) and (w1, w3), both with m02. The two chains
    // are independent, so the multiplies are issued together.
    w3 = _mm512_xor_si512(w3, w1);
    w2 = _mm512_xor_si512(w2, w0);
    w1 = _mm512_xor_si512(w1, _mm512_gf2p8affine_epi64_epi8(w3, m02, 0));
    w0 = _mm512_xor_si512(w0, _mm512_gf2p8affine_epi64_epi8(w2, m02, 0));

    [w0, w1, w2, w3]
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn butterfly_inv_dit4<G: Gf2p8>(node: Dit4Node<'_, G>, m01: u64, m23: u64, m02: u64) {
    let m01 = _mm512_set1_epi64(m01 as i64);
    let m23 = _mm512_set1_epi64(m23 as i64);
    let m02 = _mm512_set1_epi64(m02 as i64);

    for tup in node.split() {
        let (chunks, tails) = tup.into_chunks::<W>();
        for chunk in chunks {
            let words = inv_dit4(chunk.each_ref().map(|p| load(p)), m01, m23, m02);
            for (p, w) in chunk.into_iter().zip(words) {
                store(p, w);
            }
        }
        if !tails[0].is_empty() {
            let words = inv_dit4(tails.each_ref().map(|t| load_partial(t)), m01, m23, m02);
            for (tail, w) in tails.into_iter().zip(words) {
                store_partial(tail, w);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn inv_dit4_zero([w0, mut w1, mut w2, mut w3]: [__m512i; 4], m23: __m512i) -> [__m512i; 3] {
    // Narrow level: (w0, w1) with m01, (w2, w3) with m23.
    w3 = _mm512_xor_si512(w3, w2);
    w1 = _mm512_xor_si512(w1, w0);
    w2 = _mm512_xor_si512(w2, _mm512_gf2p8affine_epi64_epi8(w3, m23, 0));

    // Wide level: (w0, w2) and (w1, w3), both with m02. The two chains
    // are independent, so the multiplies are issued together.
    w3 = _mm512_xor_si512(w3, w1);
    w2 = _mm512_xor_si512(w2, w0);

    [w1, w2, w3]
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn butterfly_inv_dit4_zero<G: Gf2p8>(node: Dit4Node<'_, G>, m23: u64) {
    let m23 = _mm512_set1_epi64(m23 as i64);

    for tup in node.split() {
        let (chunks, tails) = tup.into_chunks::<W>();
        for chunk in chunks {
            let words = inv_dit4_zero(chunk.each_ref().map(|p| load(p)), m23);
            for (p, w) in chunk.into_iter().skip(1).zip(words) {
                store(p, w);
            }
        }
        if !tails[0].is_empty() {
            let words = inv_dit4_zero(tails.each_ref().map(|t| load_partial(t)), m23);
            for (tail, w) in tails.into_iter().skip(1).zip(words) {
                store_partial(tail, w);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn scale<G: Gf2p8>(src: &[G], dst: &mut [G], mat: __m512i) {
    let (src_chunks, src_tail) = src.as_chunks::<W>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<W>();

    for (s, d) in src_chunks.iter().zip(dst_chunks) {
        store(d, _mm512_gf2p8affine_epi64_epi8(load(s), mat, 0));
    }
    if !src_tail.is_empty() {
        let w = _mm512_gf2p8affine_epi64_epi8(load_partial(src_tail), mat, 0);
        store_partial(dst_tail, w);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn scale_add<G: Gf2p8>(src: &[G], dst: &mut [G], mat: __m512i) {
    let (src_chunks, src_tail) = src.as_chunks::<W>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<W>();

    for (s, d) in src_chunks.iter().zip(dst_chunks) {
        let mut w = load(d);
        let r = _mm512_gf2p8affine_epi64_epi8(load(s), mat, 0);
        w = _mm512_xor_si512(w, r);
        store(d, w);
    }
    if !src_tail.is_empty() {
        let mut w = load_partial(dst_tail);
        let r = _mm512_gf2p8affine_epi64_epi8(load_partial(src_tail), mat, 0);
        w = _mm512_xor_si512(w, r);
        store_partial(dst_tail, w);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn scale_in_place<G: Gf2p8>(dst: &mut [G], mat: __m512i) {
    let (chunks, tail) = dst.as_chunks_mut::<W>();

    for d in chunks {
        store(d, _mm512_gf2p8affine_epi64_epi8(load(d), mat, 0));
    }
    if !tail.is_empty() {
        let w = _mm512_gf2p8affine_epi64_epi8(load_partial(tail), mat, 0);
        store_partial(tail, w);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn fft_sharded_dit4_inner_tail_cantor(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = GfniKernel<Gf2p8_11d, CantorBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K1_O0,
                &cantor::FFT_DIT4_GFNI_K1_O0_TAIL,
            ),
            2 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K2_O0,
                &cantor::FFT_DIT4_GFNI_K2_O0_TAIL,
            ),
            3 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K3_O0,
                &cantor::FFT_DIT4_GFNI_K3_O0_TAIL,
            ),
            4 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K4_O0,
                &cantor::FFT_DIT4_GFNI_K4_O0_TAIL,
            ),
            5 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K5_O0,
                &cantor::FFT_DIT4_GFNI_K5_O0_TAIL,
            ),
            6 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K6_O0,
                &cantor::FFT_DIT4_GFNI_K6_O0_TAIL,
            ),
            7 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K7_O0,
                &cantor::FFT_DIT4_GFNI_K7_O0_TAIL,
            ),
            8 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_GFNI_K8_O0,
                &cantor::FFT_DIT4_GFNI_K8_O0_TAIL,
            ),
            _ => unreachable!("k={k} must be in 1..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn fft_sharded_dit4_outer_tail_cantor(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = GfniKernel<Gf2p8_11d, CantorBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K1_O0,
                cantor::IFFT_DIT4_GFNI_K1_O0_TAIL.as_ref(),
            ),
            2 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K2_O0,
                cantor::IFFT_DIT4_GFNI_K2_O0_TAIL.as_ref(),
            ),
            3 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K3_O0,
                cantor::IFFT_DIT4_GFNI_K3_O0_TAIL.as_ref(),
            ),
            4 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K4_O0,
                cantor::IFFT_DIT4_GFNI_K4_O0_TAIL.as_ref(),
            ),
            5 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K5_O0,
                cantor::IFFT_DIT4_GFNI_K5_O0_TAIL.as_ref(),
            ),
            6 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K6_O0,
                cantor::IFFT_DIT4_GFNI_K6_O0_TAIL.as_ref(),
            ),
            7 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K7_O0,
                cantor::IFFT_DIT4_GFNI_K7_O0_TAIL.as_ref(),
            ),
            8 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K8_O0,
                cantor::IFFT_DIT4_GFNI_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn ifft_sharded_dit4_outer_tail_cantor(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = GfniKernel<Gf2p8_11d, CantorBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K1_O0,
                cantor::IFFT_DIT4_GFNI_K1_O0_TAIL.as_ref(),
            ),
            2 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K2_O0,
                cantor::IFFT_DIT4_GFNI_K2_O0_TAIL.as_ref(),
            ),
            3 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K3_O0,
                cantor::IFFT_DIT4_GFNI_K3_O0_TAIL.as_ref(),
            ),
            4 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K4_O0,
                cantor::IFFT_DIT4_GFNI_K4_O0_TAIL.as_ref(),
            ),
            5 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K5_O0,
                cantor::IFFT_DIT4_GFNI_K5_O0_TAIL.as_ref(),
            ),
            6 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K6_O0,
                cantor::IFFT_DIT4_GFNI_K6_O0_TAIL.as_ref(),
            ),
            7 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K7_O0,
                cantor::IFFT_DIT4_GFNI_K7_O0_TAIL.as_ref(),
            ),
            8 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_GFNI_K8_O0,
                cantor::IFFT_DIT4_GFNI_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::ifft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn fft_sharded_dit4_inner_tail_standard(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = GfniKernel<Gf2p8_11d, StandardBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K1_O0,
                &standard::FFT_DIT4_GFNI_K1_O0_TAIL,
            ),
            2 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K2_O0,
                &standard::FFT_DIT4_GFNI_K2_O0_TAIL,
            ),
            3 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K3_O0,
                &standard::FFT_DIT4_GFNI_K3_O0_TAIL,
            ),
            4 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K4_O0,
                &standard::FFT_DIT4_GFNI_K4_O0_TAIL,
            ),
            5 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K5_O0,
                &standard::FFT_DIT4_GFNI_K5_O0_TAIL,
            ),
            6 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K6_O0,
                &standard::FFT_DIT4_GFNI_K6_O0_TAIL,
            ),
            7 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K7_O0,
                &standard::FFT_DIT4_GFNI_K7_O0_TAIL,
            ),
            8 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_GFNI_K8_O0,
                &standard::FFT_DIT4_GFNI_K8_O0_TAIL,
            ),
            _ => unreachable!("k={k} must be in 1..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn fft_sharded_dit4_outer_tail_standard(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = GfniKernel<Gf2p8_11d, StandardBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K1_O0,
                standard::IFFT_DIT4_GFNI_K1_O0_TAIL.as_ref(),
            ),
            2 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K2_O0,
                standard::IFFT_DIT4_GFNI_K2_O0_TAIL.as_ref(),
            ),
            3 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K3_O0,
                standard::IFFT_DIT4_GFNI_K3_O0_TAIL.as_ref(),
            ),
            4 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K4_O0,
                standard::IFFT_DIT4_GFNI_K4_O0_TAIL.as_ref(),
            ),
            5 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K5_O0,
                standard::IFFT_DIT4_GFNI_K5_O0_TAIL.as_ref(),
            ),
            6 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K6_O0,
                standard::IFFT_DIT4_GFNI_K6_O0_TAIL.as_ref(),
            ),
            7 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K7_O0,
                standard::IFFT_DIT4_GFNI_K7_O0_TAIL.as_ref(),
            ),
            8 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K8_O0,
                standard::IFFT_DIT4_GFNI_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "avx512f,avx512bw,gfni")]
fn ifft_sharded_dit4_outer_tail_standard(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = GfniKernel<Gf2p8_11d, StandardBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K1_O0,
                standard::IFFT_DIT4_GFNI_K1_O0_TAIL.as_ref(),
            ),
            2 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K2_O0,
                standard::IFFT_DIT4_GFNI_K2_O0_TAIL.as_ref(),
            ),
            3 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K3_O0,
                standard::IFFT_DIT4_GFNI_K3_O0_TAIL.as_ref(),
            ),
            4 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K4_O0,
                standard::IFFT_DIT4_GFNI_K4_O0_TAIL.as_ref(),
            ),
            5 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K5_O0,
                standard::IFFT_DIT4_GFNI_K5_O0_TAIL.as_ref(),
            ),
            6 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K6_O0,
                standard::IFFT_DIT4_GFNI_K6_O0_TAIL.as_ref(),
            ),
            7 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K7_O0,
                standard::IFFT_DIT4_GFNI_K7_O0_TAIL.as_ref(),
            ),
            8 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_GFNI_K8_O0,
                standard::IFFT_DIT4_GFNI_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::ifft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[derive(Default)]
pub struct GfniKernel<G: Gf2p8Lut, B: SubspaceBasisLut<G>>(PhantomData<(G, B)>);

impl Kernel<Gf2p8_11d, CantorBasisLut11d> for GfniKernel<Gf2p8_11d, CantorBasisLut11d> {
    const ALIGN: usize = W;

    type Multiplier = u64;

    const NODE_MUL: &'static [Self::Multiplier; 510] = &cantor::NODE_MUL_GFNI;

    fn mul_table(twiddle: Gf2p8_11d) -> Self::Multiplier {
        twiddle.gfni_mul_matrix_lut()
    }

    fn is_zero_mul(m: &Self::Multiplier) -> bool {
        *m == 0
    }

    fn butterfly_fwd_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit2(node, m);
        }
    }

    fn butterfly_fwd_dit2_zero(node: Dit2Node<'_, Gf2p8_11d>) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit2_zero(node);
        }
    }

    fn butterfly_fwd_dit4(
        node: Dit4Node<'_, Gf2p8_11d>,
        m01: Self::Multiplier,
        m23: Self::Multiplier,
        m02: Self::Multiplier,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_fwd_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit4_zero(node, m23);
        }
    }

    fn butterfly_inv_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_inv_dit2(node, m);
        }
    }

    fn butterfly_inv_dit4(
        node: Dit4Node<'_, Gf2p8_11d>,
        m01: Self::Multiplier,
        m23: Self::Multiplier,
        m02: Self::Multiplier,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_inv_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_inv_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_inv_dit4_zero(node, m23);
        }
    }

    fn fft_sharded_dit4_inner_tail(
        shards: &mut [Gf2p8_11d],
        shard_len: usize,
        k: u8,
        coords: usize,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            fft_sharded_dit4_inner_tail_cantor(shards, shard_len, k, coords);
        }
    }

    fn fft_sharded_dit4_outer_tail(
        shards: &mut [Gf2p8_11d],
        shard_len: usize,
        k: u8,
        coords: usize,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            fft_sharded_dit4_outer_tail_cantor(shards, shard_len, k, coords);
        }
    }

    fn ifft_sharded_dit4_outer_tail(
        shards: &mut [Gf2p8_11d],
        shard_len: usize,
        k: u8,
        coords: usize,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            ifft_sharded_dit4_outer_tail_cantor(shards, shard_len, k, coords);
        }
    }

    fn scale(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        let mat = unsafe { _mm512_set1_epi64(scalar.gfni_mul_matrix_lut() as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale(src, dst, mat) }
    }

    fn scale_add(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        let mat = unsafe { _mm512_set1_epi64(scalar.gfni_mul_matrix_lut() as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale_add(src, dst, mat) }
    }

    fn scale_in_place(dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        let mat = unsafe { _mm512_set1_epi64(scalar.gfni_mul_matrix_lut() as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale_in_place(dst, mat) }
    }

    fn scale_by_log(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = unsafe { _mm512_set1_epi64(GFNI_MUL_BY_LOG[log_m.0 as usize] as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale(src, dst, m) };
    }

    fn scale_in_place_by_log(dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = unsafe { _mm512_set1_epi64(GFNI_MUL_BY_LOG[log_m.0 as usize] as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale_in_place(dst, m) };
    }
}

impl Kernel<Gf2p8_11d, StandardBasisLut11d> for GfniKernel<Gf2p8_11d, StandardBasisLut11d> {
    const ALIGN: usize = W;

    type Multiplier = u64;

    const NODE_MUL: &'static [Self::Multiplier; 510] = &standard::NODE_MUL_GFNI;

    fn mul_table(twiddle: Gf2p8_11d) -> Self::Multiplier {
        twiddle.gfni_mul_matrix_lut()
    }

    fn is_zero_mul(m: &Self::Multiplier) -> bool {
        *m == 0
    }

    fn butterfly_fwd_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit2(node, m);
        }
    }

    fn butterfly_fwd_dit2_zero(node: Dit2Node<'_, Gf2p8_11d>) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit2_zero(node);
        }
    }

    fn butterfly_fwd_dit4(
        node: Dit4Node<'_, Gf2p8_11d>,
        m01: Self::Multiplier,
        m23: Self::Multiplier,
        m02: Self::Multiplier,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_fwd_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_fwd_dit4_zero(node, m23);
        }
    }

    fn butterfly_inv_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_inv_dit2(node, m);
        }
    }

    fn butterfly_inv_dit4(
        node: Dit4Node<'_, Gf2p8_11d>,
        m01: Self::Multiplier,
        m23: Self::Multiplier,
        m02: Self::Multiplier,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_inv_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_inv_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            butterfly_inv_dit4_zero(node, m23);
        }
    }

    fn fft_sharded_dit4_inner_tail(
        shards: &mut [Gf2p8_11d],
        shard_len: usize,
        k: u8,
        coords: usize,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            fft_sharded_dit4_inner_tail_standard(shards, shard_len, k, coords);
        }
    }

    fn fft_sharded_dit4_outer_tail(
        shards: &mut [Gf2p8_11d],
        shard_len: usize,
        k: u8,
        coords: usize,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            fft_sharded_dit4_outer_tail_standard(shards, shard_len, k, coords);
        }
    }

    fn ifft_sharded_dit4_outer_tail(
        shards: &mut [Gf2p8_11d],
        shard_len: usize,
        k: u8,
        coords: usize,
    ) {
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe {
            ifft_sharded_dit4_outer_tail_standard(shards, shard_len, k, coords);
        }
    }

    fn scale(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        let mat = unsafe { _mm512_set1_epi64(scalar.gfni_mul_matrix_lut() as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale(src, dst, mat) }
    }

    fn scale_add(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        let mat = unsafe { _mm512_set1_epi64(scalar.gfni_mul_matrix_lut() as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale_add(src, dst, mat) }
    }

    fn scale_in_place(dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        let mat = unsafe { _mm512_set1_epi64(scalar.gfni_mul_matrix_lut() as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale_in_place(dst, mat) }
    }

    fn scale_by_log(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = unsafe { _mm512_set1_epi64(GFNI_MUL_BY_LOG[log_m.0 as usize] as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale(src, dst, m) };
    }

    fn scale_in_place_by_log(dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = unsafe { _mm512_set1_epi64(GFNI_MUL_BY_LOG[log_m.0 as usize] as i64) };
        // SAFETY: Requires AVX512-GFNI and compiles only when AVX512-GFNI is enabled.
        unsafe { scale_in_place(dst, m) };
    }
}
