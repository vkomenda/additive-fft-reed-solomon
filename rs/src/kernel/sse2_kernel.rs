use super::{Dit2Node, Dit4Node, Kernel};
use crate::gf2p8lut::{Gf2p8Lut, SubspaceBasisLut};
use crate::poly_11d_lut::generated::{EXP_TABLE, cantor, standard};
use crate::poly_11d_lut::{CantorBasisLut11d, StandardBasisLut11d};
use additive_fft_reed_solomon_gf2p8::{Gf2p8, Gf2p8_11d, Z255};
use core::arch::x86_64::*;
use std::marker::PhantomData;

const W: usize = 16;

type Multiplier = u8;

#[inline]
#[target_feature(enable = "sse2")]
fn load<T: Copy>(chunk: &[T; W]) -> __m128i {
    // Panic at compile time if the element type is not a byte.
    const { assert!(size_of::<T>() == 1) };
    // SAFETY: `chunk` is a valid reference to 16 bytes. loadu has no alignment requirement.
    unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "sse2")]
fn store<G: Gf2p8>(chunk: &mut [G; W], v: __m128i) {
    // SAFETY: `chunk` is a valid reference to 16 bytes. storeu has no alignment requirement.
    unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast(), v) }
}

/// x · 2 in GF(2^8) mod G::POLY, bytewise.
#[inline]
#[target_feature(enable = "sse2")]
fn xtime<G: Gf2p8>(x: __m128i) -> __m128i {
    let carry = _mm_cmplt_epi8(x, _mm_setzero_si128());
    let shifted = _mm_add_epi8(x, x); // bytewise x << 1
    _mm_xor_si128(shifted, _mm_and_si128(carry, _mm_set1_epi8(G::POLY as i8)))
}

#[inline]
#[target_feature(enable = "sse2")]
fn mul_consts<G: Gf2p8>(c: Multiplier) -> [__m128i; 8] {
    let mut v = _mm_set1_epi8(c as i8);
    std::array::from_fn(|_| {
        let out = v;
        v = xtime::<G>(v);
        out
    })
}

/// x·c given the node's mul_consts(c): XOR of c·2^i over the set bits i of x.
#[inline]
#[target_feature(enable = "sse2")]
fn mul_vec_inner(mut x: __m128i, tv: &[__m128i; 8]) -> __m128i {
    let zero = _mm_setzero_si128();
    let mut acc = zero;
    for i in (0..8).rev() {
        let bit = _mm_cmplt_epi8(x, zero); // 0xff where bit i is set
        acc = _mm_xor_si128(acc, _mm_and_si128(bit, tv[i]));
        x = _mm_add_epi8(x, x); // next bit into the sign
    }
    acc
}

#[target_feature(enable = "sse2")]
fn butterfly_fwd_dit2<G: Gf2p8Lut>(node: Dit2Node<'_, G>, m: Multiplier) {
    let mv = mul_consts::<G>(m);

    for tup in node.split() {
        let (chunks, [tail0, tail1]) = tup.into_chunks::<W>();
        for [p0, p1] in chunks {
            let mut w1 = load(p1);
            let w0 = _mm_xor_si128(load(p0), mul_vec_inner(w1, &mv));
            w1 = _mm_xor_si128(w1, w0);
            store(p0, w0);
            store(p1, w1);
        }
        for (x, y) in tail0.iter_mut().zip(tail1) {
            let g0 = x.add(y.mul_lut(G::from(m)));
            *x = g0;
            *y = y.add(g0);
        }
    }
}

#[target_feature(enable = "sse2")]
fn butterfly_fwd_dit2_zero<G: Gf2p8>(node: Dit2Node<'_, G>) {
    for tup in node.split() {
        let (chunks, [tail0, tail1]) = tup.into_chunks::<W>();
        for [p0, p1] in chunks {
            let w1 = _mm_xor_si128(load(p1), load(p0));
            store(p1, w1);
        }
        for (x, y) in tail0.iter_mut().zip(tail1) {
            *y = y.add(*x);
        }
    }
}

#[target_feature(enable = "sse2")]
fn butterfly_inv_dit2<G: Gf2p8Lut>(node: Dit2Node<'_, G>, m: Multiplier) {
    let mv = mul_consts::<G>(m);

    for tup in node.split() {
        let (chunks, [tail0, tail1]) = tup.into_chunks::<W>();
        for [p0, p1] in chunks {
            let mut w0 = load(p0);
            let w1 = _mm_xor_si128(load(p1), w0);
            w0 = _mm_xor_si128(w0, mul_vec_inner(w1, &mv));
            store(p0, w0);
            store(p1, w1);
        }
        for (x, y) in tail0.iter_mut().zip(tail1) {
            *y = x.add(*y);
            *x = x.add(y.mul_lut(G::from(m)));
        }
    }
}

#[target_feature(enable = "sse2")]
fn butterfly_fwd_dit4<G: Gf2p8Lut>(
    node: Dit4Node<'_, G>,
    m01: Multiplier,
    m23: Multiplier,
    m02: Multiplier,
) {
    let m02v = mul_consts::<G>(m02);
    let m01v = mul_consts::<G>(m01);
    let m23v = mul_consts::<G>(m23);

    for tup in node.split() {
        let (chunks, [tail0, tail1, tail2, tail3]) = tup.into_chunks::<W>();
        for [p0, p1, p2, p3] in chunks {
            let mut w0 = load(p0);
            let mut w1 = load(p1);
            let mut w2 = load(p2);
            let mut w3 = load(p3);

            // Wide level: (w0, w2) and (w1, w3), both with m02.
            w0 = _mm_xor_si128(w0, mul_vec_inner(w2, &m02v));
            w1 = _mm_xor_si128(w1, mul_vec_inner(w3, &m02v));
            w2 = _mm_xor_si128(w2, w0);
            w3 = _mm_xor_si128(w3, w1);

            // Narrow level: (w0, w1) with m01, (w2, w3) with m23.
            w0 = _mm_xor_si128(w0, mul_vec_inner(w1, &m01v));
            w2 = _mm_xor_si128(w2, mul_vec_inner(w3, &m23v));
            w1 = _mm_xor_si128(w1, w0);
            w3 = _mm_xor_si128(w3, w2);

            store(p0, w0);
            store(p1, w1);
            store(p2, w2);
            store(p3, w3);
        }

        for (((x0, x1), x2), x3) in tail0.iter_mut().zip(tail1).zip(tail2).zip(tail3) {
            let (mut w0, mut w1, mut w2, mut w3) = (*x0, *x1, *x2, *x3);
            w0 = w0.add(w2.mul_lut(G::from(m02)));
            w1 = w1.add(w3.mul_lut(G::from(m02)));
            w2 = w2.add(w0);
            w3 = w3.add(w1);
            w0 = w0.add(w1.mul_lut(G::from(m01)));
            w2 = w2.add(w3.mul_lut(G::from(m23)));
            w1 = w1.add(w0);
            w3 = w3.add(w2);
            (*x0, *x1, *x2, *x3) = (w0, w1, w2, w3);
        }
    }
}

#[target_feature(enable = "sse2")]
fn butterfly_fwd_dit4_zero<G: Gf2p8Lut>(node: Dit4Node<'_, G>, m23: Multiplier) {
    let m23v = mul_consts::<G>(m23);

    for tup in node.split() {
        let (chunks, [tail0, tail1, tail2, tail3]) = tup.into_chunks::<W>();
        for [p0, p1, p2, p3] in chunks {
            let w0 = load(p0);
            let mut w1 = load(p1);
            let mut w2 = load(p2);
            let mut w3 = load(p3);

            // Wide level: (w0, w2) and (w1, w3), both with m02.
            w2 = _mm_xor_si128(w2, w0);
            w3 = _mm_xor_si128(w3, w1);

            // Narrow level: (w0, w1) with m01, (w2, w3) with m23.
            w2 = _mm_xor_si128(w2, mul_vec_inner(w3, &m23v));
            w1 = _mm_xor_si128(w1, w0);
            w3 = _mm_xor_si128(w3, w2);

            store(p1, w1);
            store(p2, w2);
            store(p3, w3);
        }

        for (((x0, x1), x2), x3) in tail0.iter_mut().zip(tail1).zip(tail2).zip(tail3) {
            let (w0, mut w1, mut w2, mut w3) = (*x0, *x1, *x2, *x3);
            w2 = w2.add(w0);
            w3 = w3.add(w1);
            w2 = w2.add(w3.mul_lut(G::from(m23)));
            w1 = w1.add(w0);
            w3 = w3.add(w2);
            (*x1, *x2, *x3) = (w1, w2, w3);
        }
    }
}

#[target_feature(enable = "sse2")]
fn butterfly_inv_dit4<G: Gf2p8Lut>(
    node: Dit4Node<'_, G>,
    m01: Multiplier,
    m23: Multiplier,
    m02: Multiplier,
) {
    let m02v = mul_consts::<G>(m02);
    let m01v = mul_consts::<G>(m01);
    let m23v = mul_consts::<G>(m23);

    for tup in node.split() {
        let (chunks, [tail0, tail1, tail2, tail3]) = tup.into_chunks::<W>();
        for [p0, p1, p2, p3] in chunks {
            let mut w0 = load(p0);
            let mut w1 = load(p1);
            let mut w2 = load(p2);
            let mut w3 = load(p3);

            // Narrow level: (w0, w1) with m01, (w2, w3) with m23.
            w3 = _mm_xor_si128(w3, w2);
            w1 = _mm_xor_si128(w1, w0);
            w2 = _mm_xor_si128(w2, mul_vec_inner(w3, &m23v));
            w0 = _mm_xor_si128(w0, mul_vec_inner(w1, &m01v));

            // Wide level: (w0, w2) and (w1, w3), both with m02.
            w3 = _mm_xor_si128(w3, w1);
            w2 = _mm_xor_si128(w2, w0);
            w1 = _mm_xor_si128(w1, mul_vec_inner(w3, &m02v));
            w0 = _mm_xor_si128(w0, mul_vec_inner(w2, &m02v));

            store(p0, w0);
            store(p1, w1);
            store(p2, w2);
            store(p3, w3);
        }

        for (((x0, x1), x2), x3) in tail0.iter_mut().zip(tail1).zip(tail2).zip(tail3) {
            let (mut w0, mut w1, mut w2, mut w3) = (*x0, *x1, *x2, *x3);
            w3 = w3.add(w2);
            w1 = w1.add(w0);
            w2 = w2.add(w3.mul_lut(G::from(m23)));
            w0 = w0.add(w1.mul_lut(G::from(m01)));
            w3 = w3.add(w1);
            w2 = w2.add(w0);
            w1 = w1.add(w3.mul_lut(G::from(m02)));
            w0 = w0.add(w2.mul_lut(G::from(m02)));
            (*x0, *x1, *x2, *x3) = (w0, w1, w2, w3);
        }
    }
}

#[target_feature(enable = "sse2")]
fn butterfly_inv_dit4_zero<G: Gf2p8Lut>(node: Dit4Node<'_, G>, m23: Multiplier) {
    let m23v = mul_consts::<G>(m23);

    for tup in node.split() {
        let (chunks, [tail0, tail1, tail2, tail3]) = tup.into_chunks::<W>();
        for [p0, p1, p2, p3] in chunks {
            let w0 = load(p0);
            let mut w1 = load(p1);
            let mut w2 = load(p2);
            let mut w3 = load(p3);

            // Narrow level: (w0, w1) with m01, (w2, w3) with m23.
            w3 = _mm_xor_si128(w3, w2);
            w1 = _mm_xor_si128(w1, w0);
            w2 = _mm_xor_si128(w2, mul_vec_inner(w3, &m23v));

            // Wide level: (w0, w2) and (w1, w3), both with m02.
            w3 = _mm_xor_si128(w3, w1);
            w2 = _mm_xor_si128(w2, w0);

            store(p1, w1);
            store(p2, w2);
            store(p3, w3);
        }

        for (((x0, x1), x2), x3) in tail0.iter_mut().zip(tail1).zip(tail2).zip(tail3) {
            let (w0, mut w1, mut w2, mut w3) = (*x0, *x1, *x2, *x3);
            w3 = w3.add(w2);
            w1 = w1.add(w0);
            w2 = w2.add(w3.mul_lut(G::from(m23)));
            w3 = w3.add(w1);
            w2 = w2.add(w0);
            (*x1, *x2, *x3) = (w1, w2, w3);
        }
    }
}

#[target_feature(enable = "sse2")]
fn scale<G: Gf2p8Lut>(src: &[G], dst: &mut [G], m: Multiplier) {
    debug_assert_eq!(src.len(), dst.len());
    let mv = mul_consts::<G>(m);

    let (src_chunks, src_tail) = src.as_chunks::<W>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<W>();

    for (s, d) in src_chunks.iter().zip(dst_chunks) {
        store(d, mul_vec_inner(load(s), &mv));
    }
    for (x, y) in src_tail.iter().zip(dst_tail) {
        *y = x.mul_lut(G::from(m));
    }
}

#[target_feature(enable = "sse2")]
fn scale_add<G: Gf2p8Lut>(src: &[G], dst: &mut [G], m: Multiplier) {
    let mv = mul_consts::<G>(m);

    let (src_chunks, src_tail) = src.as_chunks::<W>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<W>();

    for (s, d) in src_chunks.iter().zip(dst_chunks) {
        let mut w = load(d);
        let r = mul_vec_inner(load(s), &mv);
        w = _mm_xor_si128(w, r);
        store(d, w);
    }
    for (x, y) in src_tail.iter().zip(dst_tail) {
        let r = x.mul_lut(G::from(m));
        *y = y.add(r);
    }
}

#[target_feature(enable = "sse2")]
fn scale_in_place<G: Gf2p8Lut>(dst: &mut [G], m: Multiplier) {
    let mv = mul_consts::<G>(m);

    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<W>();

    for d in dst_chunks {
        store(d, mul_vec_inner(load(d), &mv));
    }
    for y in dst_tail {
        *y = y.mul_lut(G::from(m));
    }
}

#[target_feature(enable = "sse2")]
fn fft_sharded_dit4_inner_tail_cantor(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = Sse2Kernel<Gf2p8_11d, CantorBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K1_O0,
                &cantor::FFT_DIT4_PEASANT_K1_O0_TAIL,
            ),
            2 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K2_O0,
                &cantor::FFT_DIT4_PEASANT_K2_O0_TAIL,
            ),
            3 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K3_O0,
                &cantor::FFT_DIT4_PEASANT_K3_O0_TAIL,
            ),
            4 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K4_O0,
                &cantor::FFT_DIT4_PEASANT_K4_O0_TAIL,
            ),
            5 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K5_O0,
                &cantor::FFT_DIT4_PEASANT_K5_O0_TAIL,
            ),
            6 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K6_O0,
                &cantor::FFT_DIT4_PEASANT_K6_O0_TAIL,
            ),
            7 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K7_O0,
                &cantor::FFT_DIT4_PEASANT_K7_O0_TAIL,
            ),
            8 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &cantor::FFT_DIT4_PEASANT_K8_O0,
                &cantor::FFT_DIT4_PEASANT_K8_O0_TAIL,
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "sse2")]
fn fft_sharded_dit4_outer_tail_cantor(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = Sse2Kernel<Gf2p8_11d, CantorBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K1_O0,
                cantor::IFFT_DIT4_PEASANT_K1_O0_TAIL.as_ref(),
            ),
            2 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K2_O0,
                cantor::IFFT_DIT4_PEASANT_K2_O0_TAIL.as_ref(),
            ),
            3 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K3_O0,
                cantor::IFFT_DIT4_PEASANT_K3_O0_TAIL.as_ref(),
            ),
            4 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K4_O0,
                cantor::IFFT_DIT4_PEASANT_K4_O0_TAIL.as_ref(),
            ),
            5 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K5_O0,
                cantor::IFFT_DIT4_PEASANT_K5_O0_TAIL.as_ref(),
            ),
            6 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K6_O0,
                cantor::IFFT_DIT4_PEASANT_K6_O0_TAIL.as_ref(),
            ),
            7 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K7_O0,
                cantor::IFFT_DIT4_PEASANT_K7_O0_TAIL.as_ref(),
            ),
            8 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K8_O0,
                cantor::IFFT_DIT4_PEASANT_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "sse2")]
fn ifft_sharded_dit4_outer_tail_cantor(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = Sse2Kernel<Gf2p8_11d, CantorBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K1_O0,
                cantor::IFFT_DIT4_PEASANT_K1_O0_TAIL.as_ref(),
            ),
            2 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K2_O0,
                cantor::IFFT_DIT4_PEASANT_K2_O0_TAIL.as_ref(),
            ),
            3 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K3_O0,
                cantor::IFFT_DIT4_PEASANT_K3_O0_TAIL.as_ref(),
            ),
            4 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K4_O0,
                cantor::IFFT_DIT4_PEASANT_K4_O0_TAIL.as_ref(),
            ),
            5 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K5_O0,
                cantor::IFFT_DIT4_PEASANT_K5_O0_TAIL.as_ref(),
            ),
            6 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K6_O0,
                cantor::IFFT_DIT4_PEASANT_K6_O0_TAIL.as_ref(),
            ),
            7 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K7_O0,
                cantor::IFFT_DIT4_PEASANT_K7_O0_TAIL.as_ref(),
            ),
            8 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K8_O0,
                cantor::IFFT_DIT4_PEASANT_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        match (k, coords) {
            (0, _) => {}
            (1, 2) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K1_O2,
                cantor::IFFT_DIT4_PEASANT_K1_O2_TAIL.as_ref(),
            ),
            (2, 4) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K2_O4,
                cantor::IFFT_DIT4_PEASANT_K2_O4_TAIL.as_ref(),
            ),
            (3, 8) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K3_O8,
                cantor::IFFT_DIT4_PEASANT_K3_O8_TAIL.as_ref(),
            ),
            (4, 16) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K4_O16,
                cantor::IFFT_DIT4_PEASANT_K4_O16_TAIL.as_ref(),
            ),
            (5, 32) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K5_O32,
                cantor::IFFT_DIT4_PEASANT_K5_O32_TAIL.as_ref(),
            ),
            (6, 64) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K6_O64,
                cantor::IFFT_DIT4_PEASANT_K6_O64_TAIL.as_ref(),
            ),
            (7, 128) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &cantor::IFFT_DIT4_PEASANT_K7_O128,
                cantor::IFFT_DIT4_PEASANT_K7_O128_TAIL.as_ref(),
            ),
            _ => {
                K::ifft_sharded_dit4_indexed(shards, shard_len, k, coords);
            }
        }
    }
}

#[target_feature(enable = "sse2")]
fn fft_sharded_dit4_inner_tail_standard(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = Sse2Kernel<Gf2p8_11d, StandardBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K1_O0,
                &standard::FFT_DIT4_PEASANT_K1_O0_TAIL,
            ),
            2 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K2_O0,
                &standard::FFT_DIT4_PEASANT_K2_O0_TAIL,
            ),
            3 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K3_O0,
                &standard::FFT_DIT4_PEASANT_K3_O0_TAIL,
            ),
            4 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K4_O0,
                &standard::FFT_DIT4_PEASANT_K4_O0_TAIL,
            ),
            5 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K5_O0,
                &standard::FFT_DIT4_PEASANT_K5_O0_TAIL,
            ),
            6 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K6_O0,
                &standard::FFT_DIT4_PEASANT_K6_O0_TAIL,
            ),
            7 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K7_O0,
                &standard::FFT_DIT4_PEASANT_K7_O0_TAIL,
            ),
            8 => K::fft_sharded_dit4_inner_tail_with(
                shards,
                shard_len,
                k,
                &standard::FFT_DIT4_PEASANT_K8_O0,
                &standard::FFT_DIT4_PEASANT_K8_O0_TAIL,
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "sse2")]
fn fft_sharded_dit4_outer_tail_standard(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = Sse2Kernel<Gf2p8_11d, StandardBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K1_O0,
                standard::IFFT_DIT4_PEASANT_K1_O0_TAIL.as_ref(),
            ),
            2 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K2_O0,
                standard::IFFT_DIT4_PEASANT_K2_O0_TAIL.as_ref(),
            ),
            3 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K3_O0,
                standard::IFFT_DIT4_PEASANT_K3_O0_TAIL.as_ref(),
            ),
            4 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K4_O0,
                standard::IFFT_DIT4_PEASANT_K4_O0_TAIL.as_ref(),
            ),
            5 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K5_O0,
                standard::IFFT_DIT4_PEASANT_K5_O0_TAIL.as_ref(),
            ),
            6 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K6_O0,
                standard::IFFT_DIT4_PEASANT_K6_O0_TAIL.as_ref(),
            ),
            7 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K7_O0,
                standard::IFFT_DIT4_PEASANT_K7_O0_TAIL.as_ref(),
            ),
            8 => K::fft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K8_O0,
                standard::IFFT_DIT4_PEASANT_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        K::fft_sharded_dit4_indexed(shards, shard_len, k, coords);
    }
}

#[target_feature(enable = "sse2")]
fn ifft_sharded_dit4_outer_tail_standard(
    shards: &mut [Gf2p8_11d],
    shard_len: usize,
    k: u8,
    coords: usize,
) {
    type K = Sse2Kernel<Gf2p8_11d, StandardBasisLut11d>;

    if coords == 0 {
        match k {
            0 => {}
            1 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K1_O0,
                standard::IFFT_DIT4_PEASANT_K1_O0_TAIL.as_ref(),
            ),
            2 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K2_O0,
                standard::IFFT_DIT4_PEASANT_K2_O0_TAIL.as_ref(),
            ),
            3 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K3_O0,
                standard::IFFT_DIT4_PEASANT_K3_O0_TAIL.as_ref(),
            ),
            4 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K4_O0,
                standard::IFFT_DIT4_PEASANT_K4_O0_TAIL.as_ref(),
            ),
            5 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K5_O0,
                standard::IFFT_DIT4_PEASANT_K5_O0_TAIL.as_ref(),
            ),
            6 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K6_O0,
                standard::IFFT_DIT4_PEASANT_K6_O0_TAIL.as_ref(),
            ),
            7 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K7_O0,
                standard::IFFT_DIT4_PEASANT_K7_O0_TAIL.as_ref(),
            ),
            8 => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K8_O0,
                standard::IFFT_DIT4_PEASANT_K8_O0_TAIL.as_ref(),
            ),
            _ => unreachable!("k={k} must be in 0..=8"),
        }
    } else {
        match (k, coords) {
            (0, _) => {}
            (1, 2) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K1_O2,
                standard::IFFT_DIT4_PEASANT_K1_O2_TAIL.as_ref(),
            ),
            (2, 4) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K2_O4,
                standard::IFFT_DIT4_PEASANT_K2_O4_TAIL.as_ref(),
            ),
            (3, 8) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K3_O8,
                standard::IFFT_DIT4_PEASANT_K3_O8_TAIL.as_ref(),
            ),
            (4, 16) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K4_O16,
                standard::IFFT_DIT4_PEASANT_K4_O16_TAIL.as_ref(),
            ),
            (5, 32) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K5_O32,
                standard::IFFT_DIT4_PEASANT_K5_O32_TAIL.as_ref(),
            ),
            (6, 64) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K6_O64,
                standard::IFFT_DIT4_PEASANT_K6_O64_TAIL.as_ref(),
            ),
            (7, 128) => K::ifft_sharded_dit4_outer_tail_with(
                shards,
                shard_len,
                k,
                &standard::IFFT_DIT4_PEASANT_K7_O128,
                standard::IFFT_DIT4_PEASANT_K7_O128_TAIL.as_ref(),
            ),
            _ => {
                K::ifft_sharded_dit4_indexed(shards, shard_len, k, coords);
            }
        }
    }
}
#[derive(Default)]
pub struct Sse2Kernel<G: Gf2p8Lut, B: SubspaceBasisLut<G>>(PhantomData<(G, B)>);

impl Kernel<Gf2p8_11d, CantorBasisLut11d> for Sse2Kernel<Gf2p8_11d, CantorBasisLut11d> {
    const ALIGN: usize = W;

    type Multiplier = u8;

    const NODE_MUL: &'static [Self::Multiplier; 510] = &cantor::NODE_MUL_PEASANT;

    fn mul_table(t: Gf2p8_11d) -> Self::Multiplier {
        t.into()
    }

    fn is_zero_mul(m: &Self::Multiplier) -> bool {
        *m == 0
    }

    fn butterfly_fwd_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_fwd_dit2(node, m);
        }
    }

    fn butterfly_fwd_dit2_zero(node: Dit2Node<'_, Gf2p8_11d>) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_fwd_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_fwd_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_fwd_dit4_zero(node, m23);
        }
    }

    fn butterfly_inv_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_inv_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_inv_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            ifft_sharded_dit4_outer_tail_cantor(shards, shard_len, k, coords);
        }
    }

    fn scale(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            scale(src, dst, scalar.into());
        }
    }

    fn scale_add(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            scale_add(src, dst, scalar.into());
        }
    }

    fn scale_in_place(dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            scale_in_place(dst, scalar.into());
        }
    }

    fn scale_by_log(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = EXP_TABLE[log_m.0 as usize];
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe { scale(src, dst, m) };
    }

    fn scale_in_place_by_log(dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = EXP_TABLE[log_m.0 as usize];
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe { scale_in_place(dst, m) };
    }
}

impl Kernel<Gf2p8_11d, StandardBasisLut11d> for Sse2Kernel<Gf2p8_11d, StandardBasisLut11d> {
    const ALIGN: usize = W;

    type Multiplier = u8;

    const NODE_MUL: &'static [Self::Multiplier; 510] = &standard::NODE_MUL_PEASANT;

    fn mul_table(t: Gf2p8_11d) -> Self::Multiplier {
        t.into()
    }

    fn is_zero_mul(m: &Self::Multiplier) -> bool {
        *m == 0
    }

    fn butterfly_fwd_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_fwd_dit2(node, m);
        }
    }

    fn butterfly_fwd_dit2_zero(node: Dit2Node<'_, Gf2p8_11d>) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_fwd_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_fwd_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_fwd_dit4_zero(node, m23);
        }
    }

    fn butterfly_inv_dit2(node: Dit2Node<'_, Gf2p8_11d>, m: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            butterfly_inv_dit4(node, m01, m23, m02);
        }
    }

    fn butterfly_inv_dit4_zero(node: Dit4Node<'_, Gf2p8_11d>, m23: Self::Multiplier) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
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
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            ifft_sharded_dit4_outer_tail_standard(shards, shard_len, k, coords);
        }
    }

    fn scale(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            scale(src, dst, scalar.into());
        }
    }

    fn scale_add(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            scale_add(src, dst, scalar.into());
        }
    }

    fn scale_in_place(dst: &mut [Gf2p8_11d], scalar: Gf2p8_11d) {
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe {
            scale_in_place(dst, scalar.into());
        }
    }

    fn scale_by_log(src: &[Gf2p8_11d], dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = EXP_TABLE[log_m.0 as usize];
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe { scale(src, dst, m) };
    }

    fn scale_in_place_by_log(dst: &mut [Gf2p8_11d], log_m: Z255) {
        let m = EXP_TABLE[log_m.0 as usize];
        // SAFETY: Requires SSE2 and compiles only when SSE2 is enabled.
        unsafe { scale_in_place(dst, m) };
    }
}
