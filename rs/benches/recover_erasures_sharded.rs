mod common;

#[cfg(target_feature = "avx2")]
use additive_fft_reed_solomon::unstable::Avx2Kernel;
#[cfg(avx512_gfni)]
use additive_fft_reed_solomon::unstable::GfniKernel;
#[cfg(neon)]
use additive_fft_reed_solomon::unstable::NeonKernel;
#[cfg(target_feature = "sse2")]
use additive_fft_reed_solomon::unstable::Sse2Kernel;
#[cfg(target_feature = "ssse3")]
use additive_fft_reed_solomon::unstable::Ssse3Kernel;
use additive_fft_reed_solomon::unstable::{
    CantorBasisLut11d, Codec, Kernel, LutKernel, ParityFirst, ShardLayout, StandardBasisLut11d,
    SubspaceBasisLut,
};
use additive_fft_reed_solomon_gf2p8::{Gf2p8, Gf2p8_11d};
use common::*;
use criterion::{
    BatchSize, Bencher, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use rand::distr::{Distribution, Uniform};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;

macro_rules! bench_params {
    ($group:expr,
     $shard_len:expr,
     $rng:expr,
     $kernel:ty,
     $kernel_name:expr,
     $l:ty,
     [$(($n:expr, $t:expr)),* $(,)?]) => {
        $({
            let rs = Codec::<_, _, $kernel, $l, $n, $t>::new();
            $group.throughput(Throughput::Bytes((($n - $t) * $shard_len) as u64));
            $group.bench_with_input(
                BenchmarkId::new(format!("{}_N{}_T{}_aligned", $kernel_name, $n, $t), $shard_len),
                &$shard_len,
                |mut b, &shard_len| {
                    bench_recover_erasures_sharded_inner(&mut b, &rs, shard_len, &mut $rng, true);
                },
            );
            $group.bench_with_input(
                BenchmarkId::new(format!("{}_N{}_T{}_unaligned", $kernel_name, $n, $t), $shard_len),
                &$shard_len,
                |mut b, &shard_len| {
                    bench_recover_erasures_sharded_inner(&mut b, &rs, shard_len, &mut $rng, false);
                },
            );
        })*
    }
}

fn bench_recover_erasures_sharded_inner<B, K, L, const N: usize, const T: usize>(
    b: &mut Bencher<'_>,
    rs: &Codec<Gf2p8_11d, B, K, L, N, T>,
    shard_len: usize,
    rng: &mut impl Rng,
    is_aligned: bool,
) where
    B: SubspaceBasisLut<Gf2p8_11d> + Default,
    K: Kernel<Gf2p8_11d, B>,
    L: ShardLayout,
{
    b.iter_batched(
        || {
            let (mut codeword_backing, codeword_start) =
                generate_random_codeword(rs, shard_len, rng, is_aligned);
            // Choose T random distinct positions to erase
            let mut positions: Vec<usize> = (0..N).collect();
            // partial Fisher-Yates shuffle for T elements
            for i in 0..T {
                let j = Uniform::new(i, N).unwrap().sample(rng);
                positions.swap(i, j);
            }
            let mut erasure_positions = positions[..T].to_vec();
            erasure_positions.sort_unstable();

            for &pos in &erasure_positions {
                codeword_backing
                    [codeword_start + pos * shard_len..codeword_start + (pos + 1) * shard_len]
                    .fill(Gf2p8_11d::zero());
            }

            let workspace = aligned_buffer(N * shard_len);

            (
                codeword_backing,
                codeword_start,
                workspace,
                erasure_positions
                    .iter()
                    .map(|&p| p as u8)
                    .collect::<Vec<u8>>(),
            )
        },
        |(mut codeword_backing, codeword_start, mut workspace, erasure_positions)| {
            rs.recover_erasures_sharded(
                black_box(&mut codeword_backing[codeword_start..][..N * shard_len]),
                black_box(&mut workspace),
                shard_len,
                black_box(&erasure_positions),
            );
        },
        BatchSize::LargeInput,
    );
}

fn bench_recover_erasures_sharded(c: &mut Criterion) {
    let mut group = c.benchmark_group("recover_erasures_sharded");
    let mut rng = SmallRng::seed_from_u64(42);

    for shard_len in [64, 1024, 65600] {
        #[cfg(avx512_gfni)]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            GfniKernel<Gf2p8_11d, CantorBasisLut11d>,
            "gfni_cantor",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(avx512_gfni)]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            GfniKernel<Gf2p8_11d, StandardBasisLut11d>,
            "gfni_standard",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(target_feature = "avx2")]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            Avx2Kernel<Gf2p8_11d, CantorBasisLut11d>,
            "avx2_cantor",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(target_feature = "avx2")]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            Avx2Kernel<Gf2p8_11d, StandardBasisLut11d>,
            "avx2_standard",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(target_feature = "ssse3")]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            Ssse3Kernel<Gf2p8_11d, CantorBasisLut11d>,
            "ssse3_cantor",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(target_feature = "ssse3")]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            Ssse3Kernel<Gf2p8_11d, StandardBasisLut11d>,
            "ssse3_standard",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(target_feature = "sse2")]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            Sse2Kernel<Gf2p8_11d, CantorBasisLut11d>,
            "sse2_cantor",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(target_feature = "sse2")]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            Sse2Kernel<Gf2p8_11d, StandardBasisLut11d>,
            "sse2_standard",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(neon)]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            NeonKernel<Gf2p8_11d, CantorBasisLut11d>,
            "neon_cantor",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        #[cfg(neon)]
        bench_params!(
            group,
            shard_len,
            &mut rng,
            NeonKernel<Gf2p8_11d, StandardBasisLut11d>,
            "neon_standard",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        bench_params!(
            group,
            shard_len,
            &mut rng,
            LutKernel<Gf2p8_11d, CantorBasisLut11d>,
            "lut_cantor",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );

        bench_params!(
            group,
            shard_len,
            &mut rng,
            LutKernel<Gf2p8_11d, StandardBasisLut11d>,
            "lut_standard",
            ParityFirst,
            [
                (2, 1),
                (4, 1),
                (4, 2),
                (8, 2),
                (8, 4),
                (16, 4),
                (16, 8),
                (32, 8),
                (32, 16),
                (64, 16),
                (64, 32),
                (128, 32),
                (128, 64),
                (256, 64),
                (256, 128),
            ]
        );
    }
    group.finish();
}

criterion_group!(benches, bench_recover_erasures_sharded);
criterion_main!(benches);
