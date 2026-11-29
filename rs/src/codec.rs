use additive_fft_reed_solomon_gf2p8::{FIELD_SIZE, field::Z255};

use crate::{
    gf2p8lut::{Gf2p8Lut, SubspaceBasisLut},
    kernel::Kernel,
    poly_arith::{
        PolyMutSliceArith, PolySliceArith, SubspaceBasisPolyArith, SubspaceBasisPolySliceArith,
        poly,
    },
};
use std::marker::PhantomData;
use std::mem;

/// Placement of the message and parity blocks among the N evaluation points.
pub trait ShardLayout {
    /// Point index where message chunk `c` begins.
    fn message_offset(c: usize, t: usize) -> usize;
    /// Point index where the parity block begins, for k = N - T message shards.
    fn parity_offset(k: usize) -> usize;
}

/// Parity at points 0..T.
pub struct ParityFirst;
impl ShardLayout for ParityFirst {
    fn message_offset(c: usize, t: usize) -> usize {
        (c + 1) * t
    }
    fn parity_offset(_: usize) -> usize {
        0
    }
}

/// Message at points 0..k.
pub struct ParityLast;
impl ShardLayout for ParityLast {
    fn message_offset(c: usize, t: usize) -> usize {
        c * t
    }
    fn parity_offset(k: usize) -> usize {
        k
    }
}

#[derive(Copy, Clone, Default)]
pub struct Codec<G, B, K, L, const N: usize, const T: usize> {
    basis: B,
    _phant: PhantomData<(G, K, L)>,
}

impl<G, B, K, L, const N: usize, const T: usize> Codec<G, B, K, L, N, T>
where
    G: Gf2p8Lut,
    B: SubspaceBasisLut<G> + Default,
    K: Kernel<G, B>,
    L: ShardLayout,
{
    /// Shard buffer byte alignment multiple to maximize SIMD performance. Every buffer must start
    /// at an address which is a multiple of this constant. The length of every shard in the buffer
    /// must be a multiple of this constant. Unaligned buffers will work but may be noticeably
    /// slower.
    pub const ALIGN: usize = K::ALIGN;

    pub fn new() -> Self {
        Self {
            basis: B::default(),
            _phant: PhantomData,
        }
    }

    pub(crate) fn solve_key_equation_eea(&self, syndrome: &[G; N]) -> Option<([G; N], [G; N])> {
        let mut st = [G::zero(); N];
        st[T] = G::one();
        let (qt, rt) = self.basis.poly_div_lnh(&st, syndrome)?;
        let (u1, v1, _z1) = self.eea(syndrome, &rt);
        let lambda = poly::add(&u1, &self.basis.poly_mul_lnh(&v1, &qt));
        Some((v1, lambda))
    }

    /// Extended Euclidean Algorithm.
    pub(crate) fn eea(
        &self,
        a: &[G], // syndrome
        b: &[G], // remainder r_t(x) from the initial division
    ) -> ([G; N], [G; N], [G; N]) {
        let target_deg = T / 2; // Stop when deg(z) < T/2

        let mut z0 = [G::zero(); N];
        z0.copy_from_slice(a);
        let mut z1 = [G::zero(); N];
        z1.copy_from_slice(b);

        let mut u0 = [G::zero(); N];
        u0[0] = G::one();
        let mut u1 = [G::zero(); N];

        let mut v0 = [G::zero(); N];
        let mut v1 = [G::zero(); N];
        v1[0] = G::one();

        while z1.degree().is_some_and(|d| d >= target_deg) {
            let (q, remainder) = self
                .basis
                .poly_div_lnh(&z0, &z1)
                .expect("z1 is non-zero thanks to while condition");

            // Update r: r = r0 - q * r1
            z0 = z1;
            z1 = remainder;

            // Update u: u = u0 - q * u1
            let q_u1 = self.basis.poly_mul_lnh(&q, &u1);
            let next_u = poly::add(&u0, &q_u1);
            u0 = u1;
            u1 = next_u;

            // Update v: v = v0 - q * v1
            let q_v1 = self.basis.poly_mul_lnh(&q, &v1);
            let next_v = poly::add(&v0, &q_v1);
            v0 = v1;
            v1 = next_v;
        }

        // LNH page 9:
        // u1 = u auxiliary, v1 = v auxiliary, z1 = z error evaluator
        (u1, v1, z1)
    }

    /// Step-8 decomposition: given p and the current HGCD level g, return
    /// $(p_ll, p_m)$ such that $p = p_ll + s_{g-2}(x) · p_m$, where
    /// $$
    ///   p_ll = p[0 .. 2^{g-2})
    ///   p_m  = p_lh + (s_{g-2} + s_{g-2}(v_{g-2})) · p_h
    /// $$
    /// with $p_lh = p[2^{g-2} .. 2^{g-1})$ and $p_h = p[2^{g-1} .. 2^{g-1}+2^{g-2})$.
    ///
    /// Derivation: $s_{g-2}^2 = s_{g-1} + c·s_{g-2}$  (Cantor basis recursion),
    /// so $s_{g-2}·p_m$ expands back to $s_{g-2}·p_lh + s_{g-1}·p_h$, recovering p.
    pub(crate) fn poly_hgcd_middle(&self, p: &[G; N], g: u8) -> ([G; N], [G; N]) {
        debug_assert!(g >= 2);
        let q = 1usize << (g - 2); // 2^{g-2}
        let h = 1usize << (g - 1); // 2^{g-1}
        let c = B::eval_subspace_poly_lut(g - 2, B::get_subspace_point_lut(1u8 << (g - 2)));

        let mut p_ll = [G::zero(); N];
        let mut p_m = [G::zero(); N];
        p_ll[..q].copy_from_slice(&p[..q]);

        for i in 0..q {
            // Lower block of p_m: derived from p[q..h] and p[h..h+q]
            p_m[i] = p[i + q].add(c.mul_lut(p[i + h]));
            p_m[i + q] = p[i + h];
            // Upper block of p_m: derived from p[h+q..h+2q] and p[2h..2h+q]
            // (these indices are 0 for deg(p) < 2^g but non-zero when deg(p) = 2^{g-1}..2^g-1)
            p_m[i + h] = p[i + h + q].add(c.mul_lut(p[i + 2 * h]));
            p_m[i + h + q] = p[i + 2 * h];
        }

        (p_ll, p_m)
    }

    /// Half-GCD algorithm (Algorithm 5, LNH).
    ///
    /// Preconditions: $deg(b) \le deg(a),  2^{g-1} \le deg(a) < 2^g$.
    ///
    /// Returns (z0, z1, M) where M = [m00, m01, m10, m11] (row-major) satisfies
    /// - $[z_0, z_1]^T = M · [a, b]^T$,
    /// - $deg(z_0) \ge 2^{g-1}, deg(z_1) < 2^{g-1}$.
    pub(crate) fn hgcd(&self, a: &[G; N], b: &[G; N], g: u8) -> ([G; N], [G; N], [[G; N]; 4]) {
        let zero = [G::zero(); N];
        let one = {
            let mut p = zero;
            p[0] = G::one();
            p
        };
        let half = 1 << (g - 1);

        // Base case (Algorithm 5 lines 1-2)
        // deg(b) < 2^{g-1}: Z = [a, b], M = I.
        if b.degree().is_none_or(|d| d < half) {
            return (*a, *b, [one, zero, zero, one]);
        }

        // Step 3: split at 2^{g-1}, recurse on high halves
        let (a_l, a_h) = poly::split_at(a, g - 1);
        let (b_l, b_h) = poly::split_at(b, g - 1);
        let (z_h0, z_h1, m_h) = self.hgcd(&a_h, &b_h, g - 1);

        // Step 4: z_M = Z_H · s_{g-1} + M_H · [a_L, b_L]^T
        // Equivalently M_H · (s_{g-1}·[a_H,b_H] + [a_L,b_L]) = M_H · [a, b].
        let (mv0, mv1) = self.basis.mat_vec_lnh(&m_h, &a_l, &b_l);
        let z_m0 = poly::add(&poly::shift_up(&z_h0, g - 1), &mv0);
        let z_m1 = poly::add(&poly::shift_up(&z_h1, g - 1), &mv1);

        // Step 5: early return if deg(z_M1) < 2^{g-1} (lines 5-6)
        if z_m1.degree().is_none_or(|d| d < half) {
            return (z_m0, z_m1, m_h);
        }

        // Step 7: divide z_M0 by z_M1
        let (q_m, r_m) = self
            .basis
            .poly_div_lnh(&z_m0, &z_m1)
            .expect("z_m1 non-zero: guaranteed by the HGCD degree invariant");

        // Step 8: decompose z_M1 and r_M into LL and M parts
        let (z_m1_ll, z_m1_m) = self.poly_hgcd_middle(&z_m1, g);
        let (r_m_ll, r_m_m) = self.poly_hgcd_middle(&r_m, g);

        // Step 9: second recursive call
        let (y_m0, y_m1, m_m) = self.hgcd(&z_m1_m, &r_m_m, g - 1);

        // Step 10
        let swap = [zero, one, one, q_m];
        let m_r = self
            .basis
            .mat_mul_lnh(&m_m, &self.basis.mat_mul_lnh(&swap, &m_h));

        // Y_M · s_{g-2}: y_m1 is safe to shift (degree < 2^{g-2}, bit g-2 always 0),
        // but y_m0 can have coefficients at index 2^{g-2} (bit g-2 set), so it
        // requires a proper polynomial multiplication rather than a plain index shift.
        let sg_minus_2 = {
            let mut p = [G::zero(); N];
            p[1 << (g - 2)] = G::one(); // s_{g-2} = X_{2^{g-2}} in basis X
            p
        };
        let (mv0, mv1) = self.basis.mat_vec_lnh(&m_m, &z_m1_ll, &r_m_ll);
        let z_r0 = poly::add(&self.basis.poly_mul_lnh(&y_m0, &sg_minus_2), &mv0);
        let z_r1 = poly::add(&poly::shift_up(&y_m1, g - 2), &mv1); // y_m1 safe

        (z_r0, z_r1, m_r)
    }

    /// This is functionally equivalent to `solve_key_equation_eea` when `B::UNIT_CARRY`. Used in
    /// the LNH paper.
    pub(crate) fn solve_key_equation_hgcd(
        &self,
        syndrome: &[G; N],
        t_log: u8,
    ) -> Option<([G; N], [G; N])> {
        let mut st = [G::zero(); N];
        st[T] = G::one();

        // s_t = q_t · s + r_t
        let (q_t, r_t) = self.basis.poly_div_lnh(&st, syndrome)?;

        // HGCD(s, r_t, t_log) => M = [m00,m01,m10,m11] with
        //   z1 = m10·s + m11·r_t
        //      = m11·s_t + (m10 + m11·q_t)·s     [since r_t = s_t − q_t·s]
        // so the error locator is λ = m10 + m11·q_t  (eq. 79, GF(2): - is +)
        // and the error evaluator is v1 = m11
        let (_z0, _z1, m) = self.hgcd(syndrome, &r_t, t_log);

        let u1 = m[2]; // m10
        let v1 = m[3]; // m11
        let lambda = poly::add(&u1, &self.basis.poly_mul_lnh(&v1, &q_t));

        Some((v1, lambda))
    }

    pub fn encode_systematic_scalar(&self, message: &[G], parity: &mut [G]) {
        let t_log = T.trailing_zeros() as u8;
        let k_msg = N - T;

        debug_assert_eq!(message.len(), k_msg);
        debug_assert_eq!(parity.len(), T);
        debug_assert!(k_msg >= T);

        let mut workspace = [G::zero(); T];

        // Compute parity image (v0') using LNH Eq 68
        // The first message chunk accumulates in parity.
        parity.copy_from_slice(&message[..T]);
        self.basis
            .ifft_scalar(parity, t_log, B::get_subspace_point_lut(T as u8));

        for i in 1..k_msg / T {
            workspace[..T].copy_from_slice(&message[i * T..(i + 1) * T]);
            let omega = B::get_subspace_point_lut(((i + 1) * T) as u8);
            self.basis.ifft_scalar(&mut workspace[..T], t_log, omega);
            parity.poly_add_in_place(&workspace[..T]);
        }

        // Compute parity (v0)
        self.basis.fft_scalar(parity, t_log, G::zero());
    }

    /// Computes the `parity` shards from `message` shards. The initial contents of neither `parity`
    /// nor `workspace` matter. The scratch buffer `workspace` is used to eliminate unnecessary
    /// memory allocations. The caller must maintain this buffer and must reuse it in order to take
    /// advantage of the savings in the memory allocator.
    ///
    /// # Preconditions
    /// - `(N - T) / T >= 1`
    /// - `message` is of length `(N - T) * shard_len`.
    /// - `parity` and `workspace` are both of length `T * shard_len`.
    pub fn encode_systematic_sharded(
        &self,
        message: &[G],
        parity: &mut [G],
        workspace: &mut [G],
        shard_len: usize,
    ) {
        debug_assert_eq!(message.len(), (N - T) * shard_len);

        let parity_len = T * shard_len;

        debug_assert_eq!(parity.len(), parity_len);
        debug_assert_eq!(workspace.len(), parity_len);

        let t_log = T.trailing_zeros() as u8;
        let k = N - T;

        debug_assert!(k / T >= 1);

        let chunk_shift = |c: usize| L::message_offset(c, T);

        // The first chunk seeds the accumulator, so parity needs no zeroing.
        parity.copy_from_slice(&message[..parity_len]);
        K::ifft_sharded(parity, shard_len, t_log, chunk_shift(0));

        for c in 1..k / T {
            workspace.copy_from_slice(&message[c * parity_len..(c + 1) * parity_len]);
            K::ifft_sharded(workspace, shard_len, t_log, chunk_shift(c));
            parity.poly_add_in_place(workspace);
        }

        let parity_offset = L::parity_offset(k);
        K::fft_sharded(parity, shard_len, t_log, parity_offset);
    }

    /// Syndrome calculation (scalar).
    /// Computes s = sum_{i=0}^{n/T-1} IFFT(r_i, t, omega_{i*T})
    ///
    /// Precondition: `received.len() == N`.
    fn compute_syndrome_scalar(
        &self,
        received: &[G], // Size n (e.g., 256)
    ) -> [G; N] {
        debug_assert_eq!(received.len(), N);

        // Reserve the extra bit for the key equation solver (EEA requirement).
        let mut syndrome = [G::zero(); N];
        let mut workspace = [G::zero(); T];

        for (i, chunk) in received.chunks(T).enumerate() {
            workspace.copy_from_slice(chunk);

            // beta corresponds to the starting point of the i-th chunk: omega_{i*T}
            let omega_idx = (i * T) as u8;
            let beta = B::get_subspace_point_lut(omega_idx);
            let t_log = T.trailing_zeros() as u8;
            // Perform the partial IFFT (Algorithm 2)
            // This moves the chunk from evaluation space to basis X coefficients
            self.basis.ifft_scalar(&mut workspace[..T], t_log, beta);

            // Accumulate into the syndrome buffer
            for (s, &w) in syndrome.iter_mut().take(T).zip(workspace[..T].iter()) {
                *s = s.add(w);
            }
        }

        syndrome
    }

    /// Recomputes data from parity when $n = 2T$.
    pub fn recompute_data_from_parity(&self, received: &mut [G]) {
        let t_log = T.trailing_zeros() as u8;

        let mut workspace = [G::zero(); T];

        workspace[..T].copy_from_slice(&received[..T]);
        self.basis.ifft_scalar(&mut workspace, t_log, G::zero());
        self.basis
            .fft_scalar(&mut workspace, t_log, B::get_subspace_point_lut(T as u8));

        received[T..].copy_from_slice(&workspace[..T]);
    }

    /// Recomputes data shards from parity shards when $n = 2T$.
    pub fn recompute_data_from_parity_sharded(
        &self,
        received: &mut [G],
        workspace: &mut [G],
        shard_len: usize,
    ) {
        debug_assert_eq!(N, 2 * T);
        debug_assert_eq!(received.len(), N * shard_len);
        debug_assert_eq!(workspace.len(), T * shard_len);

        let t_log = T.trailing_zeros() as u8;

        // Copy parity shards into workspace, then recover polynomial coefficients
        workspace[0..T * shard_len].copy_from_slice(&received[0..T * shard_len]);
        K::ifft_sharded(workspace, shard_len, t_log, 0);
        K::fft_sharded(workspace, shard_len, t_log, T);

        received[T * shard_len..].copy_from_slice(&workspace[..T * shard_len]);
    }

    /// Systematic scalar RS decoder.
    ///
    /// # Arguments
    /// * `received` - Received bytes, including both parity and message. Contains the decoding upon return.
    /// * `k_msg`    - Message length such that $T = 256 - k$ is the number of parity shards, $T$ is a power of 2.
    ///
    /// # Returns
    /// * `true`     - if decoding succeeded
    /// * `false`    - if decoding failed
    pub fn decode_systematic_scalar(&self, received: &mut [G]) -> bool {
        if T == 0 {
            return true;
        }
        let t_log = T.trailing_zeros() as u8;

        let syndrome = self.compute_syndrome_scalar(received);
        if syndrome.iter().take(T).all(|&c| c == G::zero()) {
            return true;
        }

        let solution = if B::UNIT_CARRY {
            self.solve_key_equation_hgcd(&syndrome, t_log)
        } else {
            self.solve_key_equation_eea(&syndrome)
        };

        let (v1, mut lambda) = match solution {
            Some(pair) => pair,
            None => {
                // TODO: error type enum
                return false;
            }
        };

        let deg_lambda = match lambda.degree() {
            Some(d) => d,
            None => {
                // Zero locator - no errors.
                return true;
            }
        };

        let mut error_indices: Vec<usize> = Vec::with_capacity(deg_lambda);

        'root: for chunk in 0..(N / T) {
            let beta = B::get_subspace_point_lut((chunk * T) as u8);
            let mut evals = lambda;
            self.basis.fft_scalar(&mut evals[..T], t_log, beta);

            for offset in 0..T {
                if evals[offset] == G::zero() {
                    error_indices.push(chunk * T + offset);
                    if error_indices.len() == deg_lambda {
                        break 'root; // found all roots, stop scanning
                    }
                }
            }
        }

        if error_indices.len() < deg_lambda {
            return false; // too few roots, uncorrectable
        }

        K::formal_derivative(&mut lambda, 1, N.trailing_zeros() as u8);
        let c_t = if !B::UNIT_DERIVS {
            B::subspace_poly_deriv_lut()[t_log as usize]
        } else {
            G::one()
        };

        for chunk in 0..(N / T) {
            let chunk_errors: Vec<(usize, usize)> = error_indices
                .iter()
                .filter(|&&g| g / T == chunk)
                .map(|&g| (g, g % T))
                .collect();

            if chunk_errors.is_empty() {
                continue;
            }

            let beta = B::get_subspace_point_lut((chunk * T) as u8);

            let mut q_evals = v1;
            let mut lp_evals = lambda;
            self.basis.fft_scalar(&mut q_evals[..T], t_log, beta);
            self.basis.fft_scalar(&mut lp_evals[..T], t_log, beta);

            for (global, offset) in chunk_errors {
                let lp = lp_evals[offset];
                if lp == G::zero() {
                    continue;
                }
                let error_val1 = q_evals[offset].mul_lut(lp.inv_lut());
                let error_val = if !B::UNIT_DERIVS {
                    c_t.mul_lut(error_val1)
                } else {
                    error_val1
                };
                received[global] = received[global].add(error_val);
            }
        }

        true
    }

    pub(crate) fn erasure_locator_and_denominators(
        &self,
        erasure_positions: &[u8],
    ) -> ([G; N], [G; N]) {
        let erasure_count = erasure_positions.len();

        let mut pts = [G::zero(); N];
        for (k, &pos) in erasure_positions.iter().enumerate() {
            pts[k] = B::get_subspace_point_lut(pos);
        }

        let mut ping = [G::zero(); N];
        let mut pong = [G::zero(); N];
        ping[0] = G::one();
        let (mut src, mut dst) = (&mut ping, &mut pong);

        for k in 0..erasure_count {
            // Round up the scale payload size to fit the kernel vector width to stay away from the
            // scalar tail path.
            let lim = (k + 2).next_multiple_of(K::ALIGN).min(N);
            // After k iterations lambda has degree k, so multiplication only touches indices
            // 0..=k+1; the rest of the array is still zero.
            K::scale(&src[..lim], &mut dst[..lim], pts[k]);
            dst[1..=k + 1].poly_add_in_place(&src[..=k]);
            mem::swap(&mut src, &mut dst);
        }
        let lambda = *src;

        let mut denoms = [G::zero(); N];
        for j in 0..erasure_count {
            denoms[j] = (0..erasure_count)
                .filter(|&i| i != j)
                .fold(G::one(), |acc, i| acc.mul_lut(pts[j].add(pts[i])));
        }

        (lambda, denoms)
    }

    /// Recovers the shards in `received` with indices in `erasure_positions` using all the other
    /// `received` shards as support. The initial contents of the shards at `erasure_positions` do
    /// not matter. Neither do the initial contents of `workspace`.
    ///
    /// # Preconditions
    /// - All `erasure_positions` are unique and ordered in ascending order.
    /// - `received` and `workspace` are both of length `N * shard_len`.
    ///
    /// # Returns
    /// * `true`     - if recovery succeeded
    /// * `false`    - if recovery failed
    pub fn recover_erasures_sharded(
        &self,
        received: &mut [G],
        workspace: &mut [G],
        shard_len: usize,
        erasure_positions: &[u8],
    ) -> bool {
        debug_assert_eq!(received.len(), N * shard_len);
        debug_assert_eq!(workspace.len(), N * shard_len);

        let e = erasure_positions.len();

        if e > T {
            return false;
        }
        if e == 0 || T == 0 {
            return true;
        }

        let t_log = T.trailing_zeros() as u8;
        let n_log = N.trailing_zeros() as u8;

        let (lambda, denoms) = self.erasure_locator_and_denominators(erasure_positions);

        // Chunk 0: parity block at ω_0
        workspace[..T * shard_len].copy_from_slice(&received[..T * shard_len]);
        K::ifft_sharded(&mut workspace[..T * shard_len], shard_len, t_log, 0);

        // Message chunks/shards, each shifted by one more ωT
        for chunk in 1..(N / T) {
            let (acc, rest) = workspace.split_at_mut(T * shard_len);
            let tmp = &mut rest[..T * shard_len];
            tmp.copy_from_slice(&received[chunk * T * shard_len..(chunk + 1) * T * shard_len]);
            K::ifft_sharded(tmp, shard_len, t_log, chunk * T);
            for (w, t) in acc.iter_mut().zip(tmp.iter()) {
                *w = w.add(*t);
            }
        }

        // Horner evaluation of λ in the monomial basis at all N Cantor subspace points
        let mut lambda_evals = [G::zero(); N];
        for (i, u) in lambda_evals.iter_mut().enumerate() {
            let p = B::get_subspace_point_lut(i as u8);
            let mut v = lambda[e]; // monic coefficient = G::one()
            for j in (0..e).rev() {
                v = v.mul_lut(p).add(lambda[j]);
            }
            *u = v;
        }

        // Evaluate s at all n points treating shards work[T..] as zeros.
        K::fft_sharded_zero_padded(workspace, shard_len, n_log, t_log);

        // Pointwise multiply: work[i] := work[i] · λ(ω_i)
        for i in 0..N {
            K::scale_in_place(
                &mut workspace[i * shard_len..(i + 1) * shard_len],
                lambda_evals[i],
            );
        }

        // X-basis coefficients of (s·λ); q is in work[T .. T+e]
        K::ifft_sharded(workspace, shard_len, n_log, 0);

        // Shift q from work[T..T+e] down to work[0..e], zero work shards from e to next pow2
        workspace.copy_within(T * shard_len..(T + e) * shard_len, 0);
        let support = e.next_power_of_two();
        workspace[e * shard_len..support * shard_len].fill(G::zero());
        let log_support = support.trailing_zeros() as u8;

        // Evaluate q at all n points while treating work[1 << log_support..] as zeros
        K::fft_sharded_zero_padded(workspace, shard_len, n_log, log_support);

        // (Forney) Eq 78: u(ω_i) = q(ω_i) / λ'(ω_i)
        let c_t = if !B::UNIT_DERIVS {
            B::subspace_poly_deriv_lut()[t_log as usize]
        } else {
            G::one()
        };
        for (&pos, d) in erasure_positions.iter().zip(denoms) {
            let d_inv = d.inv_lut();
            let factor = if !B::UNIT_DERIVS {
                c_t.mul_lut(d_inv)
            } else {
                d_inv
            };
            K::scale(
                &workspace[pos as usize * shard_len..(pos as usize + 1) * shard_len],
                &mut received[pos as usize * shard_len..(pos as usize + 1) * shard_len],
                factor,
            );
        }

        true
    }

    pub(crate) fn locator_log_evals(
        &self,
        erasure_positions: &[u8],
        n_log: u8,
    ) -> [Z255; FIELD_SIZE] {
        let n = 1usize << n_log;
        let mut ev = [Z255(0); FIELD_SIZE];
        for &pos in erasure_positions {
            ev[pos as usize] = Z255(1);
        }
        let ev_n = &mut ev[..n];

        Z255::fwht(ev_n);
        for (e, &w) in ev_n.iter_mut().zip(B::log_walsh_lut(n_log)) {
            *e = e.mul(w);
        }
        Z255::fwht(ev_n);

        ev
    }

    /// Recovers the shards in `received` with indices in `erasure_positions` using and clobbering
    /// all the other `received` shards.
    ///
    /// # Preconditions
    /// - Contents of `erasure_positions` are unique and ordered in ascending order.
    /// - `received` is of length `N * shard_len`.
    /// - Erased shards are zeroed in `received`.
    ///
    /// # Returns
    /// * `true`     - if recovery succeeded
    /// * `false`    - if recovery failed
    pub fn recover_erasures_sharded_clobber(
        &self,
        received: &mut [G],
        shard_len: usize,
        erasure_positions: &[u8],
    ) -> bool {
        debug_assert_eq!(received.len(), N * shard_len);
        debug_assert!(erasure_positions.iter().all(|&p| (p as usize) < N));

        let e = erasure_positions.len();

        if e > T {
            return false;
        }
        if e == 0 || T == 0 {
            return true;
        }

        let n_log = N.trailing_zeros() as u8;

        // Logarighms of evaluations of the locator polynomial.
        let ev = self.locator_log_evals(erasure_positions, n_log);
        let mut p = 0;
        for i in 0..N {
            if p < e && (erasure_positions[p] as usize) == i {
                p += 1;
                continue;
            }
            K::scale_in_place_by_log(&mut received[i * shard_len..(i + 1) * shard_len], ev[i]);
        }
        debug_assert_eq!(p, e);

        K::ifft_sharded(received, shard_len, n_log, 0);
        K::formal_derivative(&mut received[..], shard_len, n_log);
        K::fft_sharded(received, shard_len, n_log, 0);

        // Forney (similar to Eq 78): u(ω_j) = q(ω_j) / λ'(ω_j)
        // q(ω_j) = (λ·f)'(ω_j) = λ'(ω_j) · f(ω_j) + λ(ω_j) · f'(ω_j) = λ'(ω_j) · f(ω_j)
        // since λ(ω_j) = 0.
        // f is the codeword polynomial, f(ω_j) = c_j for j \in [0, N).
        // ev[j] holds log(λ'(ω_j)) at erasure positions. Inversion is negation of the log.
        for &p in erasure_positions {
            let p = p as usize;
            K::scale_in_place_by_log(
                &mut received[p * shard_len..(p + 1) * shard_len],
                ev[p].neg(),
            );
        }

        true
    }
}

/// Codec internals exposed for benchmarks. Not public API.
#[cfg(feature = "unstable-internals")]
pub trait LocatorLogEvals {
    fn locator_log_evals(&self, erasure_positions: &[u8], n_log: u8) -> [Z255; FIELD_SIZE];
}

#[cfg(feature = "unstable-internals")]
impl<G, B, K, L, const N: usize, const T: usize> LocatorLogEvals for Codec<G, B, K, L, N, T>
where
    G: Gf2p8Lut,
    B: SubspaceBasisLut<G> + Default,
    K: Kernel<G, B>,
    L: ShardLayout,
{
    fn locator_log_evals(&self, erasure_positions: &[u8], n_log: u8) -> [Z255; FIELD_SIZE] {
        Codec::locator_log_evals(self, erasure_positions, n_log)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{
        RsLutCantor,
        poly_11d_lut::{CantorBasisLut11d, generated::EXP_TABLE},
    };
    use additive_fft_reed_solomon_gf2p8::Gf2p8;

    #[test]
    fn single_erasure_log_eval() {
        let rs: RsLutCantor<256, 128> = Codec::new();
        let ssp = |k: u8| CantorBasisLut11d::get_subspace_point_lut(k);

        for p in 0..=255 {
            let ev = rs.locator_log_evals(&[p], 8);
            for j in 0..FIELD_SIZE {
                if j == usize::from(p) {
                    continue;
                }
                let w: u8 = ssp(j as u8).add(ssp(p)).into();
                assert_eq!(EXP_TABLE[ev[j].0 as usize], w);
            }
        }
    }
}

#[cfg(test)]
mod test_cantor_par_fst {
    use crate::{CantorBasisLut11d, Codec, LutKernel, ParityFirst};

    type B = CantorBasisLut11d;
    type Rs<const N: usize, const T: usize> =
        Codec<Gf2p8_11d, B, LutKernel<Gf2p8_11d, B>, ParityFirst, N, T>;

    include!("codec_tests.rs");
}

#[cfg(test)]
mod test_std_par_fst {
    use crate::{Codec, LutKernel, ParityFirst, StandardBasisLut11d};

    type B = StandardBasisLut11d;
    type Rs<const N: usize, const T: usize> =
        Codec<Gf2p8_11d, B, LutKernel<Gf2p8_11d, B>, ParityFirst, N, T>;

    include!("codec_tests.rs");
}

#[cfg(test)]
mod test_cantor_par_lst {
    use crate::{CantorBasisLut11d, Codec, LutKernel, ParityLast};

    type B = CantorBasisLut11d;
    type Rs<const N: usize, const T: usize> =
        Codec<Gf2p8_11d, B, LutKernel<Gf2p8_11d, B>, ParityLast, N, T>;

    include!("codec_tests.rs");
}

#[cfg(test)]
mod test_std_par_lst {
    use crate::{Codec, LutKernel, ParityLast, StandardBasisLut11d};

    type B = StandardBasisLut11d;
    type Rs<const N: usize, const T: usize> =
        Codec<Gf2p8_11d, B, LutKernel<Gf2p8_11d, B>, ParityLast, N, T>;

    include!("codec_tests.rs");
}
