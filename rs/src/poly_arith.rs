use crate::gf2p8lut::{Gf2p8Lut, SubspaceBasisLut};
use additive_fft_reed_solomon_gf2p8::Gf2p8;

/// Basis-independent arithmetic on slices as polynomials.
pub trait PolySliceArith<G: Gf2p8>: AsRef<[G]> {
    fn degree(&self) -> Option<usize> {
        self.as_ref()
            .iter()
            .enumerate()
            .rev()
            .find(|(_, c)| **c != G::zero())
            .map(|(i, _)| i)
    }
}

impl<G: Gf2p8Lut, T: AsRef<[G]>> PolySliceArith<G> for T {}

/// Basis-independent arithmetic on mutable slices as polynomials.
pub trait PolyMutSliceArith<G: Gf2p8>: AsMut<[G]> {
    #[inline]
    fn poly_add_in_place(&mut self, b: &[G]) {
        for (ai, bi) in self.as_mut().iter_mut().zip(b.iter()) {
            *ai = ai.add(*bi);
        }
    }
}

impl<G: Gf2p8Lut> PolyMutSliceArith<G> for [G] {}
impl<G: Gf2p8Lut, T: AsMut<[G]>> PolyMutSliceArith<G> for T {}

/// Basis-independent arithmetic on arrays as polynomials.
pub mod poly {
    use crate::gf2p8lut::Gf2p8Lut;
    use additive_fft_reed_solomon_gf2p8::Gf2p8;

    /// Addition of polynomials. Works the same for both the monomial and X bases.
    pub fn add<G: Gf2p8, const N: usize>(a: &[G; N], b: &[G; N]) -> [G; N] {
        let mut res = *a;

        for (ai, bi) in res.iter_mut().zip(b.iter()) {
            *ai = ai.add(*bi);
        }

        res
    }

    /// Split p at 2^k: lo = p[0..2^k), hi = p[2^k..) shifted down.
    pub fn split_at<G: Gf2p8Lut, const N: usize>(p: &[G; N], k: u8) -> ([G; N], [G; N]) {
        let pivot = 1usize << k;
        let mut lo = [G::zero(); N];
        let mut hi = [G::zero(); N];
        lo[..pivot].copy_from_slice(&p[..pivot]);
        hi[..N - pivot].copy_from_slice(&p[pivot..]);
        (lo, hi)
    }

    /// Multiply p by s_k = X_{2^k} by shifting coefficients up by 2^k.
    ///
    /// Valid only when every non-zero coefficient of p sits at an index
    /// where bit k is 0 — always satisfied by the HGCD invariants.
    pub fn shift_up<G: Gf2p8Lut, const N: usize>(p: &[G; N], k: u8) -> [G; N] {
        let shift = 1usize << k;
        let mut out = [G::zero(); N];
        out[shift..].copy_from_slice(&p[..N - shift]);
        out
    }
}

pub trait SubspaceBasisPolyArith<G: Gf2p8Lut, const N: usize>: SubspaceBasisLut<G> {
    /// Polynomial multiplication in the basis X.
    ///
    /// As defined in Appendix A of the LNH paper.
    fn poly_mul_lnh(a: &[G; N], b: &[G; N]) -> [G; N] {
        let deg_a = if let Some(deg) = a.degree() {
            deg
        } else {
            return [G::zero(); N];
        };

        let deg_b = if let Some(deg) = b.degree() {
            deg
        } else {
            return [G::zero(); N];
        };

        // Determine the smallest power-of-2 size n >= deg_a + deg_b + 1
        let n = (deg_a + deg_b + 1).next_power_of_two();
        debug_assert!(n <= N);
        let n_log = n.trailing_zeros() as u8;

        let mut va = *a;
        let mut vb = *b;

        // Transform to evaluation space
        Self::fft_sharded_recursive(&mut va[..n], 1, n_log, G::zero());
        Self::fft_sharded_recursive(&mut vb[..n], 1, n_log, G::zero());

        // Pointwise multiplication
        for i in 0..n {
            va[i] = va[i].mul(vb[i]);
        }

        // Transform back to coefficient space
        Self::ifft_sharded_recursive(&mut va[..n], 1, n_log, G::zero());

        va
    }

    fn poly_div_lnh(a: &[G; N], b: &[G; N]) -> Option<([G; N], [G; N])> {
        let b_deg = b.degree()?;

        let mut r = *a;
        let mut q = [G::zero(); N];

        // Standard synthetic division, but with basis-aware multiplication
        while let Some(r_deg) = r.degree() {
            if r_deg < b_deg {
                break;
            }
            let deg_diff = r_deg - b_deg;

            // norm(X)_{deg_diff} · b, with unit coefficient.
            let mut unit = [G::zero(); N];
            unit[deg_diff] = G::one();
            let product = Self::poly_mul_lnh(&unit, b);

            // The leading coefficient is b_lc only in the Cantor basis. In general, carries scale
            // it by p_{r_deg} / (p_{deg_diff} p_{b_deg}) where p_t is the normalisation constant
            // for the normalised basis polynomial norm(X)_t:
            // p_t = \prod_{i\in bits(t)} s_i(v_i).
            debug_assert_eq!(product.degree(), Some(r_deg));
            let factor = r[r_deg].mul_lut(product[r_deg].inv_lut());

            q[deg_diff] = q[deg_diff].add(factor);
            for (ri, &pi) in r.iter_mut().zip(product.iter()) {
                *ri = ri.add(factor.mul_lut(pi));
            }
            debug_assert!(
                r.degree().is_none_or(|d| d < r_deg),
                "remainder degree must drop"
            );
        }

        Some((q, r))
    }

    // 2×2 matrix helpers (row-major: [m00, m01, m10, m11])
    fn mat_vec_lnh(m: &[[G; N]; 4], v0: &[G; N], v1: &[G; N]) -> ([G; N], [G; N]) {
        (
            poly::add(
                &Self::poly_mul_lnh(&m[0], v0),
                &Self::poly_mul_lnh(&m[1], v1),
            ),
            poly::add(
                &Self::poly_mul_lnh(&m[2], v0),
                &Self::poly_mul_lnh(&m[3], v1),
            ),
        )
    }

    fn mat_mul_lnh(a: &[[G; N]; 4], b: &[[G; N]; 4]) -> [[G; N]; 4] {
        [
            poly::add(
                &Self::poly_mul_lnh(&a[0], &b[0]),
                &Self::poly_mul_lnh(&a[1], &b[2]),
            ),
            poly::add(
                &Self::poly_mul_lnh(&a[0], &b[1]),
                &Self::poly_mul_lnh(&a[1], &b[3]),
            ),
            poly::add(
                &Self::poly_mul_lnh(&a[2], &b[0]),
                &Self::poly_mul_lnh(&a[3], &b[2]),
            ),
            poly::add(
                &Self::poly_mul_lnh(&a[2], &b[1]),
                &Self::poly_mul_lnh(&a[3], &b[3]),
            ),
        ]
    }
}

impl<G: Gf2p8Lut, T: SubspaceBasisLut<G>, const N: usize> SubspaceBasisPolyArith<G, N> for T {}
