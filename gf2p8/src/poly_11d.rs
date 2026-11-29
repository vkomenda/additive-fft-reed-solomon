pub use crate::field::{Gf2p8, SubspaceBasis};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Gf2p8_11d(pub u8);

impl Gf2p8_11d {
    /// Views bytes as field elements.
    pub fn slice_from_bytes(bytes: &[u8]) -> &[Self] {
        // SAFETY: Gf2p8_11d is a transparent u8, so the slices have the same layout and
        // length, and every u8 is a valid element.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
    }

    /// Views field elements as bytes.
    pub fn slice_as_bytes(elems: &[Self]) -> &[u8] {
        // SAFETY: Gf2p8_11d is a transparent u8, so the slices have the same layout and
        // length, and every u8 is a valid element.
        unsafe { std::slice::from_raw_parts(elems.as_ptr().cast(), elems.len()) }
    }
}

impl From<u8> for Gf2p8_11d {
    fn from(a: u8) -> Self {
        Self(a)
    }
}

impl From<Gf2p8_11d> for u8 {
    fn from(a: Gf2p8_11d) -> u8 {
        a.0
    }
}

impl Gf2p8 for Gf2p8_11d {
    const POLY: u16 = 0x11d;
    const PRIM_ELEM: Self = Self(2);
}

#[derive(Copy, Clone)]
pub struct CantorBasis11d(pub [Gf2p8_11d; 8]);

impl FromIterator<Gf2p8_11d> for CantorBasis11d {
    fn from_iter<I: IntoIterator<Item = Gf2p8_11d>>(iter: I) -> Self {
        let mut arr = [0u8.into(); 8];
        for (slot, item) in arr.iter_mut().zip(iter) {
            *slot = item;
        }
        Self(arr)
    }
}

impl IntoIterator for CantorBasis11d {
    type Item = Gf2p8_11d;
    type IntoIter = std::array::IntoIter<Gf2p8_11d, 8>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl SubspaceBasis<Gf2p8_11d> for CantorBasis11d {
    fn new() -> Self {
        let mut basis = Vec::new();

        // Start with v0 = 1
        let mut current = Gf2p8_11d::one();
        basis.push(current);

        // Try to extend the chain using v_i^2 + v_i = v_{i-1}
        while let Some(next) = current.solve_quadratic() {
            // We have two solutions: 'next' and 'next + 1'.
            // We must pick the one with Trace 0 to ensure the next level exists.
            if !next.trace() {
                current = next;
            } else {
                current = next.add(Gf2p8_11d::one());
            }
            basis.push(current);

            // Stop if we hit 8 elements (full field) or can't solve anymore
            if basis.len() == 8 {
                break;
            }
        }
        basis.into_iter().collect()
    }
}

impl AsRef<[Gf2p8_11d]> for CantorBasis11d {
    fn as_ref(&self) -> &[Gf2p8_11d] {
        self.0.as_ref()
    }
}

#[derive(Copy, Clone)]
pub struct StandardBasis11d(pub [Gf2p8_11d; 8]);

impl FromIterator<Gf2p8_11d> for StandardBasis11d {
    fn from_iter<I: IntoIterator<Item = Gf2p8_11d>>(iter: I) -> Self {
        let mut arr = [0u8.into(); 8];
        for (slot, item) in arr.iter_mut().zip(iter) {
            *slot = item;
        }
        Self(arr)
    }
}

impl IntoIterator for StandardBasis11d {
    type Item = Gf2p8_11d;
    type IntoIter = std::array::IntoIter<Gf2p8_11d, 8>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl SubspaceBasis<Gf2p8_11d> for StandardBasis11d {
    fn new() -> Self {
        (0..8).map(|j| Gf2p8_11d::from(1u8 << j)).collect()
    }
}

impl AsRef<[Gf2p8_11d]> for StandardBasis11d {
    fn as_ref(&self) -> &[Gf2p8_11d] {
        self.0.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_of_1() {
        assert!(!Gf2p8_11d::from(1).trace());
    }

    #[test]
    fn add_once() {
        let a = Gf2p8_11d::from(0x57);
        let b = Gf2p8_11d::from(0x83);
        assert_eq!(u8::from(a.add(b)), 0x57 ^ 0x83);
        assert_eq!(u8::from(a.add(a)), 0);
    }

    #[test]
    fn basic_mul() {
        let a = Gf2p8_11d::from(0x57);
        assert_eq!(u8::from(a.mul(0.into())), 0);
        assert_eq!(u8::from(a.mul(1.into())), 0x57);
    }

    #[test]
    fn wrap_mul() {
        let two = Gf2p8_11d::from(2);
        let high_bit = Gf2p8_11d::from(0x80);
        assert_eq!(u8::from(two.mul(high_bit)), 0x1d);
    }

    #[test]
    fn mul_inv() {
        for i in 1..=255 {
            let a = Gf2p8_11d::from(i);
            let mut inv = Gf2p8_11d::from(0);
            for j in 1..=255 {
                if u8::from(a.mul(j.into())) == 1 {
                    inv = j.into();
                    break;
                }
            }
            assert_ne!(u8::from(inv), 0, "Inverse not found for {}", i);
        }
    }

    #[test]
    fn test_cantor_basis_properties() {
        let basis = CantorBasis11d::new();

        assert_eq!(basis.0.len(), 8);

        // Check the Chain Property: v_i^2 + v_i = v_{i-1}
        for i in 1..basis.0.len() {
            let v_curr = basis.0[i];
            let v_prev = basis.0[i - 1];

            // v^2 + v
            let lhs = v_curr.mul(v_curr).add(v_curr);
            assert_eq!(lhs, v_prev, "Chain property failed at index {}", i);
        }

        // Check trace conditions
        // For the sequence to be extendable, Tr(v_i) must be 0 for i < 7.
        for i in 0..7 {
            assert!(
                !basis.0[i].trace(),
                "Trace of v_{} must be 0 to allow extension",
                i
            );
        }

        assert!(
            is_linearly_independent(&basis),
            "Basis elements are not linearly independent"
        );
    }

    /// Helper to check linear independence over GF(2) using Gaussian elimination
    fn is_linearly_independent(basis: &CantorBasis11d) -> bool {
        let mut matrix = basis.0.to_vec();
        let mut rank = 0;

        for bit in (0..8).rev() {
            // Find a row with a 1 at the current bit position
            let mut pivot = None;
            for i in rank..matrix.len() {
                if (u8::from(matrix[i]) >> bit) & 1 != 0 {
                    pivot = Some(i);
                    break;
                }
            }

            if let Some(p) = pivot {
                matrix.swap(rank, p);
                for i in 0..matrix.len() {
                    if i != rank && (u8::from(matrix[i]) >> bit) & 1 != 0 {
                        matrix[i] = matrix[i].add(matrix[rank]);
                    }
                }
                rank += 1;
            }
        }
        rank == basis.0.len()
    }

    #[test]
    fn basis_subspace_points() {
        let basis = CantorBasis11d::new();
        let elements: Vec<Gf2p8_11d> = basis.into_iter().collect();

        assert!((0..8).all(|i| basis.get_subspace_point(2u8.pow(i)) == elements[i as usize]));
    }

    #[test]
    fn span_eq_span_by_gray_code() {
        let basis = CantorBasis11d::new();
        for i in 0..9 {
            let s1 = basis.span(i);
            let s2 = basis.span_by_gray_code(i);
            assert_eq!(s1, s2, "spans of dimension {i} differ");
        }
    }

    #[test]
    fn all_subspace_poly_luts() {
        let basis = CantorBasis11d::new();
        let incremental_luts: Vec<_> = (0..9).map(|k| basis.gen_subspace_poly_lut(k)).collect();
        let all_luts = basis.gen_all_subspace_poly_luts();
        for (k, &lut) in all_luts.iter().enumerate() {
            assert_eq!(lut, incremental_luts[k]);
        }
    }

    #[test]
    fn subspace_poly_luts_match_over_subspace_chain() {
        let basis = CantorBasis11d::new();
        let all_luts = basis.gen_all_subspace_poly_luts();
        let subspace_chain = basis.chain_of_subspaces();
        for (lut, ss) in all_luts.iter().zip(subspace_chain.iter()) {
            for (x, &p) in lut.iter().enumerate() {
                let gf_x: Gf2p8_11d = (x as u8).into();
                let mut prod: Gf2p8_11d = 1u8.into();
                for &a in ss {
                    prod = prod.mul(gf_x.add(a));
                }
                assert_eq!(p, prod);
            }
        }
    }

    #[test]
    fn subspace_poly_deriv_luts() {
        let basis = CantorBasis11d::new();
        assert!(
            basis
                .gen_subspace_poly_deriv_lut()
                .iter()
                .all(|d| *d == Gf2p8_11d::one())
        );
    }

    #[test]
    fn norm_subspace_poly_deriv_luts() {
        let basis = CantorBasis11d::new();
        let (exp_table, log_table) = Gf2p8_11d::exp_log_tables();
        let inv_table = Gf2p8_11d::inv_table(&exp_table, &log_table);
        assert!(
            basis
                .gen_norm_subspace_poly_deriv_lut(&inv_table)
                .iter()
                .all(|d| *d == Gf2p8_11d::one())
        );
    }

    #[test]
    fn norm_subspace_poly_deriv_luts_standard() {
        let basis = StandardBasis11d::new();
        let (exp_table, log_table) = Gf2p8_11d::exp_log_tables();
        let inv_table = Gf2p8_11d::inv_table(&exp_table, &log_table);
        assert!(
            basis
                .gen_norm_subspace_poly_deriv_lut(&inv_table)
                .iter()
                .enumerate()
                .all(|(i, d)| if i == 0 {
                    *d == Gf2p8_11d::one()
                } else {
                    *d != Gf2p8_11d::one()
                })
        );
    }
}
