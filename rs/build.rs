use additive_fft_reed_solomon_gf2p8::{
    CantorBasis11d, EXP_TABLE_SIZE, FIELD_SIZE, Gf2p8, Gf2p8_11d, SubspaceBasis,
};
use additive_fft_reed_solomon_gf2p8::{NibbleMulTable, StandardBasis11d};
use std::env;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::marker::PhantomData;
use std::path::Path;

// Tables up to this size are written as readable hex literals; larger ones go to a binary file
// included with include_bytes!, keeping the generated source small enough for editors and
// rust-analyzer.
const INLINE_MAX: usize = 256;

// Emits `pub static {name}: {ty}` initialised from `bytes`.
//
// `ty` must have exactly `bytes.len()` bytes laid out bytewise: arrays of u8, or
// repr(C)/repr(transparent) types built from them. Multi-byte element types must be serialised in
// the target's byte order.
fn emit_table(
    f: &mut impl Write,
    out_dir: &Path,
    name: &str,
    ty: &str,
    bytes: &[u8],
) -> io::Result<()> {
    // `ty` must be a (nested) u8 array.
    assert!(
        ty.chars().all(|c| "[]; u8_0123456789".contains(c)),
        "{ty} is not a u8 array type"
    );
    let n = bytes.len();
    let safety = "// SAFETY: transmute requires equal sizes, checked at compile time, and the target \
                  is a nested u8 array: no padding, and every byte pattern is a valid value.";
    if n <= INLINE_MAX {
        writeln!(f, "{safety}")?;
        writeln!(f, "pub static {name}: {ty} = unsafe {{")?;
        writeln!(f, "    core::mem::transmute::<[u8; {n}], {ty}>([")?;
        for line in bytes.chunks(16) {
            let row: Vec<String> = line.iter().map(|b| format!("{b:#04x}")).collect();
            writeln!(f, "        {},", row.join(", "))?;
        }
        writeln!(f, "    ])")?;
        writeln!(f, "}};")?;
    } else {
        let file = format!("{}.bin", name.to_lowercase());
        std::fs::write(out_dir.join(&file), bytes)?;
        writeln!(f, "{safety}")?;
        writeln!(
            f,
            "pub static {name}: {ty} = unsafe {{ \
             core::mem::transmute::<[u8; {n}], {ty}>(\
             *include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{file}\"))) }};"
        )?;
    }
    writeln!(f)
}

fn shard_offset(n: usize) -> String {
    match n {
        0 => "0".to_string(),
        1 => "shard_len".to_string(),
        n => format!("{n} * shard_len"),
    }
}

fn write_copy_half(f: &mut impl Write, offset: usize, half: usize) -> io::Result<()> {
    let end = offset + half * 2;
    writeln!(
        f,
        "    let (lo, hi) = shards[{}..{}]
        .split_at_mut({});
    hi.copy_from_slice(lo);",
        shard_offset(offset),
        shard_offset(end),
        shard_offset(half),
    )
}

struct UnrollTarget<G> {
    cfg: &'static str,
    attr: &'static str,
    get_mul_table: fn(usize) -> String,
    mul_table_import: &'static str,
    g: &'static str,
    extra_imports: &'static str,
    _phant: PhantomData<G>,
}

impl<G: Gf2p8 + fmt::Debug> UnrollTarget<G> {
    fn write_butterfly_fwd(
        &self,
        f: &mut impl Write,
        twiddle: G,
        offset: usize,
        half: usize,
    ) -> io::Result<()> {
        let end = offset + half * 2;

        let fwd_op = if twiddle == G::zero() {
            "for (ai, bi) in a.iter().zip(b.iter_mut()) { *bi = bi.add(*ai); }"
        } else {
            "butterfly_fwd(a, b, shard_len, m);"
        };

        let fwd_op_half1 = if twiddle == G::zero() {
            "for (ai, bi) in lo.iter().zip(hi.iter_mut()) { *bi = bi.add(*ai); }"
        } else {
            "butterfly_fwd(lo, hi, shard_len, m);"
        };

        if twiddle != G::zero() {
            writeln!(
                f,
                "    let m = {};",
                (self.get_mul_table)(twiddle.into_usize())
            )?;
        }

        if half == 1 {
            writeln!(
                f,
                "    let (lo, hi) = shards[{}..].split_at_mut(shard_len);
    {fwd_op_half1}",
                shard_offset(offset),
            )?;
        } else {
            writeln!(
                f,
                "    let block = &mut shards[{}..{}];
    for i in 0..{half} {{
        let (left, right) = block.split_at_mut((i + {half}) * shard_len);
        let a = &mut left[i * shard_len..(i + 1) * shard_len];
        let b = &mut right[..shard_len];
        {fwd_op}
    }}",
                shard_offset(offset),
                shard_offset(end),
            )?;
        }
        Ok(())
    }

    fn write_butterfly_inv(
        &self,
        f: &mut impl Write,
        twiddle: G,
        offset: usize,
        half: usize,
    ) -> io::Result<()> {
        let end = offset + half * 2;

        let inv_op = if twiddle == G::zero() {
            "for (ai, bi) in a.iter().zip(b.iter_mut()) { *bi = ai.add(*bi); }"
        } else {
            "butterfly_inv(a, b, shard_len, m);"
        };

        let inv_op_half1 = if twiddle == G::zero() {
            "for (ai, bi) in lo.iter().zip(hi.iter_mut()) { *bi = ai.add(*bi); }"
        } else {
            "butterfly_inv(lo, hi, shard_len, m);"
        };

        if twiddle != G::zero() {
            writeln!(
                f,
                "    let m = {};",
                (self.get_mul_table)(twiddle.into_usize()),
            )?;
        }

        if half == 1 {
            writeln!(
                f,
                "    let (lo, hi) = shards[{}..].split_at_mut(shard_len);
    {inv_op_half1}",
                shard_offset(offset),
            )?;
        } else {
            writeln!(
                f,
                "    let block = &mut shards[{}..{}];
    for i in 0..{half} {{
        let (left, right) = block.split_at_mut((i + {half}) * shard_len);
        let a = &mut left[i * shard_len..(i + 1) * shard_len];
        let b = &mut right[..shard_len];
        {inv_op}
    }}",
                shard_offset(offset),
                shard_offset(end),
            )?;
        }
        Ok(())
    }

    fn write_fft(
        &self,
        f: &mut impl Write,
        basis: &[G],
        lut: &[[G; FIELD_SIZE]; 8],
        l: u8,
        beta: G,
        offset: usize,
    ) -> io::Result<()> {
        let half = 1 << l;
        let twiddle = if l == 0 {
            beta
        } else {
            lut[l as usize][beta.into_usize()]
        };

        self.write_butterfly_fwd(f, twiddle, offset, half)?;

        if l == 0 {
            return Ok(());
        }

        let next_beta = beta.add(basis[l as usize]);
        self.write_fft(f, basis, lut, l - 1, beta, offset)?;
        self.write_fft(f, basis, lut, l - 1, next_beta, offset + half)?;
        Ok(())
    }

    fn write_ifft(
        &self,
        f: &mut impl Write,
        basis: &[G],
        lut: &[[G; FIELD_SIZE]; 8],
        l: u8,
        beta: G,
        offset: usize,
    ) -> io::Result<()> {
        let half = 1 << l;
        if l == 0 {
            let twiddle = beta;
            self.write_butterfly_inv(f, twiddle, offset, half)?;
            return Ok(());
        }

        let next_beta = beta.add(basis[l as usize]);
        self.write_ifft(f, basis, lut, l - 1, beta, offset)?;
        self.write_ifft(f, basis, lut, l - 1, next_beta, offset + (1 << l))?;

        let twiddle = lut[l as usize][beta.into_usize()];
        self.write_butterfly_inv(f, twiddle, offset, 1 << l)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_fft_case(
        &self,
        f: &mut impl Write,
        basis: &[G],
        lut: &[[G; FIELD_SIZE]; 8],
        n: usize,
        k: u8,
        beta: G,
        is_ifft: bool,
    ) -> io::Result<()> {
        write!(f, "{}", self.cfg)?;
        write!(f, "{}", self.attr)?;
        writeln!(
            f,
            "pub fn {}fft_sharded_k{k}{}(shards: &mut [{}], shard_len: usize) {{",
            if is_ifft { "i" } else { "" },
            if beta != G::zero() {
                format!("_o{:02x}", beta.into())
            } else {
                "".to_string()
            },
            self.g,
        )?;
        writeln!(
            f,
            "    debug_assert_eq!(shards.len(), {});",
            shard_offset(n)
        )?;
        if !is_ifft {
            self.write_fft(f, basis, lut, k - 1, beta, 0)?;
        } else {
            self.write_ifft(f, basis, lut, k - 1, beta, 0)?;
        }
        writeln!(f, "}}")?;
        writeln!(f)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_fft_zero_padded(
        &self,
        f: &mut impl Write,
        basis: &[G],
        lut: &[[G; FIELD_SIZE]; 8],
        l: u8,
        beta: G,
        offset: usize,
        log_support: u8,
    ) -> io::Result<()> {
        if log_support > l {
            return self.write_fft(f, basis, lut, l, beta, offset);
        }

        let half = 1 << l;
        write_copy_half(f, offset, half)?;

        if l == 0 {
            return Ok(());
        }

        let next_beta = beta.add(basis[l as usize]);
        self.write_fft_zero_padded(f, basis, lut, l - 1, beta, offset, log_support)?;
        let o2 = offset + half;
        self.write_fft_zero_padded(f, basis, lut, l - 1, next_beta, o2, log_support)?;
        Ok(())
    }

    fn write_fft_zero_padded_case(
        &self,
        f: &mut impl Write,
        basis: &[G],
        lut: &[[G; FIELD_SIZE]; 8],
        k: u8,
        log_support: u8,
    ) -> io::Result<()> {
        let n = 1 << k;
        let support = 1 << log_support;
        write!(f, "{}", self.cfg)?;
        write!(f, "{}", self.attr)?;
        writeln!(
            f,
            "pub fn fft_sharded_zero_padded_k{k}_s{support}(shards: &mut [{}], shard_len: usize) {{",
            self.g
        )?;
        writeln!(
            f,
            "    debug_assert_eq!(shards.len(), {});",
            shard_offset(n)
        )?;
        self.write_fft_zero_padded(f, basis, lut, k - 1, G::zero(), 0, log_support)?;
        writeln!(f, "}}")?;
        writeln!(f)?;
        Ok(())
    }

    fn write_unrolled_kernel(
        &self,
        f: &mut impl Write,
        basis: &[G],
        sub_poly_luts: &[[G; FIELD_SIZE]; 8],
        subspace_points: &[G; FIELD_SIZE],
    ) -> io::Result<()>
    where
        u8: From<G>,
    {
        writeln!(
            f,
            "\
            use additive_fft_reed_solomon_gf2p8::{{Gf2p8, {}}};
use super::{{butterfly_fwd, butterfly_inv, {}}};
{}",
            self.g, self.mul_table_import, self.extra_imports,
        )?;

        for k in 1..=8u8 {
            let n = 1usize << k;
            self.write_fft_case(f, basis, sub_poly_luts, n, k, G::zero(), false)?;
            self.write_fft_case(f, basis, sub_poly_luts, n, k, G::zero(), true)?;
        }

        for k in 1..8u8 {
            let n = 1usize << k;
            let omega = subspace_points[n];
            self.write_fft_case(f, basis, sub_poly_luts, n, k, omega, true)?;
        }

        for k in 1..=8u8 {
            for log_support in 0..k {
                self.write_fft_zero_padded_case(f, basis, sub_poly_luts, k, log_support)?;
            }
        }

        Ok(())
    }
}

fn write_points<G>(f: &mut impl Write, it: impl Iterator<Item = G>, has_subarrays: bool)
where
    u8: From<G>,
{
    for (i, point) in it.enumerate() {
        if i % 16 == 0 {
            write!(f, "\n    ").unwrap();
            if has_subarrays {
                write!(f, "    ").unwrap();
            }
        }
        write!(f, "0x{:02x}, ", u8::from(point)).unwrap();
    }
    if has_subarrays {
        writeln!(f, "\n    ],").unwrap();
    } else {
        writeln!(f, "\n];").unwrap();
    }
    writeln!(f).unwrap();
}

fn write_bytes(f: &mut impl Write, it: impl Iterator<Item = u8>, has_subarrays: bool) {
    for (i, b) in it.enumerate() {
        if i % 16 == 0 {
            write!(f, "\n    ").unwrap();
            if has_subarrays {
                write!(f, "    ").unwrap();
            }
        }
        write!(f, "0x{:02x}, ", b).unwrap();
    }
    if has_subarrays {
        writeln!(f, "\n    ],").unwrap();
    } else {
        writeln!(f, "\n];").unwrap();
    }
    writeln!(f).unwrap();
}

const LUT: UnrollTarget<Gf2p8_11d> = UnrollTarget {
    cfg: "",
    attr: "",
    get_mul_table: |t| format!("&MUL_TABLE[{t}]"),
    mul_table_import: "MUL_TABLE",
    g: "Gf2p8_11d",
    extra_imports: "",
    _phant: PhantomData,
};

/* Previous unrolled targets, kept here for possible future reference.
const SSE2: UnrollTarget<Gf2p8_11d> = UnrollTarget {
    cfg: "#[cfg(any(native_sse2, feature = \"compile_sse2\"))]\n",
    attr: "#[target_feature(enable = \"sse2\")]\n",
    get_mul_table: |t| format!("Gf2p8_11d({t:#04x})"),
    mul_table_import: "",
    g: "Gf2p8_11d",
    extra_imports: "",
    _phant: PhantomData,
};

const SSSE3: UnrollTarget<Gf2p8_11d> = UnrollTarget {
    cfg: "#[cfg(any(native_ssse3, feature = \"compile_ssse3\"))]\n",
    attr: "#[target_feature(enable = \"ssse3\")]\n",
    get_mul_table: |t| format!("&NIBBLE_MUL_TABLE[{t}]"),
    mul_table_import: "NIBBLE_MUL_TABLE",
    g: "Gf2p8_11d",
    extra_imports: "",
    _phant: PhantomData,
};

const AVX2: UnrollTarget<Gf2p8_11d> = UnrollTarget {
    cfg: "#[cfg(any(native_avx2, feature = \"compile_avx2\"))]\n",
    attr: "#[target_feature(enable = \"avx2\")]\n",
    get_mul_table: |t| format!("&NIBBLE_MUL_TABLE[{t}]"),
    mul_table_import: "NIBBLE_MUL_TABLE",
    g: "Gf2p8_11d",
    extra_imports: "",
    _phant: PhantomData,
};

const GFNI: UnrollTarget<Gf2p8_11d> = UnrollTarget {
    cfg: "#[cfg(any(native_gfni, feature = \"compile_gfni\"))]\n",
    attr: "#[target_feature(enable = \"avx512f,avx512bw,gfni\")]\n",
    get_mul_table: |t| format!("_mm512_set1_epi64(GFNI_MUL_TABLE[{t}] as i64)"),
    mul_table_import: "GFNI_MUL_TABLE",
    g: "Gf2p8_11d",
    extra_imports: "use std::arch::x86_64::*;\n",
    _phant: PhantomData,
};

const NEON: UnrollTarget<Gf2p8_11d> = UnrollTarget {
    cfg: "#[cfg(native_neon)]\n",
    attr: "",
    get_mul_table: |t| format!("&NIBBLE_MUL_TABLE[{t}]"),
    mul_table_import: "NIBBLE_MUL_TABLE",
    g: "Gf2p8_11d",
    extra_imports: "",
    _phant: PhantomData,
};
*/

/// An identifier for a transform node's twiddle: a level and the global index of its first shard.
type NodeRef = (u8, usize);

/// Twiddle references in body-first driver traversal order: DIT4 triples [m01, m23, m02], then the
/// DIT2 tail.
fn dit4_schedule(k: u8, inverse: bool) -> (Vec<[NodeRef; 3]>, Vec<NodeRef>) {
    let n = 1 << k;
    let triple = |lo: u8, start: usize| {
        let d = 1 << lo;
        [(lo, start), (lo, start + 2 * d), (lo + 1, start)]
    };
    let mut body = Vec::new();
    let mut tail = Vec::new();

    if !inverse {
        // Outermost pairs first
        let mut l = k;
        while l >= 2 {
            let lo = l - 2;
            for start in (0..n).step_by(4 << lo) {
                body.push(triple(lo, start));
            }
            l -= 2;
        }
        if l == 1 {
            tail.extend((0..n).step_by(2).map(|s| (0, s)));
        }
    } else {
        // Innermost pairs first
        let mut lo = 0;
        while lo + 1 < k {
            for start in (0..n).step_by(4 << lo) {
                body.push(triple(lo, start));
            }
            lo += 2;
        }
        if lo + 1 == k {
            tail.push((lo, 0));
        }
    }
    (body, tail)
}

fn twiddle<G: Gf2p8>(
    sub_poly_luts: &[[G; FIELD_SIZE]; 8],
    subspace_points: &[G; FIELD_SIZE],
    (l, s): NodeRef,
) -> G {
    let w = subspace_points[s];
    if l == 0 {
        w
    } else {
        sub_poly_luts[l as usize][w.into_usize()]
    }
}

struct ScheduleTarget<G> {
    name: &'static str,
    ty: &'static str,
    literal: fn(G) -> String,
    cfg: Option<&'static str>,
}

const CFG_PEASANT: &str = "#[cfg(target_feature = \"sse2\")]";
const CFG_NIBBLE: &str = "#[cfg(any(target_feature = \"ssse3\", target_feature = \"avx2\", neon))]";
const CFG_GFNI: &str = "#[cfg(avx512_gfni)]";

const fn lut_target<G: Gf2p8>() -> ScheduleTarget<G> {
    ScheduleTarget {
        name: "LUT",
        ty: "&[u8; 256]",
        literal: |t| format!("&MUL_TABLE[{}]", t.into_usize()),
        cfg: None,
    }
}

const fn peasant_target<G: Gf2p8>() -> ScheduleTarget<G> {
    ScheduleTarget {
        name: "PEASANT",
        ty: "u8",
        literal: |t| format!("{:#04x}", t.into()),
        cfg: Some(CFG_PEASANT),
    }
}

const fn gfni_target<G: Gf2p8>() -> ScheduleTarget<G> {
    ScheduleTarget {
        name: "GFNI",
        ty: "u64",
        literal: |t| format!("0x{:016x}", t.gfni_mul_matrix()),
        cfg: Some(CFG_GFNI),
    }
}

const fn nibble_target<G: Gf2p8>() -> ScheduleTarget<G> {
    ScheduleTarget {
        name: "NIBBLE",
        ty: "&[[u8; 16]; 2]",
        literal: |t| format!("&NIBBLE_MUL_TABLE[{}]", t.into_usize()),
        cfg: Some(CFG_NIBBLE),
    }
}

fn write_dit4_schedules<G: Gf2p8>(
    f: &mut impl Write,
    target: &ScheduleTarget<G>,
    sub_poly_luts: &[[G; FIELD_SIZE]; 8],
    subspace_points: &[G; FIELD_SIZE],
    fft_cases: &[(u8, usize)], // (k, offset) pairs actually used
    ifft_cases: &[(u8, usize)],
) -> io::Result<()> {
    let tw = |r: NodeRef, off: usize| {
        (target.literal)(twiddle(sub_poly_luts, subspace_points, (r.0, r.1 ^ off)))
    };

    for (dir, inverse, cases) in [("FFT", false, fft_cases), ("IFFT", true, ifft_cases)] {
        for &(k, off) in cases {
            let (body, tail) = dit4_schedule(k, inverse);
            let prefix = format!("{dir}_DIT4_{}_K{k}_O{off}", target.name);

            if let Some(c) = target.cfg {
                writeln!(f, "\n{c}")?;
            }
            writeln!(
                f,
                "pub static {prefix}: [[{}; 3]; {}] = [",
                target.ty,
                body.len()
            )?;
            for [a, b, c] in &body {
                writeln!(
                    f,
                    "    [{}, {}, {}],",
                    tw(*a, off),
                    tw(*b, off),
                    tw(*c, off)
                )?;
            }
            writeln!(f, "];")?;

            if let Some(c) = target.cfg {
                writeln!(f, "\n{c}")?;
            }
            if inverse {
                // One outermost node when k is odd.
                match tail.first() {
                    Some(r) => writeln!(
                        f,
                        "pub static {prefix}_TAIL: Option<{}> = Some({});",
                        target.ty,
                        tw(*r, off)
                    )?,
                    None => writeln!(f, "pub static {prefix}_TAIL: Option<{}> = None;", target.ty)?,
                }
            } else {
                writeln!(
                    f,
                    "pub static {prefix}_TAIL: [{}; {}] = [",
                    target.ty,
                    tail.len()
                )?;
                for r in &tail {
                    writeln!(f, "    {},", tw(*r, off))?;
                }
                writeln!(f, "];")?;
            }
        }
    }
    Ok(())
}

/// Writes the matrix for multiplication by W_l(ω_x), for each level l and each x >> l. Level l
/// occupies 256 >> l entries starting at 512 - (512 >> l), matching node_mul_index in
/// kernel/mod.rs.
fn write_node_mul_lut<G: Gf2p8 + fmt::Debug>(
    f: &mut impl Write,
    sub_poly_luts: &[[G; FIELD_SIZE]; 8],
    subspace_points: &[G; FIELD_SIZE],
) -> io::Result<()> {
    writeln!(f, "pub static NODE_MUL_LUT: [&[u8; 256]; 510] = [")?;
    for l in 0..8u8 {
        writeln!(f, "    // level {l}")?;
        let count = 256usize >> l;
        for j in 0..count {
            let w = subspace_points[j << l];
            let t = if l == 0 {
                w
            } else {
                sub_poly_luts[l as usize][w.into_usize()]
            };
            if j % 4 == 0 {
                write!(f, "    ")?;
            }
            write!(f, "&MUL_TABLE[{}],", t.into())?;
            if j % 4 == 3 || j == count - 1 {
                writeln!(f)?;
            } else {
                write!(f, " ")?;
            }
        }
    }
    writeln!(f, "];")
}

fn write_node_mul_peasant(
    f: &mut impl Write,
    norm_sub_poly_luts: &[[Gf2p8_11d; FIELD_SIZE]; 8],
    subspace_points: &[Gf2p8_11d; FIELD_SIZE],
) -> io::Result<()> {
    writeln!(f, "{CFG_PEASANT}")?;
    writeln!(f, "pub static NODE_MUL_PEASANT: [u8; 510] = [")?;
    for l in 0..8u8 {
        writeln!(f, "    // level {l}")?;
        let level: Vec<u8> = (0..(256usize >> l))
            .map(|j| {
                let w = subspace_points[j << l];
                let t = if l == 0 {
                    w
                } else {
                    norm_sub_poly_luts[l as usize][w.into_usize()]
                };
                u8::from(t)
            })
            .collect();
        for line in level.chunks(16) {
            let row: Vec<String> = line.iter().map(|b| format!("{b:#04x}")).collect();
            writeln!(f, "    {},", row.join(", "))?;
        }
    }
    writeln!(f, "];")
}

fn write_node_mul_nibble<G: Gf2p8 + fmt::Debug>(
    f: &mut impl Write,
    sub_poly_luts: &[[G; FIELD_SIZE]; 8],
    subspace_points: &[G; FIELD_SIZE],
) -> io::Result<()> {
    writeln!(f, "{CFG_NIBBLE}")?;
    writeln!(f, "pub static NODE_MUL_NIBBLE: [&[[u8; 16]; 2]; 510] = [")?;
    for l in 0..8u8 {
        writeln!(f, "    // level {l}")?;
        let count = 256usize >> l;
        for j in 0..count {
            let w = subspace_points[j << l];
            let t = if l == 0 {
                w
            } else {
                sub_poly_luts[l as usize][w.into_usize()]
            };
            if j % 4 == 0 {
                write!(f, "    ")?;
            }
            write!(f, "&NIBBLE_MUL_TABLE[{}],", t.into())?;
            if j % 4 == 3 || j == count - 1 {
                writeln!(f)?;
            } else {
                write!(f, " ")?;
            }
        }
    }
    writeln!(f, "];")
}

fn write_node_mul_gfni<G: Gf2p8 + fmt::Debug>(
    f: &mut impl Write,
    sub_poly_luts: &[[G; FIELD_SIZE]; 8],
    subspace_points: &[G; FIELD_SIZE],
) -> io::Result<()> {
    writeln!(f, "{CFG_GFNI}")?;
    writeln!(f, "pub static NODE_MUL_GFNI: [u64; 510] = [")?;
    for l in 0..8u8 {
        writeln!(f, "    // level {l}")?;
        let count = 256usize >> l;
        for j in 0..count {
            let w = subspace_points[j << l];
            let t = if l == 0 {
                w
            } else {
                sub_poly_luts[l as usize][w.into_usize()]
            };
            if j % 4 == 0 {
                write!(f, "    ")?;
            }
            write!(f, "0x{:016x},", t.gfni_mul_matrix())?;
            if j % 4 == 3 || j == count - 1 {
                writeln!(f)?;
            } else {
                write!(f, " ")?;
            }
        }
    }
    writeln!(f, "];")
}

fn write_basis_gens(
    out_dir: &Path,
    suffix: &'static str,
    basis: impl SubspaceBasis<Gf2p8_11d>,
    log_table: &[u8; FIELD_SIZE],
    inv_table: &[u8; FIELD_SIZE],
) -> io::Result<()> {
    let dest_poly = out_dir.join(format!("poly_11d_{suffix}.rs"));
    let mut f = BufWriter::new(File::create(&dest_poly)?);

    let is_standard = basis
        .into_iter()
        .enumerate()
        .all(|(i, v)| v.into_usize() == 1 << i);

    writeln!(f, "use super::{{MUL_TABLE, NIBBLE_MUL_TABLE}};")?;

    if !is_standard {
        write!(f, "\npub const BASIS: [u8; 8] = [")?;
        write_points(&mut f, basis.into_iter(), false);
    }

    let log_walsh = basis.gen_log_walsh_lut(log_table);
    write!(
        f,
        "\npub static LOG_WALSH_TABLE: [u8; {}] = [",
        EXP_TABLE_SIZE
    )?;
    write_bytes(&mut f, log_walsh.into_iter(), false);

    let (num_points, points_iter) = basis.iter_subspace_points();
    let subspace_points: [Gf2p8_11d; FIELD_SIZE] =
        points_iter.collect::<Vec<_>>().try_into().unwrap();

    if !is_standard {
        write!(f, "\npub static SUBSPACE: [u8; {}] = [", num_points)?;
        write_points(&mut f, subspace_points.into_iter(), false);

        // The inverse of SUBSPACE: indices of points in the subspace array
        let mut coords = [0u8; FIELD_SIZE];
        for (i, &w) in subspace_points.iter().enumerate() {
            coords[w.into_usize()] = i as u8;
        }
        write!(f, "\npub static COORDS: [u8; {}] = [", num_points)?;
        write_bytes(&mut f, coords.into_iter(), false);
    }

    let sub_poly_luts = basis.gen_all_norm_subspace_poly_luts(inv_table);

    writeln!(
        f,
        "\npub static SUBSPACE_POLY_VALUES: [[u8; {}]; 8] = [",
        FIELD_SIZE,
    )?;
    for lut in sub_poly_luts {
        write!(f, "    [")?;
        write_points(&mut f, lut.into_iter(), true);
    }
    writeln!(f, "];")?;

    let deriv_const: [Gf2p8_11d; 8] = basis.gen_norm_subspace_poly_deriv_lut(inv_table);
    write!(f, "\npub static SUBSPACE_POLY_DERIVS: [u8; 8] = [")?;
    write_points(&mut f, deriv_const.into_iter(), false);

    let base: Vec<_> = (1..=8u8).map(|k| (k, 0)).collect();
    let with_cosets: Vec<_> = base
        .iter()
        .copied()
        .chain((1..8u8).map(|k| (k, 1usize << k)))
        .collect();
    write_dit4_schedules(
        &mut f,
        &lut_target(),
        &sub_poly_luts,
        &subspace_points,
        &base,
        &base,
    )?;
    write_dit4_schedules(
        &mut f,
        &peasant_target(),
        &sub_poly_luts,
        &subspace_points,
        &base,
        &with_cosets,
    )?;
    write_dit4_schedules(
        &mut f,
        &nibble_target(),
        &sub_poly_luts,
        &subspace_points,
        &base,
        &with_cosets,
    )?;
    write_dit4_schedules(
        &mut f,
        &gfni_target(),
        &sub_poly_luts,
        &subspace_points,
        &base,
        &base,
    )?;

    write_node_mul_lut(&mut f, &sub_poly_luts, &subspace_points)?;
    write_node_mul_peasant(&mut f, &sub_poly_luts, &subspace_points)?;
    write_node_mul_nibble(&mut f, &sub_poly_luts, &subspace_points)?;
    write_node_mul_gfni(&mut f, &sub_poly_luts, &subspace_points)?;

    // The only remaining unrolled target now is LUT.
    let dest_kernel_lut = Path::new(&out_dir).join(format!("unrolled_lut_kernel_11d_{suffix}.rs"));
    let mut fkl = BufWriter::new(File::create(&dest_kernel_lut)?);
    LUT.write_unrolled_kernel(&mut fkl, basis.as_ref(), &sub_poly_luts, &subspace_points)
        .expect("LUT kernel");

    Ok(())
}

fn main() {
    let out_dir_var = env::var_os("OUT_DIR").unwrap();
    let out_dir = Path::new(&out_dir_var);
    let dest_path = out_dir.join("tables_11d.rs");
    let mut f = BufWriter::new(File::create(&dest_path).unwrap());

    let (exp_table, log_table) = Gf2p8_11d::exp_log_tables();
    let inv_table = Gf2p8_11d::inv_table(&exp_table, &log_table);
    write!(f, "pub static EXP_TABLE: [u8; {}] = [", EXP_TABLE_SIZE).unwrap();
    write_points(&mut f, exp_table.into_iter(), false);
    write!(f, "pub static LOG_TABLE: [u8; {}] = [", FIELD_SIZE).unwrap();
    write_points(&mut f, log_table.into_iter(), false);
    write!(f, "pub static INV_TABLE: [u8; {}] = [", FIELD_SIZE).unwrap();
    write_points(&mut f, inv_table.into_iter(), false);

    let mul_table: [[u8; FIELD_SIZE]; FIELD_SIZE] =
        std::array::from_fn(|x| Gf2p8_11d(x as u8).make_mul_table(&exp_table, &log_table));
    emit_table(
        &mut f,
        out_dir,
        "MUL_TABLE",
        "[[u8; 256]; 256]",
        mul_table.as_flattened(),
    )
    .unwrap();

    let gfni_mul_iter = Gf2p8_11d::iter_gfni_mul_matrices();
    let gfni_mul_mats: [u64; FIELD_SIZE] = gfni_mul_iter.collect::<Vec<_>>().try_into().unwrap();

    writeln!(f, "pub static GFNI_MUL_TABLE: [u64; {}] = [", FIELD_SIZE).unwrap();
    for mat in gfni_mul_mats {
        writeln!(f, "    0x{:016x},", mat).unwrap();
    }
    writeln!(f, "];\n").unwrap();

    let gfni_mul_by_log: [u64; FIELD_SIZE] =
        std::array::from_fn(|l| gfni_mul_mats[exp_table[l] as usize]);

    writeln!(f, "{CFG_GFNI}").unwrap();
    writeln!(f, "pub static GFNI_MUL_BY_LOG: [u64; {}] = [", FIELD_SIZE).unwrap();
    for mat in gfni_mul_by_log {
        writeln!(f, "    0x{:016x},", mat).unwrap();
    }
    writeln!(f, "];\n").unwrap();

    let nibble_mul_iter = Gf2p8_11d::iter_nibble_mul_tables();
    let nibble_mul_table: [NibbleMulTable; FIELD_SIZE] =
        nibble_mul_iter.collect::<Vec<_>>().try_into().unwrap();
    emit_table(
        &mut f,
        out_dir,
        "NIBBLE_MUL_TABLE",
        "[[[u8; 16]; 2]; 256]",
        nibble_mul_table.concat().as_flattened(),
    )
    .unwrap();

    let nibble_mul_by_log: [NibbleMulTable; FIELD_SIZE] =
        std::array::from_fn(|l| nibble_mul_table[exp_table[l] as usize]);
    emit_table(
        &mut f,
        out_dir,
        "NIBBLE_MUL_BY_LOG",
        "[[[u8; 16]; 2]; 256]",
        nibble_mul_by_log.concat().as_flattened(),
    )
    .unwrap();

    let cantor_basis = CantorBasis11d::new();
    write_basis_gens(out_dir, "cantor", cantor_basis, &log_table, &inv_table).unwrap();

    let standard_basis = StandardBasis11d::new();
    write_basis_gens(out_dir, "standard", standard_basis, &log_table, &inv_table).unwrap();

    // CPU feature aliasing
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| features.split(',').any(|x| x == f);
    match arch.as_str() {
        "x86_64" if has("avx512f") && has("avx512bw") && has("gfni") => {
            println!("cargo:rustc-cfg=avx512_gfni")
        }
        "aarch64" if has("neon") => println!("cargo:rustc-cfg=neon"),
        _ => (),
    }
    // Tweak the lint checker.
    println!("cargo:rustc-check-cfg=cfg(avx512_gfni)");
    println!("cargo:rustc-check-cfg=cfg(neon)");

    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=src/gf2p8lut.rs");
    println!("cargo:rerun-if-changed=src/poly_11d_lut.rs");
}
