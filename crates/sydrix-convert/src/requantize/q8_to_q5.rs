//! `q8_0` planes -> `q5_0` planes (sdx-format.md §2.4), the one lossy step of this crate. Groups
//! of 32 weights along `in` keep their place, so group `g` of the source is group `g` of the
//! result and nothing is moved across rows.
//!
//! A group is quantized as well as `q5_0` allows: llama.cpp's `quantize_row_q5_0_ref` sets the
//! scale to `max / -16` and rounds, which is one point of a wide family, so this tries a handful
//! of scales of both signs around it, refits each by least squares for the integers it gave, and
//! keeps the one with the least squared error once the scale is rounded to f16, the way it is
//! stored. The llama.cpp result is a candidate too, so no group is ever worse than with it.

use std::sync::Mutex;

use half::f16;

use crate::sdx::{Dtype, TENSOR_ALIGNMENT, align_up};

/// Weights per group, in both dtypes.
pub const GROUP: usize = 32;
const HALF: usize = GROUP / 2;
/// Weights per work item of a thread: big enough to hide the lock, small enough to balance.
const CHUNK_GROUPS: usize = 16384;
/// The scale candidates are `±amax / k`. The stored values are `scale · (q − 16)` with
/// `q ∈ 0..=31`, so `k` near 16 fills the range on the negative side and near 15 on the positive
/// one; the wider band catches groups where a few outliers are better clipped. On a real tensor
/// (a 12B model's expert `down`) a grid twice as fine, a range twice as wide or a third refit
/// moved the error by less than 0.1 %, and cost twice the time.
const K_FIRST: f32 = 13.0;
const K_STEP: f32 = 0.5;
const K_COUNT: usize = 9;
/// Largest finite f16: a scale beyond it is clamped, not turned into infinity.
const F16_MAX: f32 = 65504.0;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum QuantError {
    #[error("shape [{rows}, {cols}]: `in` must be a multiple of {GROUP}")]
    Shape { rows: usize, cols: usize },
    #[error("expected {expected} bytes of q8_0 for [{rows}, {cols}], got {got}")]
    Size {
        rows: usize,
        cols: usize,
        expected: u64,
        got: usize,
    },
    #[error("group {group} has a scale that is not finite")]
    BadScale { group: usize },
}

/// How far the result is from the `q8_0` values it came from (squared sums, so that tensors can
/// be added up), and the same for the llama.cpp rule, for comparison.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Quality {
    /// Sum of the squared source values.
    pub energy: f64,
    pub sq_err: f64,
    /// What the llama.cpp rule would have had.
    pub plain_sq_err: f64,
    /// Largest `sq_err / energy` of a group (groups without energy do not count).
    pub worst_group: f64,
    pub plain_worst_group: f64,
}

impl Quality {
    /// Relative RMS error: `sqrt(sq_err / energy)`.
    pub fn rel_rms(&self) -> f64 {
        ratio_root(self.sq_err, self.energy)
    }

    pub fn plain_rel_rms(&self) -> f64 {
        ratio_root(self.plain_sq_err, self.energy)
    }

    /// Relative RMS error of the worst group.
    pub fn worst_group_rel_rms(&self) -> f64 {
        self.worst_group.sqrt()
    }

    pub fn plain_worst_group_rel_rms(&self) -> f64 {
        self.plain_worst_group.sqrt()
    }

    pub fn add(&mut self, other: &Quality) {
        self.energy += other.energy;
        self.sq_err += other.sq_err;
        self.plain_sq_err += other.plain_sq_err;
        self.worst_group = self.worst_group.max(other.worst_group);
        self.plain_worst_group = self.plain_worst_group.max(other.plain_worst_group);
    }
}

fn ratio_root(num: f64, den: f64) -> f64 {
    if den > 0.0 { (num / den).sqrt() } else { 0.0 }
}

/// One group, quantized.
struct Group {
    /// The scale as stored, already rounded to f16.
    scale: f16,
    q: [u8; GROUP],
    sq_err: f32,
}

#[inline]
fn level(x: f32, inv: f32) -> u8 {
    // Round half up, as llama.cpp does (`x * id + 16.5` truncated).
    ((x * inv + 16.5).floor() as i32).clamp(0, 31) as u8
}

fn to_f16(d: f32) -> f16 {
    f16::from_f32(d.clamp(-F16_MAX, F16_MAX))
}

/// Squared error of `scale · (q − 16)` and the best integers for that scale.
fn quantize_with(x: &[f32; GROUP], scale: f16) -> Group {
    let d = scale.to_f32();
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut q = [0_u8; GROUP];
    let mut sq_err = 0.0_f32;
    for (qi, &xi) in q.iter_mut().zip(x) {
        *qi = level(xi, inv);
        let e = xi - d * (f32::from(*qi) - 16.0);
        sq_err += e * e;
    }
    Group { scale, q, sq_err }
}

/// The scale that minimizes the squared error for fixed integers; `None` if they are all 16.
fn refit(x: &[f32; GROUP], q: &[u8; GROUP]) -> Option<f32> {
    let (mut xq, mut qq) = (0.0_f32, 0.0_f32);
    for (&xi, &qi) in x.iter().zip(q) {
        let c = f32::from(qi) - 16.0;
        xq += xi * c;
        qq += c * c;
    }
    (qq > 0.0).then(|| xq / qq)
}

/// `quantize_row_q5_0_ref` of llama.cpp, with the scale rounded to f16 first only for the error.
fn plain_rule(x: &[f32; GROUP]) -> Group {
    let (mut amax, mut max) = (0.0_f32, 0.0_f32);
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -16.0;
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut q = [16_u8; GROUP];
    for (qi, &xi) in q.iter_mut().zip(x) {
        *qi = level(xi, inv);
    }
    let scale = to_f16(d);
    let sd = scale.to_f32();
    let sq_err = x
        .iter()
        .zip(&q)
        .map(|(&xi, &qi)| {
            let e = xi - sd * (f32::from(qi) - 16.0);
            e * e
        })
        .sum();
    Group { scale, q, sq_err }
}

/// Returns the group and the squared error of the plain rule.
fn quantize_group(x: &[f32; GROUP]) -> (Group, f32) {
    let plain = plain_rule(x);
    let plain_err = plain.sq_err;
    let amax = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let mut best = plain;
    if amax == 0.0 || best.sq_err == 0.0 {
        return (best, plain_err);
    }
    for sign in [-1.0_f32, 1.0] {
        for i in 0..K_COUNT {
            let d0 = sign * amax / (K_FIRST + K_STEP * i as f32);
            let inv = 1.0 / d0;
            let mut q = [0_u8; GROUP];
            for (qi, &xi) in q.iter_mut().zip(x) {
                *qi = level(xi, inv);
            }
            // Refit, round the scale as it is stored, redo the integers for that scale; once
            // more, because the second pass often finds a better scale.
            for _ in 0..2 {
                let Some(d) = refit(x, &q) else { break };
                let g = quantize_with(x, to_f16(d));
                q = g.q;
                if g.sq_err < best.sq_err {
                    best = g;
                }
            }
        }
    }
    (best, plain_err)
}

/// Stored positions of a `q5_0` tensor with `groups` groups: where `qh` and `scales` start (§2.4).
struct Q5Planes {
    qh: usize,
    scales: usize,
    bytes: usize,
}

fn q5_planes(groups: usize) -> Q5Planes {
    let align = |x: usize| align_up(x as u64, TENSOR_ALIGNMENT) as usize;
    let qh = align(groups * 16);
    let scales = align(qh + groups * 4);
    Q5Planes {
        qh,
        scales,
        bytes: scales + groups * 2,
    }
}

/// What a thread works on: the output of groups `first..first + n`.
struct Chunk<'a> {
    first: usize,
    qs: &'a mut [u8],
    qh: &'a mut [u8],
    scales: &'a mut [u8],
}

fn run_chunk(chunk: Chunk<'_>, qs8: &[u8], scales8: &[u8]) -> Result<Quality, QuantError> {
    let Chunk {
        first,
        qs,
        qh,
        scales,
    } = chunk;
    let mut quality = Quality::default();
    for (n, ((qs_out, qh_out), scale_out)) in qs
        .as_chunks_mut::<HALF>()
        .0
        .iter_mut()
        .zip(qh.as_chunks_mut::<4>().0.iter_mut())
        .zip(scales.as_chunks_mut::<2>().0.iter_mut())
        .enumerate()
    {
        let g = first + n;
        let d8 = f16::from_le_bytes([scales8[2 * g], scales8[2 * g + 1]]).to_f32();
        if !d8.is_finite() {
            return Err(QuantError::BadScale { group: g });
        }
        let mut x = [0.0_f32; GROUP];
        for (xi, &b) in x.iter_mut().zip(&qs8[g * GROUP..(g + 1) * GROUP]) {
            *xi = d8 * f32::from(b as i8);
        }
        let energy: f32 = x.iter().map(|v| v * v).sum();
        let (best, plain_err) = quantize_group(&x);

        let q = &best.q;
        let mut bits = 0_u32;
        for l in 0..HALF {
            qs_out[l] = (q[l] & 0x0F) | ((q[l + HALF] & 0x0F) << 4);
            bits |= u32::from(q[l] >> 4) << l;
            bits |= u32::from(q[l + HALF] >> 4) << (l + HALF);
        }
        qh_out.copy_from_slice(&bits.to_le_bytes());
        scale_out.copy_from_slice(&best.scale.to_le_bytes());

        quality.energy += f64::from(energy);
        quality.sq_err += f64::from(best.sq_err);
        quality.plain_sq_err += f64::from(plain_err);
        if energy > 0.0 {
            quality.worst_group = quality.worst_group.max(f64::from(best.sq_err / energy));
            quality.plain_worst_group =
                quality.plain_worst_group.max(f64::from(plain_err / energy));
        }
    }
    Ok(quality)
}

/// Turns the stored bytes of a `q8_0` tensor `[rows, cols]` into those of a `q5_0` one, on up to
/// `threads` threads. The result does not depend on the number of threads.
pub fn q8_0_to_q5_0(
    src: &[u8],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<(Vec<u8>, Quality), QuantError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(GROUP) {
        return Err(QuantError::Shape { rows, cols });
    }
    let shape = [rows as u64, cols as u64];
    let expected = Dtype::Q8_0.tensor_bytes(&shape);
    if expected != Some(src.len() as u64) {
        return Err(QuantError::Size {
            rows,
            cols,
            expected: expected.unwrap_or(0),
            got: src.len(),
        });
    }
    let groups = rows * (cols / GROUP);
    let planes = q5_planes(groups);
    let scales8_at = align_up((rows * cols) as u64, TENSOR_ALIGNMENT) as usize;
    let (qs8, scales8) = (&src[..rows * cols], &src[scales8_at..]);

    let mut out = vec![0_u8; planes.bytes];
    let (qs_plane, rest) = out.split_at_mut(planes.qh);
    let (qh_plane, rest) = rest.split_at_mut(planes.scales - planes.qh);
    let qs_plane = &mut qs_plane[..groups * HALF];
    let qh_plane = &mut qh_plane[..groups * 4];
    let scales_plane = rest;

    let chunks: Vec<Chunk<'_>> = qs_plane
        .chunks_mut(CHUNK_GROUPS * HALF)
        .zip(qh_plane.chunks_mut(CHUNK_GROUPS * 4))
        .zip(scales_plane.chunks_mut(CHUNK_GROUPS * 2))
        .enumerate()
        .map(|(i, ((qs, qh), scales))| Chunk {
            first: i * CHUNK_GROUPS,
            qs,
            qh,
            scales,
        })
        .collect();
    let count = chunks.len();
    let queue = Mutex::new(chunks.into_iter().enumerate());
    // One slot per chunk, merged in chunk order: the sums do not depend on who ran what.
    let results: Mutex<Vec<Option<Result<Quality, QuantError>>>> =
        Mutex::new((0..count).map(|_| None).collect());
    let workers = threads.clamp(1, count.max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let next = match queue.lock() {
                        Ok(mut q) => q.next(),
                        Err(_) => break,
                    };
                    let Some((i, chunk)) = next else { break };
                    let done = run_chunk(chunk, qs8, scales8);
                    let failed = done.is_err();
                    if let Ok(mut r) = results.lock() {
                        r[i] = Some(done);
                    }
                    if failed {
                        break;
                    }
                }
            });
        }
    });

    let mut quality = Quality::default();
    let results = results.into_inner().unwrap_or_default();
    for done in results {
        match done {
            Some(Ok(q)) => quality.add(&q),
            Some(Err(e)) => return Err(e),
            None => {} // a worker stopped on an error that is reported from its own slot
        }
    }
    Ok((out, quality))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::split_blocks;
    use crate::testing;

    type R<T = ()> = Result<T, Box<dyn std::error::Error>>;

    /// Deterministic xorshift, uniform in [0, 1).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn normal(&mut self) -> f32 {
            let (a, b) = (self.next().max(1e-7), self.next());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        }
    }

    /// A `q8_0` tensor `[rows, cols]` as stored (planes), from f32 values.
    fn q8_planes(values: &[f32], rows: usize, cols: usize) -> R<Vec<u8>> {
        Ok(testing::q8_0_stored(values, rows, cols))
    }

    fn dequant_q8(src: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        testing::dequant_q8_0(src, rows, cols)
    }

    fn dequant_q5(bytes: &[u8], rows: usize, cols: usize) -> R<Vec<f32>> {
        Ok(testing::dequant_q5_0(bytes, rows, cols))
    }

    /// The plain rule's groups as llama.cpp blocks, cut into planes by the converter's own
    /// (lossless) GGUF path, so the layout does not come from this file.
    fn plain_tensor_via_gguf_path(values: &[f32], rows: usize, cols: usize) -> R<Vec<u8>> {
        let mut blocks = Vec::new();
        for g in values.chunks(GROUP) {
            let x: [f32; GROUP] = g.try_into()?;
            let p = plain_rule(&x);
            blocks.extend_from_slice(&p.scale.to_le_bytes());
            let mut qh = 0_u32;
            let mut qs = [0_u8; HALF];
            for l in 0..HALF {
                qs[l] = (p.q[l] & 0xF) | ((p.q[l + HALF] & 0xF) << 4);
                qh |= u32::from(p.q[l] >> 4) << l;
                qh |= u32::from(p.q[l + HALF] >> 4) << (l + HALF);
            }
            blocks.extend_from_slice(&qh.to_le_bytes());
            blocks.extend_from_slice(&qs);
        }
        let mut planes = vec![Vec::new(); 3];
        split_blocks(Dtype::Q5_0, &blocks, &mut planes)?;
        let mut out = Vec::new();
        for plane in planes {
            out.resize(align_up(out.len() as u64, TENSOR_ALIGNMENT) as usize, 0);
            out.extend_from_slice(&plane);
        }
        assert_eq!(
            Some(out.len() as u64),
            Dtype::Q5_0.tensor_bytes(&[rows as u64, cols as u64])
        );
        Ok(out)
    }

    fn sq_err(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum()
    }

    fn data(kind: &str, n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed | 1);
        match kind {
            "normal" => (0..n).map(|_| 0.02 * rng.normal()).collect(),
            // Cubed normals: a few huge values among many small ones.
            "heavy" => (0..n).map(|_| 0.01 * rng.normal().powi(3)).collect(),
            // Mostly zero, with the occasional value, as a sparse layer is.
            "sparse" => (0..n)
                .map(|_| {
                    if rng.next() < 0.1 {
                        0.05 * rng.normal()
                    } else {
                        0.0
                    }
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    #[test]
    fn layout_agrees_with_the_dtype_table() {
        for groups in [1_usize, 7, 64, 1000, 4_128_768] {
            assert_eq!(
                Some(q5_planes(groups).bytes as u64),
                Dtype::Q5_0.tensor_bytes(&[groups as u64, 32])
            );
        }
    }

    #[test]
    fn plain_rule_decodes_through_the_converters_path() -> R {
        // Checks the test's own decoder and the plain rule against the lossless GGUF path.
        let (rows, cols) = (4, 96);
        let values = data("normal", rows * cols, 11);
        let bytes = plain_tensor_via_gguf_path(&values, rows, cols)?;
        let decoded = dequant_q5(&bytes, rows, cols)?;
        let energy: f64 = values.iter().map(|v| f64::from(v * v)).sum();
        let rel = (sq_err(&values, &decoded) / energy).sqrt();
        assert!(rel < 0.07, "{rel}");
        Ok(())
    }

    #[test]
    fn never_worse_than_the_plain_rule_in_any_group() -> R {
        for kind in ["normal", "heavy", "sparse"] {
            let (rows, cols) = (64, 256);
            let src = q8_planes(&data(kind, rows * cols, 5), rows, cols)?;
            let x = dequant_q8(&src, rows, cols);
            let (out, quality) = q8_0_to_q5_0(&src, rows, cols, 3)?;
            let mine = dequant_q5(&out, rows, cols)?;
            let plain = dequant_q5(&plain_tensor_via_gguf_path(&x, rows, cols)?, rows, cols)?;
            for g in 0..rows * cols / GROUP {
                let r = g * GROUP..(g + 1) * GROUP;
                let m = sq_err(&x[r.clone()], &mine[r.clone()]);
                let p = sq_err(&x[r.clone()], &plain[r]);
                // Rounding of the sums to f32 inside the search is the only slack.
                assert!(m <= p * (1.0 + 1e-5) + 1e-20, "{kind} group {g}: {m} > {p}");
            }
            // What is reported is what is there.
            let energy: f64 = x.iter().map(|v| f64::from(v * v)).sum();
            assert!((quality.energy - energy).abs() <= 1e-4 * energy, "{kind}");
            let total = sq_err(&x, &mine);
            assert!(
                (quality.sq_err - total).abs() <= 1e-3 * total.max(1e-20),
                "{kind}"
            );
            let plain_total = sq_err(&x, &plain);
            assert!((quality.plain_sq_err - plain_total).abs() <= 1e-3 * plain_total.max(1e-20));
            assert!(quality.sq_err <= quality.plain_sq_err);
            assert!(quality.worst_group <= quality.plain_worst_group * (1.0 + 1e-5));
        }
        Ok(())
    }

    #[test]
    fn search_beats_the_plain_rule_overall() -> R {
        let (rows, cols) = (128, 512);
        let src = q8_planes(&data("normal", rows * cols, 9), rows, cols)?;
        let (_, q) = q8_0_to_q5_0(&src, rows, cols, 2)?;
        assert!(
            q.sq_err < 0.95 * q.plain_sq_err,
            "{} vs {}",
            q.rel_rms(),
            q.plain_rel_rms()
        );
        // q5_0 of gaussian data: a few percent relative error, not more.
        assert!(q.rel_rms() < 0.06, "{}", q.rel_rms());
        Ok(())
    }

    #[test]
    fn error_is_within_half_a_step_where_nothing_is_clipped() -> R {
        let (rows, cols) = (8, 256);
        let src = q8_planes(&data("normal", rows * cols, 21), rows, cols)?;
        let x = dequant_q8(&src, rows, cols);
        let (out, _) = q8_0_to_q5_0(&src, rows, cols, 1)?;
        let y = dequant_q5(&out, rows, cols)?;
        let p = q5_planes(rows * cols / GROUP);
        for g in 0..rows * cols / GROUP {
            let d = f16::from_le_bytes([out[p.scales + 2 * g], out[p.scales + 2 * g + 1]])
                .to_f32()
                .abs();
            let amax = x[g * GROUP..(g + 1) * GROUP]
                .iter()
                .fold(0.0_f32, |m, v| m.max(v.abs()));
            for i in g * GROUP..(g + 1) * GROUP {
                // A value beyond the range is clipped, and is off by the part that sticks out.
                let bound = d / 2.0 + (x[i].abs() - 16.0 * d).max(0.0) + 1e-6 * amax;
                assert!((x[i] - y[i]).abs() <= bound, "group {g} element {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn zero_groups_and_extremes() -> R {
        let (rows, cols) = (2, 64);
        let mut values = vec![0.0_f32; rows * cols];
        values[40] = 3.0; // one group with a single value, the others empty
        values[64 + 5] = -1e-3;
        values[64 + 6] = 1e-3;
        let src = q8_planes(&values, rows, cols)?;
        let (out, quality) = q8_0_to_q5_0(&src, rows, cols, 1)?;
        let y = dequant_q5(&out, rows, cols)?;
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(
            y[..32].iter().all(|&v| v == 0.0),
            "an empty group stays empty"
        );
        assert!((y[40] - 3.0).abs() < 0.2);
        assert!(quality.rel_rms() < 0.1);
        // All zero: no energy, no error, no NaN.
        let zero = q8_planes(&[0.0; 64], 1, 64)?;
        let (out, q) = q8_0_to_q5_0(&zero, 1, 64, 4)?;
        assert!(dequant_q5(&out, 1, 64)?.iter().all(|&v| v == 0.0));
        assert_eq!((q.energy, q.sq_err, q.rel_rms()), (0.0, 0.0, 0.0));
        Ok(())
    }

    #[test]
    fn huge_scales_do_not_turn_into_infinity() -> R {
        // The scale of q5_0 is about a sixteenth of the largest value: 127 x 65504 / 16 does not
        // fit in f16, and must be clamped.
        let size = Dtype::Q8_0.tensor_bytes(&[1, 32]).ok_or("size")? as usize;
        let mut src = vec![0_u8; size];
        src[0] = 127;
        src[1] = 0x81; // -127
        src[256..258].copy_from_slice(&f16::MAX.to_le_bytes());
        let (out, _) = q8_0_to_q5_0(&src, 1, 32, 1)?;
        let p = q5_planes(1);
        assert!(f16::from_le_bytes([out[p.scales], out[p.scales + 1]]).is_finite());
        Ok(())
    }

    #[test]
    fn non_finite_source_and_bad_shapes_are_refused() -> R {
        let src = q8_planes(&data("normal", 64, 3), 2, 32)?;
        let mut bad = src.clone();
        bad[256 + 2..256 + 4].copy_from_slice(&f16::NAN.to_le_bytes());
        assert_eq!(
            q8_0_to_q5_0(&bad, 2, 32, 2).err(),
            Some(QuantError::BadScale { group: 1 })
        );
        bad[256 + 2..256 + 4].copy_from_slice(&f16::INFINITY.to_le_bytes());
        assert!(matches!(
            q8_0_to_q5_0(&bad, 2, 32, 1),
            Err(QuantError::BadScale { .. })
        ));
        assert!(matches!(
            q8_0_to_q5_0(&src, 2, 48, 1),
            Err(QuantError::Shape { .. })
        ));
        assert!(matches!(
            q8_0_to_q5_0(&src, 1, 32, 1),
            Err(QuantError::Size { .. })
        ));
        assert!(matches!(
            q8_0_to_q5_0(&src[1..], 2, 32, 1),
            Err(QuantError::Size { .. })
        ));
        Ok(())
    }

    #[test]
    fn threads_do_not_change_the_result() -> R {
        let (rows, cols) = (700, 1024); // more than one chunk
        let src = q8_planes(&data("heavy", rows * cols, 17), rows, cols)?;
        let one = q8_0_to_q5_0(&src, rows, cols, 1)?;
        let many = q8_0_to_q5_0(&src, rows, cols, 7)?;
        assert_eq!(one.0, many.0);
        assert_eq!(one.1, many.1);
        Ok(())
    }
}
