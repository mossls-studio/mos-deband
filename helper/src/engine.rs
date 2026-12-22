// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Pure-Rust multi-iteration symmetric 4-tap stochastic debanding engine
//! inspired by libplacebo / gradfun, followed by triangular-PDF (TPDF) dithering.
//!
//! Strictly decoupled from protocol, JSON, I/O, and localization layers.

use std::f32::consts::FRAC_PI_2;
use std::thread;

/// Bit depth step size for triangular-PDF dithering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherBits {
    Bits8,
    Bits10,
    Bits12,
}

impl DitherBits {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::Bits10,
            2 => Self::Bits12,
            _ => Self::Bits8,
        }
    }

    #[inline]
    pub fn lsb(self) -> f32 {
        match self {
            Self::Bits8 => 1.0 / 255.0,
            Self::Bits10 => 1.0 / 1023.0,
            Self::Bits12 => 1.0 / 4095.0,
        }
    }
}

/// Output visualization mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    Result,
    AmplifiedDiff,
    DebandMask,
}

impl OutputMode {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::AmplifiedDiff,
            2 => Self::DebandMask,
            _ => Self::Result,
        }
    }
}

/// Typed rendering parameters for `mos.deband`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Debanding threshold in 8-bit code steps (`0.0..=64.0`, effective `threshold / 255.0`).
    pub threshold: f32,
    /// Base stochastic sampling radius in layer pixels (`0.0..=128.0`).
    pub radius: f32,
    /// Number of widening symmetric 4-tap iterations (`1..=4`).
    pub iterations: u32,
    /// Edge preservation knee tightness (`0.0..=1.0`).
    pub edge_preserve: f32,
    /// TPDF dithering amplitude in LSB units (`0.0..=4.0`).
    pub dither_strength: f32,
    /// Target bit depth for TPDF dithering LSB.
    pub dither_bits: DitherBits,
    /// When true, incorporate layer `time` into the deterministic spatial hash seed.
    pub temporal_seed: bool,
    /// Output visualization mode.
    pub output_mode: OutputMode,
    /// Final dry/wet blend ratio (`0.0..=1.0`) for `OutputMode::Result`.
    pub mix: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            threshold: 4.0,
            radius: 16.0,
            iterations: 2,
            edge_preserve: 0.65,
            dither_strength: 1.0,
            dither_bits: DitherBits::Bits8,
            temporal_seed: false,
            output_mode: OutputMode::Result,
            mix: 1.0,
        }
    }
}

/// Debanding operates purely inside existing frame bounds.
pub fn padding(_params: &Params, _scale: f64) -> u32 {
    0
}

#[inline]
fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_pixel(x: i32, y: i32, stream: u32, frame_seed: u32) -> u32 {
    let h = hash32((x as u32).wrapping_mul(0x9e37_79b9) ^ frame_seed);
    let h = hash32(h.wrapping_add((y as u32).wrapping_mul(0x85eb_ca6b)));
    hash32(h ^ stream.wrapping_mul(0xc2b2_ae35))
}

#[inline]
fn u32_to_unit_f32(v: u32) -> f32 {
    (v >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Compute soft blend weight in `[0.0, 1.0]` given coupled deviation `diff`,
/// normalized threshold `thr`, and edge preservation factor `ep` (`0.0..=1.0`).
#[inline]
fn deband_weight(diff: f32, thr: f32, ep: f32) -> f32 {
    if thr <= 0.0 {
        return 0.0;
    }
    let ratio = diff / thr;
    // Lower edge_preserve allows wider flat-band smoothing; higher edge_preserve
    // tightens the cutoff and rolls off gently starting near 0.
    let hi = 1.0 + 0.6 * (1.0 - ep);
    let lo = (1.0 - ep) * 0.9 * hi;
    if ratio <= lo {
        1.0
    } else if ratio >= hi {
        0.0
    } else {
        1.0 - smoothstep(lo, hi, ratio)
    }
}

/// Bilinear fetch of straight RGBA `[r, g, b, a]` clamped to frame bounds.
#[inline]
fn sample_bilinear(src: &[[f32; 4]], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 4] {
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let cx = fx.clamp(0.0, max_x);
    let cy = fy.clamp(0.0, max_y);

    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;

    let p00 = src[y0 * w + x0];
    let p10 = src[y0 * w + x1];
    let p01 = src[y1 * w + x0];
    let p11 = src[y1 * w + x1];

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
        p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
    ]
}

#[inline]
fn max3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).max(c)
}

#[inline]
fn process_pixel(
    src: &[[f32; 4]],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    ox: i64,
    oy: i64,
    thr: f32,
    radius_px: f32,
    iterations: u32,
    ep: f32,
    dither_amp: f32,
    frame_seed: u32,
    output_mode: OutputMode,
    mix: f32,
) -> [f32; 4] {
    let orig = src[y * w + x];
    let orig_a = orig[3];

    if orig_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }

    let hx = (x as i64 - ox) as i32;
    let hy = (y as i64 - oy) as i32;
    let fx = x as f32;
    let fy = y as f32;

    let mut sum_r = 0.0_f32;
    let mut sum_g = 0.0_f32;
    let mut sum_b = 0.0_f32;
    let mut sum_w = 0.0_f32;
    let mut keep_orig = 1.0_f32;

    if thr > 0.0 && radius_px > 0.0 && iterations > 0 {
        // Local 4-neighbor gradient rejects anti-aliased sharp edge midpoints and 1px strokes
        // where opposite wide-radius taps happen to straddle symmetrically around `orig`.
        let lx = x.saturating_sub(1);
        let rx = (x + 1).min(w - 1);
        let uy = y.saturating_sub(1);
        let dy_idx = (y + 1).min(h - 1);
        let pl = src[y * w + lx];
        let pr = src[y * w + rx];
        let pu = src[uy * w + x];
        let pd = src[dy_idx * w + x];
        let local_grad_rgb = 0.5
            * max3(
                (pr[0] - pl[0]).abs(),
                (pr[1] - pl[1]).abs(),
                (pr[2] - pl[2]).abs(),
            )
            .max(max3(
                (pd[0] - pu[0]).abs(),
                (pd[1] - pu[1]).abs(),
                (pd[2] - pu[2]).abs(),
            ));
        let local_grad_a = 0.5 * (pr[3] - pl[3]).abs().max((pd[3] - pu[3]).abs());
        let local_diff = local_grad_rgb.max(local_grad_a);

        // Also check immediate 1-px neighbor max deviation from orig to protect crisp text edges.
        let adj_step = max3(
            (pl[0] - orig[0]).abs(),
            (pl[1] - orig[1]).abs(),
            (pl[2] - orig[2]).abs(),
        )
        .max(max3(
            (pr[0] - orig[0]).abs(),
            (pr[1] - orig[1]).abs(),
            (pr[2] - orig[2]).abs(),
        ))
        .max(max3(
            (pu[0] - orig[0]).abs(),
            (pu[1] - orig[1]).abs(),
            (pu[2] - orig[2]).abs(),
        ))
        .max(max3(
            (pd[0] - orig[0]).abs(),
            (pd[1] - orig[1]).abs(),
            (pd[2] - orig[2]).abs(),
        ));
        let base_edge = local_diff.max(0.5 * adj_step);

        for k in 1..=iterations {
            let stream_base = k * 4;
            let u_r = u32_to_unit_f32(hash_pixel(hx, hy, stream_base, frame_seed));
            let u_a = u32_to_unit_f32(hash_pixel(hx, hy, stream_base + 1, frame_seed));

            let dist = u_r * radius_px * (k as f32);
            let theta = u_a * FRAC_PI_2;
            let dx = dist * theta.cos();
            let dy = dist * theta.sin();

            // 4-tap rotationally symmetric stencil across all four quadrants.
            let p1 = sample_bilinear(src, w, h, fx + dx, fy + dy);
            let p2 = sample_bilinear(src, w, h, fx - dx, fy - dy);
            let p3 = sample_bilinear(src, w, h, fx - dy, fy + dx);
            let p4 = sample_bilinear(src, w, h, fx + dy, fy - dx);

            let avg_r = 0.25 * (p1[0] + p2[0] + p3[0] + p4[0]);
            let avg_g = 0.25 * (p1[1] + p2[1] + p3[1] + p4[1]);
            let avg_b = 0.25 * (p1[2] + p2[2] + p3[2] + p4[2]);
            let avg_a = 0.25 * (p1[3] + p2[3] + p3[3] + p4[3]);

            // Coupled deviation from mean and opposite-pair midpoints (preserves true linear
            // gradients across wide radii while rejecting thin lines, corners, and step edges).
            let diff_avg = max3(
                (orig[0] - avg_r).abs(),
                (orig[1] - avg_g).abs(),
                (orig[2] - avg_b).abs(),
            );

            let mid1_r = (0.5 * (p1[0] + p2[0]) - orig[0]).abs();
            let mid1_g = (0.5 * (p1[1] + p2[1]) - orig[1]).abs();
            let mid1_b = (0.5 * (p1[2] + p2[2]) - orig[2]).abs();
            let mid2_r = (0.5 * (p3[0] + p4[0]) - orig[0]).abs();
            let mid2_g = (0.5 * (p3[1] + p4[1]) - orig[1]).abs();
            let mid2_b = (0.5 * (p3[2] + p4[2]) - orig[2]).abs();
            let diff_mid = max3(mid1_r, mid1_g, mid1_b).max(max3(mid2_r, mid2_g, mid2_b));

            // Protect semi-transparent alpha borders from pulling transparent voids into RGB.
            let diff_alpha = (orig_a - avg_a)
                .abs()
                .max((orig_a - p1[3]).abs())
                .max((orig_a - p2[3]).abs())
                .max((orig_a - p3[3]).abs())
                .max((orig_a - p4[3]).abs());

            let diff = diff_avg.max(diff_mid).max(diff_alpha).max(base_edge);
            let weight = deband_weight(diff, thr, ep);
            if weight > 0.0 {
                sum_r += avg_r * weight;
                sum_g += avg_g * weight;
                sum_b += avg_b * weight;
                sum_w += weight;
                keep_orig *= 1.0 - weight;
            }
        }
    }

    let mask = (1.0 - keep_orig).clamp(0.0, 1.0);
    let col = if sum_w > 0.0 {
        let inv_w = 1.0 / sum_w;
        [
            orig[0] + (sum_r * inv_w - orig[0]) * mask,
            orig[1] + (sum_g * inv_w - orig[1]) * mask,
            orig[2] + (sum_b * inv_w - orig[2]) * mask,
        ]
    } else {
        [orig[0], orig[1], orig[2]]
    };

    // Final monochrome triangular-PDF dithering to prevent downstream re-banding.
    let mut final_rgb = col;
    if dither_amp > 0.0 {
        let u1 = u32_to_unit_f32(hash_pixel(hx, hy, 0x100, frame_seed));
        let u2 = u32_to_unit_f32(hash_pixel(hx, hy, 0x101, frame_seed));
        let tpdf = (u1 - u2) * dither_amp;
        for c in 0..3 {
            let v = final_rgb[c] + tpdf;
            final_rgb[c] = if orig[c] >= 0.0 { v.max(0.0) } else { v };
        }
    }

    let out_rgb = match output_mode {
        OutputMode::Result => [
            orig[0] + (final_rgb[0] - orig[0]) * mix,
            orig[1] + (final_rgb[1] - orig[1]) * mix,
            orig[2] + (final_rgb[2] - orig[2]) * mix,
        ],
        OutputMode::AmplifiedDiff => [
            (0.5 + (final_rgb[0] - orig[0]) * 16.0).clamp(0.0, 1.0),
            (0.5 + (final_rgb[1] - orig[1]) * 16.0).clamp(0.0, 1.0),
            (0.5 + (final_rgb[2] - orig[2]) * 16.0).clamp(0.0, 1.0),
        ],
        OutputMode::DebandMask => [mask, mask, mask],
    };

    [
        sanitize(out_rgb[0]) * orig_a,
        sanitize(out_rgb[1]) * orig_a,
        sanitize(out_rgb[2]) * orig_a,
        orig_a,
    ]
}

fn worker_count(total_pixels: usize) -> usize {
    if total_pixels < 16_384 {
        return 1;
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16)
}

/// Process a premultiplied RGBA `f32` frame buffer in place.
pub fn render(
    pixels: &mut [f32],
    width: usize,
    height: usize,
    origin: [f64; 2],
    scale: f64,
    time: f64,
    params: &Params,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    let total_pixels = width
        .checked_mul(height)
        .ok_or_else(|| "frame dimensions overflow".to_string())?;
    let expected = total_pixels
        .checked_mul(4)
        .ok_or_else(|| "frame byte count overflow".to_string())?;
    if pixels.len() < expected {
        return Err(format!(
            "buffer too small: got {} floats, expected {expected}",
            pixels.len()
        ));
    }

    let mix = if params.mix.is_finite() {
        params.mix.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if params.output_mode == OutputMode::Result && mix <= 0.0 {
        return Ok(());
    }

    let thr = if params.threshold.is_finite() {
        params.threshold.clamp(0.0, 64.0) / 255.0
    } else {
        0.0
    };
    let eff_scale = if scale.is_finite() && scale > 0.0 {
        scale as f32
    } else {
        1.0
    };
    let radius_px = if params.radius.is_finite() {
        params.radius.clamp(0.0, 128.0) * eff_scale
    } else {
        0.0
    };
    let iterations = params.iterations.clamp(1, 4);
    let ep = if params.edge_preserve.is_finite() {
        params.edge_preserve.clamp(0.0, 1.0)
    } else {
        0.65
    };
    let dither_amp = if params.dither_strength.is_finite() {
        params.dither_strength.clamp(0.0, 4.0) * params.dither_bits.lsb()
    } else {
        0.0
    };
    let frame_seed = if params.temporal_seed && time.is_finite() {
        let q = (time * 10_000.0).round() as i64 as u64;
        hash32((q as u32) ^ ((q >> 32) as u32).wrapping_mul(0x9e37_79b9))
    } else {
        0
    };
    let ox = if origin[0].is_finite() {
        origin[0].round() as i64
    } else {
        0
    };
    let oy = if origin[1].is_finite() {
        origin[1].round() as i64
    } else {
        0
    };

    let buf = &mut pixels[..expected];
    let n_threads = worker_count(total_pixels);

    // Stage 1: Sanitize and unpremultiply into a contiguous straight-RGBA read buffer.
    let mut src = vec![[0.0_f32; 4]; total_pixels];
    if n_threads == 1 {
        for (dst, px) in src.iter_mut().zip(buf.chunks_exact(4)) {
            let a = sanitize(px[3]).clamp(0.0, 1.0);
            if a > 1e-6 {
                let inv = 1.0 / a;
                *dst = [
                    sanitize(px[0]) * inv,
                    sanitize(px[1]) * inv,
                    sanitize(px[2]) * inv,
                    a,
                ];
            }
        }
    } else {
        let rows_per = height.div_ceil(n_threads);
        let row_src = width;
        let row_buf = width * 4;
        thread::scope(|scope| {
            let mut src_rem = src.as_mut_slice();
            let mut buf_rem: &[f32] = buf;
            while !src_rem.is_empty() {
                let take = (rows_per * row_src).min(src_rem.len());
                let take_buf = (rows_per * row_buf).min(buf_rem.len());
                let (s_chunk, s_rest) = src_rem.split_at_mut(take);
                let (b_chunk, b_rest) = buf_rem.split_at(take_buf);
                src_rem = s_rest;
                buf_rem = b_rest;
                scope.spawn(move || {
                    for (dst, px) in s_chunk.iter_mut().zip(b_chunk.chunks_exact(4)) {
                        let a = sanitize(px[3]).clamp(0.0, 1.0);
                        if a > 1e-6 {
                            let inv = 1.0 / a;
                            *dst = [
                                sanitize(px[0]) * inv,
                                sanitize(px[1]) * inv,
                                sanitize(px[2]) * inv,
                                a,
                            ];
                        }
                    }
                });
            }
        });
    }

    let src_ref: &[[f32; 4]] = &src;

    // Stage 2: Parallel row-band stochastic debanding + TPDF dithering + premultiply write.
    let output_mode = params.output_mode;
    if n_threads == 1 {
        for y in 0..height {
            let row = &mut buf[y * width * 4..(y + 1) * width * 4];
            for x in 0..width {
                let p = process_pixel(
                    src_ref,
                    width,
                    height,
                    x,
                    y,
                    ox,
                    oy,
                    thr,
                    radius_px,
                    iterations,
                    ep,
                    dither_amp,
                    frame_seed,
                    output_mode,
                    mix,
                );
                let o = x * 4;
                row[o] = p[0];
                row[o + 1] = p[1];
                row[o + 2] = p[2];
                row[o + 3] = p[3];
            }
        }
    } else {
        let rows_per = height.div_ceil(n_threads);
        let row_floats = width * 4;
        thread::scope(|scope| {
            let mut rem = buf;
            let mut y_start = 0usize;
            while !rem.is_empty() {
                let take_rows = rows_per.min(height - y_start);
                let (chunk, rest) = rem.split_at_mut(take_rows * row_floats);
                let ys = y_start;
                rem = rest;
                y_start += take_rows;
                scope.spawn(move || {
                    for ly in 0..take_rows {
                        let y = ys + ly;
                        let row = &mut chunk[ly * row_floats..(ly + 1) * row_floats];
                        for x in 0..width {
                            let p = process_pixel(
                                src_ref,
                                width,
                                height,
                                x,
                                y,
                                ox,
                                oy,
                                thr,
                                radius_px,
                                iterations,
                                ep,
                                dither_amp,
                                frame_seed,
                                output_mode,
                                mix,
                            );
                            let o = x * 4;
                            row[o] = p[0];
                            row[o + 1] = p[1];
                            row[o + 2] = p[2];
                            row[o + 3] = p[3];
                        }
                    }
                });
            }
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_banded_ramp_with_edge(w: usize, h: usize, step_8bit: f32) -> Vec<f32> {
        let mut buf = vec![0.0_f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = if y < h * 2 / 3 {
                    // Horizontal stepped gradient (bands every few pixels).
                    let raw = (x as f32 / (w - 1) as f32) * 0.5;
                    let q = step_8bit / 255.0;
                    (raw / q).floor() * q
                } else if x < w / 2 {
                    0.05
                } else {
                    0.95
                };
                let o = (y * w + x) * 4;
                buf[o] = v;
                buf[o + 1] = v;
                buf[o + 2] = v;
                buf[o + 3] = 1.0;
            }
        }
        buf
    }

    fn horiz_laplacian_energy(buf: &[f32], w: usize, y0: usize, y1: usize) -> f64 {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for y in y0..y1 {
            for x in 1..(w - 1) {
                let l = buf[(y * w + x - 1) * 4] as f64;
                let c = buf[(y * w + x) * 4] as f64;
                let r = buf[(y * w + x + 1) * 4] as f64;
                let lap = l - 2.0 * c + r;
                sum += lap * lap;
                count += 1;
            }
        }
        sum / count.max(1) as f64
    }

    #[test]
    fn padding_is_always_zero() {
        assert_eq!(padding(&Params::default(), 1.0), 0);
        assert_eq!(padding(&Params::default(), 4.0), 0);
    }

    #[test]
    fn mix_zero_is_exact_identity() {
        let orig = make_banded_ramp_with_edge(64, 48, 4.0);
        let mut out = orig.clone();
        let params = Params {
            mix: 0.0,
            ..Params::default()
        };
        render(&mut out, 64, 48, [0.0, 0.0], 1.0, 0.0, &params).unwrap();
        assert_eq!(orig, out);
    }

    #[test]
    fn smooths_banding_while_preserving_sharp_edge() {
        let (w, h) = (256, 128);
        let step = 4.0_f32;
        let orig = make_banded_ramp_with_edge(w, h, step);
        let mut out = orig.clone();
        let params = Params {
            threshold: 6.0,
            radius: 18.0,
            iterations: 3,
            edge_preserve: 0.65,
            dither_strength: 0.0,
            ..Params::default()
        };
        render(&mut out, w, h, [0.0, 0.0], 1.0, 0.0, &params).unwrap();

        let y0 = 8;
        let y1 = h * 2 / 3 - 8;
        let lap_before = horiz_laplacian_energy(&orig, w, y0, y1);
        let lap_after = horiz_laplacian_energy(&out, w, y0, y1);
        assert!(
            lap_after < lap_before * 0.35,
            "expected banding Laplacian energy drop >65%, before={lap_before:.3e}, after={lap_after:.3e}"
        );

        // Verify RMSE against the underlying continuous linear ramp (offset by half quantization step).
        let q = step / 255.0;
        let rmse = |buf: &[f32]| -> f64 {
            let mut sum = 0.0_f64;
            let mut n = 0usize;
            for y in y0..y1 {
                for x in 16..(w - 16) {
                    let ideal = (x as f32 / (w - 1) as f32) * 0.5 - 0.5 * q;
                    let d = buf[(y * w + x) * 4] - ideal;
                    sum += (d * d) as f64;
                    n += 1;
                }
            }
            (sum / n.max(1) as f64).sqrt()
        };
        let rmse_before = rmse(&orig);
        let rmse_after = rmse(&out);
        assert!(
            rmse_after < rmse_before * 0.45,
            "expected ramp RMSE drop >55%, before={rmse_before:.3e}, after={rmse_after:.3e}"
        );

        // Verify column-averaged step discontinuity across band boundaries drops sharply.
        let max_col_step = |buf: &[f32]| -> f64 {
            let mut col_mean = vec![0.0_f64; w];
            let rows = (y1 - y0) as f64;
            for x in 0..w {
                let mut s = 0.0_f64;
                for y in y0..y1 {
                    s += buf[(y * w + x) * 4] as f64;
                }
                col_mean[x] = s / rows;
            }
            let mut m = 0.0_f64;
            for x in 16..(w - 16) {
                m = m.max((col_mean[x] - col_mean[x - 1]).abs());
            }
            m
        };
        let step_before = max_col_step(&orig);
        let step_after = max_col_step(&out);
        assert!(
            step_after < step_before * 0.30,
            "expected band step discontinuity drop >70%, before={step_before:.3e}, after={step_after:.3e}"
        );

        // Sharp edge across x=127..128 in bottom third must remain razor sharp.
        let y_edge = h * 5 / 6;
        let left = out[(y_edge * w + w / 2 - 1) * 4];
        let right = out[(y_edge * w + w / 2) * 4];
        assert!((left - 0.05).abs() < 1e-4, "left edge smeared: {left}");
        assert!((right - 0.95).abs() < 1e-4, "right edge smeared: {right}");
    }

    #[test]
    fn deterministic_and_temporal_seed_differs() {
        let (w, h) = (64, 64);
        let orig = make_banded_ramp_with_edge(w, h, 2.0);
        let mut a = orig.clone();
        let mut b = orig.clone();
        let mut c = orig.clone();
        let mut d = orig.clone();

        let static_p = Params {
            temporal_seed: false,
            ..Params::default()
        };
        render(&mut a, w, h, [0.0, 0.0], 1.0, 0.0, &static_p).unwrap();
        render(&mut b, w, h, [0.0, 0.0], 1.0, 1.5, &static_p).unwrap();
        assert_eq!(a, b, "static seed must be time-invariant");

        let temp_p = Params {
            temporal_seed: true,
            ..Params::default()
        };
        render(&mut c, w, h, [0.0, 0.0], 1.0, 0.0, &temp_p).unwrap();
        render(&mut d, w, h, [0.0, 0.0], 1.0, 0.04, &temp_p).unwrap();
        assert_ne!(c, d, "temporal seed must change stochastic pattern over time");
    }

    #[test]
    fn tpdf_dither_respects_bit_depth_and_is_zero_mean() {
        let (w, h) = (128, 128);
        let make_flat = || {
            let mut b = vec![0.0_f32; w * h * 4];
            for px in b.chunks_exact_mut(4) {
                px[0] = 0.5;
                px[1] = 0.5;
                px[2] = 0.5;
                px[3] = 1.0;
            }
            b
        };
        for bits in [DitherBits::Bits8, DitherBits::Bits10, DitherBits::Bits12] {
            let mut buf = make_flat();
            let p = Params {
                threshold: 0.0,
                dither_strength: 1.0,
                dither_bits: bits,
                ..Params::default()
            };
            render(&mut buf, w, h, [0.0, 0.0], 1.0, 0.0, &p).unwrap();
            let lsb = bits.lsb() as f64;
            let mut sum = 0.0_f64;
            let mut max_abs = 0.0_f64;
            for px in buf.chunks_exact(4) {
                let d = px[0] as f64 - 0.5;
                sum += d;
                max_abs = max_abs.max(d.abs());
                assert!(px[0] == px[1] && px[1] == px[2], "monochrome dither expected");
            }
            let mean = sum / (w * h) as f64;
            assert!(max_abs <= lsb * 1.0001, "TPDF exceeded 1 LSB: {max_abs} > {lsb}");
            assert!(mean.abs() < lsb * 0.05, "TPDF mean biased: {mean}");
            assert!(max_abs > lsb * 0.8, "TPDF unexpectedly tiny: {max_abs}");
        }
    }

    #[test]
    fn premultiplied_alpha_hdr_and_nan_safety() {
        let (w, h) = (32, 32);
        let mut buf = vec![0.0_f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                if x < 8 {
                    // Transparent region with garbage RGB must stay zero.
                    buf[o] = 0.7;
                    buf[o + 1] = f32::NAN;
                    buf[o + 2] = f32::INFINITY;
                    buf[o + 3] = 0.0;
                } else if x < 16 {
                    // Semi-transparent premultiplied region.
                    let a = 0.5;
                    buf[o] = 0.6 * a;
                    buf[o + 1] = 0.4 * a;
                    buf[o + 2] = 0.2 * a;
                    buf[o + 3] = a;
                } else if x == 20 && y == 10 {
                    buf[o] = f32::NAN;
                    buf[o + 1] = f32::NEG_INFINITY;
                    buf[o + 2] = 2.5;
                    buf[o + 3] = 1.0;
                } else {
                    // HDR value > 1.0
                    buf[o] = 2.5;
                    buf[o + 1] = 1.8;
                    buf[o + 2] = 1.2;
                    buf[o + 3] = 1.0;
                }
            }
        }
        let p = Params::default();
        render(&mut buf, w, h, [0.0, 0.0], 1.0, 0.0, &p).unwrap();

        for (i, &v) in buf.iter().enumerate() {
            assert!(v.is_finite(), "non-finite output at index {i}: {v}");
        }
        for y in 0..h {
            for x in 0..8 {
                let o = (y * w + x) * 4;
                assert_eq!(&buf[o..o + 4], &[0.0, 0.0, 0.0, 0.0]);
            }
            for x in 8..16 {
                let o = (y * w + x) * 4;
                assert!((buf[o + 3] - 0.5).abs() < 1e-6);
            }
        }
        // HDR pixel far from borders must stay > 2.4.
        let hdr_px = &buf[(16 * w + 28) * 4..(16 * w + 28) * 4 + 4];
        assert!(hdr_px[0] > 2.4, "HDR highlight crushed: {:?}", hdr_px);
    }

    #[test]
    fn output_modes_diff_and_mask_behave_sensibly() {
        let (w, h) = (128, 64);
        let orig = make_banded_ramp_with_edge(w, h, 4.0);
        let mut mask_out = orig.clone();
        let mut diff_out = orig.clone();

        let p_mask = Params {
            threshold: 6.0,
            dither_strength: 0.0,
            output_mode: OutputMode::DebandMask,
            ..Params::default()
        };
        let p_diff = Params {
            threshold: 6.0,
            dither_strength: 0.0,
            output_mode: OutputMode::AmplifiedDiff,
            ..Params::default()
        };
        render(&mut mask_out, w, h, [0.0, 0.0], 1.0, 0.0, &p_mask).unwrap();
        render(&mut diff_out, w, h, [0.0, 0.0], 1.0, 0.0, &p_diff).unwrap();

        // Smooth banded interior should have high mask value.
        let m_band = mask_out[(16 * w + 64) * 4];
        assert!(m_band > 0.7, "expected high mask in banded region, got {m_band}");
        // Sharp edge right next to step should have low/zero mask value.
        let m_edge = mask_out[(52 * w + 63) * 4];
        assert!(m_edge < 0.05, "expected near-zero mask at sharp edge, got {m_edge}");
        // Amplified diff at unchanged sharp edge should equal neutral 0.5.
        let d_edge = diff_out[(52 * w + 63) * 4];
        assert!((d_edge - 0.5).abs() < 1e-4, "expected 0.5 diff at sharp edge, got {d_edge}");
    }

    #[test]
    fn handles_small_and_multithreaded_buffers() {
        // Tiny 1x1
        let mut one = vec![0.4_f32, 0.4, 0.4, 1.0];
        render(&mut one, 1, 1, [0.0, 0.0], 1.0, 0.0, &Params::default()).unwrap();
        assert!(one.iter().all(|v| v.is_finite()));

        // Larger than thread threshold (16_384 px)
        let mut big = make_banded_ramp_with_edge(256, 128, 4.0);
        render(&mut big, 256, 128, [12.0, -7.0], 0.5, 0.25, &Params::default()).unwrap();
        assert!(big.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn preserves_antialiased_edge_midpoint() {
        let (w, h) = (64, 64);
        let mut buf = vec![0.0_f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = if x < 31 {
                    0.05
                } else if x == 31 {
                    0.50
                } else {
                    0.95
                };
                let o = (y * w + x) * 4;
                buf[o] = v;
                buf[o + 1] = v;
                buf[o + 2] = v;
                buf[o + 3] = 1.0;
            }
        }
        let orig = buf.clone();
        let p = Params {
            threshold: 16.0,
            radius: 16.0,
            iterations: 3,
            dither_strength: 0.0,
            ..Params::default()
        };
        render(&mut buf, w, h, [0.0, 0.0], 1.0, 0.0, &p).unwrap();
        let o_mid = (32 * w + 31) * 4;
        assert!((buf[o_mid] - orig[o_mid]).abs() < 1e-6);
    }

    #[test]
    fn rejects_undersized_buffer() {
        let mut small = vec![0.0_f32; 12];
        assert!(render(&mut small, 4, 4, [0.0, 0.0], 1.0, 0.0, &Params::default()).is_err());
    }
}
