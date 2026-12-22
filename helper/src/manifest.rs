// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! EffectCraft API 2 manifest and flat parameter parsing for `mos.deband`.

use crate::engine::{self, DitherBits, OutputMode, Params};

pub const EFFECT_ID: &str = "mos.deband";

// Flat parameter indices (9 f64 slots total).
pub const I_THRESHOLD: usize = 0;
pub const I_RADIUS: usize = 1;
pub const I_ITERATIONS: usize = 2;
pub const I_EDGE_PRESERVE: usize = 3;
pub const I_DITHER_STRENGTH: usize = 4;
pub const I_DITHER_BITS: usize = 5;
pub const I_TEMPORAL_SEED: usize = 6;
pub const I_OUTPUT_MODE: usize = 7;
pub const I_MIX: usize = 8;

pub fn manifest() -> serde_json::Value {
    serde_json::json!({
        "api": 2,
        "id": EFFECT_ID,
        "name": "mos_去带",
        "category": "MOS 修复",
        "version": "1.0.0",
        "author": "MOSSLS",
        "description": "多迭代对称 4 抽头随机空间去色带（Deband）与 TPDF 抖动防断层插件，平滑消除 8-bit 梯度天空、深度图与压缩视频的色阶断层，同时保护文字与锐利边缘。",
        "params": [
            {
                "id": "threshold",
                "name": "阈值 (8-bit 色阶)",
                "type": "slider",
                "group": "去色带",
                "default": 4.0,
                "min": 0.0,
                "max": 64.0,
                "sliderMin": 0.0,
                "sliderMax": 24.0,
                "decimals": 2
            },
            {
                "id": "radius",
                "name": "采样半径 px",
                "type": "slider",
                "group": "去色带",
                "default": 16.0,
                "min": 0.0,
                "max": 128.0,
                "sliderMin": 0.0,
                "sliderMax": 64.0,
                "decimals": 1
            },
            {
                "id": "iterations",
                "name": "迭代次数",
                "type": "slider",
                "group": "去色带",
                "default": 2,
                "min": 1,
                "max": 4,
                "integer": true,
                "decimals": 0
            },
            {
                "id": "edge_preserve",
                "name": "边缘保护 %",
                "type": "slider",
                "group": "去色带",
                "default": 65.0,
                "min": 0.0,
                "max": 100.0,
                "decimals": 1
            },
            {
                "id": "dither_strength",
                "name": "抖动强度",
                "type": "slider",
                "group": "抖动防断层",
                "default": 1.0,
                "min": 0.0,
                "max": 4.0,
                "sliderMin": 0.0,
                "sliderMax": 2.0,
                "decimals": 2
            },
            {
                "id": "dither_bits",
                "name": "抖动位深",
                "type": "popup",
                "group": "抖动防断层",
                "options": ["8 位 (8-bit)", "10 位 (10-bit)", "12 位 (12-bit)"],
                "default": 0
            },
            {
                "id": "temporal_seed",
                "name": "随时间变化随机种子",
                "type": "checkbox",
                "group": "抖动防断层",
                "default": false
            },
            {
                "id": "output_mode",
                "name": "输出模式",
                "type": "popup",
                "group": "输出",
                "options": ["处理结果", "差异放大 (×16)", "去带遮罩"],
                "default": 0
            },
            {
                "id": "mix",
                "name": "总体混合 %",
                "type": "slider",
                "group": "输出",
                "default": 100.0,
                "min": 0.0,
                "max": 100.0,
                "decimals": 1
            }
        ]
    })
}

#[inline]
fn get_f(flat: &[f64], idx: usize, default: f64) -> f64 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

pub fn parse_params(
    flat: &[f64],
    _texts: &[String],
    _origin: [f64; 2],
    _layer_size: [f64; 2],
    _scale: f64,
) -> Params {
    Params {
        threshold: get_f(flat, I_THRESHOLD, 4.0).clamp(0.0, 64.0) as f32,
        radius: get_f(flat, I_RADIUS, 16.0).clamp(0.0, 128.0) as f32,
        iterations: get_f(flat, I_ITERATIONS, 2.0).round().clamp(1.0, 4.0) as u32,
        edge_preserve: (get_f(flat, I_EDGE_PRESERVE, 65.0) * 0.01).clamp(0.0, 1.0) as f32,
        dither_strength: get_f(flat, I_DITHER_STRENGTH, 1.0).clamp(0.0, 4.0) as f32,
        dither_bits: DitherBits::from_index(get_f(flat, I_DITHER_BITS, 0.0).round() as i32),
        temporal_seed: get_f(flat, I_TEMPORAL_SEED, 0.0) >= 0.5,
        output_mode: OutputMode::from_index(get_f(flat, I_OUTPUT_MODE, 0.0).round() as i32),
        mix: (get_f(flat, I_MIX, 100.0) * 0.01).clamp(0.0, 1.0) as f32,
    }
}

pub fn padding_from_flat(flat: &[f64], scale: f64) -> u32 {
    let params = parse_params(flat, &[], [0.0, 0.0], [0.0, 0.0], scale);
    engine::padding(&params, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_slider_and_popup_constraints_hold() {
        let m = manifest();
        assert_eq!(m["api"], 2);
        assert_eq!(m["id"], EFFECT_ID);
        let params = m["params"].as_array().unwrap();
        assert_eq!(params.len(), 9);
        for p in params {
            match p["type"].as_str().unwrap() {
                "slider" => {
                    let min = p["min"].as_f64().unwrap();
                    let max = p["max"].as_f64().unwrap();
                    let def = p["default"].as_f64().unwrap();
                    assert!(min <= def && def <= max, "bad default for {}", p["id"]);
                    if let (Some(smin), Some(smax)) =
                        (p.get("sliderMin").and_then(|v| v.as_f64()), p.get("sliderMax").and_then(|v| v.as_f64()))
                    {
                        assert!(smin <= smax, "bad slider range for {}", p["id"]);
                    }
                }
                "popup" => {
                    let opts = p["options"].as_array().unwrap();
                    let def = p["default"].as_i64().unwrap();
                    assert!(!opts.is_empty());
                    assert!(def >= 0 && (def as usize) < opts.len());
                }
                _ => {}
            }
        }
    }

    #[test]
    fn parse_params_falls_back_to_defaults_on_empty_or_nan() {
        let p = parse_params(&[], &[], [0.0, 0.0], [100.0, 100.0], 1.0);
        assert_eq!(p, Params::default());

        let p2 = parse_params(&[f64::NAN, -5.0, 9.0, 150.0], &[], [0.0, 0.0], [0.0, 0.0], 1.0);
        assert_eq!(p2.threshold, 4.0);
        assert_eq!(p2.radius, 0.0);
        assert_eq!(p2.iterations, 4);
        assert_eq!(p2.edge_preserve, 1.0);
    }
}
