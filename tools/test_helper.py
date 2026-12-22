#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 MOSSLS
"""Comprehensive verification suite for effectcraft-helper-mos-deband (mos.deband).

Usage:
    python3 tools/test_helper.py dist/effectcraft-helper-mos-deband
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

MAGIC = "@ec-helper "
EFFECT_ID = "mos.deband"
EC_CLI = Path("/run/media/koggua/43B58C294509EAD9/ruanjian/EffectCraft/effectcraft-cli")
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "tests" / "out"

# Flat parameter indices matching helper/src/manifest.rs.
I_THRESHOLD = 0
I_RADIUS = 1
I_ITERATIONS = 2
I_EDGE_PRESERVE = 3
I_DITHER_STRENGTH = 4
I_DITHER_BITS = 5
I_TEMPORAL_SEED = 6
I_OUTPUT_MODE = 7
I_MIX = 8


def default_flat() -> list[float]:
    return [4.0, 16.0, 2.0, 65.0, 1.0, 0.0, 0.0, 0.0, 100.0]


def write_png_rgba8(path: Path, width: int, height: int, pixels_f32: list[float]) -> None:
    """Write premultiplied RGBA f32 buffer as an 8-bit straight/clamped RGBA PNG."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type None
        row_off = y * width * 4
        for x in range(width):
            i = row_off + x * 4
            r, g, b, a = pixels_f32[i], pixels_f32[i + 1], pixels_f32[i + 2], pixels_f32[i + 3]
            a_c = max(0.0, min(1.0, a if math.isfinite(a) else 0.0))
            if a_c > 1e-6:
                sr = max(0.0, min(1.0, (r / a_c) if math.isfinite(r) else 0.0))
                sg = max(0.0, min(1.0, (g / a_c) if math.isfinite(g) else 0.0))
                sb = max(0.0, min(1.0, (b / a_c) if math.isfinite(b) else 0.0))
            else:
                sr = sg = sb = 0.0
            raw.extend((
                int(round(sr * 255.0)),
                int(round(sg * 255.0)),
                int(round(sb * 255.0)),
                int(round(a_c * 255.0)),
            ))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def read_png_info_and_pixels(path: Path) -> tuple[int, int, bytes]:
    """Minimal PNG validator/decoder returning (width, height, raw_rgb_or_rgba_bytes)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"invalid PNG header in {path}"
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        cdata = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    assert width > 0 and height > 0, f"invalid PNG dims {width}x{height}"
    bpp = {2: 3, 6: 4}.get(color_type)
    assert bit_depth == 8 and bpp is not None, f"unexpected PNG format bit_depth={bit_depth} color_type={color_type}"
    decomp = zlib.decompress(bytes(idat))
    stride = width * bpp
    out = bytearray(height * stride)
    src = 0
    for y in range(height):
        flt = decomp[src]
        src += 1
        row_out = y * stride
        prev_out = (y - 1) * stride
        for x in range(stride):
            val = decomp[src + x]
            a = out[row_out + x - bpp] if x >= bpp else 0
            b = out[prev_out + x] if y > 0 else 0
            c = out[prev_out + x - bpp] if (y > 0 and x >= bpp) else 0
            if flt == 0:
                recon = val
            elif flt == 1:
                recon = (val + a) & 0xFF
            elif flt == 2:
                recon = (val + b) & 0xFF
            elif flt == 3:
                recon = (val + ((a + b) >> 1)) & 0xFF
            elif flt == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon = (val + pr) & 0xFF
            else:
                raise AssertionError(f"unsupported PNG filter {flt}")
            out[row_out + x] = recon
        src += stride
    return width, height, bytes(out)


class HelperClient:
    def __init__(self, binary: Path, env_extra: dict[str, str] | None = None):
        env = os.environ.copy()
        for k in ("MOS_LANG", "MOS_NAMES_LANG", "MOS_PARAMS_LANG", "EFFECTCRAFT_HELPER_STATE_DIR", "EFFECTCRAFT_CONFIG_DIR"):
            env.pop(k, None)
        if env_extra:
            env.update(env_extra)
        self.tmpdir = tempfile.TemporaryDirectory(prefix="mos-deband-test-")
        self.frames_path = Path(self.tmpdir.name) / "frames.bin"
        self.frames_path.write_bytes(b"")
        self.proc = subprocess.Popen(
            [str(binary), "--effectcraft-helper"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

    def send_recv(self, obj: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            assert line, "helper closed stdout unexpectedly"
            if line.startswith(MAGIC):
                return json.loads(line[len(MAGIC):])

    def hello(self) -> dict:
        return self.send_recv({"op": "hello", "version": 1, "frames": str(self.frames_path)})

    def describe(self) -> dict:
        return self.send_recv({"op": "describe"})

    def ping(self) -> dict:
        return self.send_recv({"op": "ping"})

    def padding(self, flat: list[float], scale: float = 1.0, layer_size: list[float] | None = None) -> dict:
        return self.send_recv({
            "op": "padding",
            "effect": EFFECT_ID,
            "instance": 1,
            "time": 0.0,
            "scale": scale,
            "layer_size": layer_size or [256.0, 256.0],
            "flat": flat,
            "texts": [],
        })

    def render(
        self,
        pixels: list[float],
        width: int,
        height: int,
        flat: list[float],
        time_s: float = 0.0,
        scale: float = 1.0,
        origin: list[float] | None = None,
    ) -> list[float]:
        raw = struct.pack(f"<{len(pixels)}f", *pixels)
        with open(self.frames_path, "r+b") as f:
            f.seek(0)
            f.write(raw)
            f.truncate(len(raw))
        resp = self.send_recv({
            "op": "render",
            "effect": EFFECT_ID,
            "instance": 1,
            "time": time_s,
            "frame": {
                "offset": 0,
                "width": width,
                "height": height,
                "origin": origin or [0.0, 0.0],
                "scale": scale,
            },
            "layer_size": [width / scale, height / scale],
            "flat": flat,
            "texts": [],
            "frame_rate": 25.0,
            "frame_range": [0.0, 10.0],
        })
        assert resp.get("op") == "done", f"render failed: {resp}"
        out_raw = self.frames_path.read_bytes()
        assert len(out_raw) == len(raw), "frame size changed"
        return list(struct.unpack(f"<{len(pixels)}f", out_raw))

    def close(self) -> None:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except BrokenPipeError:
            pass
        rc = self.proc.wait(timeout=5)
        self.tmpdir.cleanup()
        assert rc == 0, f"helper exited with code {rc}"


def make_banded_test_image(width: int = 512, height: int = 320, step_8bit: float = 6.0) -> list[float]:
    """Top 2/3: stepped 8-bit banded horizontal sky gradient. Bottom 1/3: crisp high-contrast edges & text-like bars."""
    buf = [0.0] * (width * height * 4)
    q = step_8bit / 255.0
    split_y = height * 2 // 3
    for y in range(height):
        for x in range(width):
            i = (y * width + x) * 4
            if y < split_y:
                u = x / max(1, width - 1)
                r_raw = 0.08 + 0.30 * u
                g_raw = 0.16 + 0.38 * u
                b_raw = 0.30 + 0.46 * u
                buf[i] = math.floor(r_raw / q) * q
                buf[i + 1] = math.floor(g_raw / q) * q
                buf[i + 2] = math.floor(b_raw / q) * q
                buf[i + 3] = 1.0
            else:
                # High-contrast vertical edge + thin crisp bars mimicking text strokes.
                ly = y - split_y
                is_light = x >= width // 2
                if 20 <= ly <= 84 and (
                    (40 <= x < 50)
                    or (70 <= x < 160 and 30 <= ly < 40)
                    or (70 <= x < 80)
                    or (110 <= x < 120)
                    or (300 <= x < 420 and 24 <= ly < 78)
                ):
                    val = 0.96 if not is_light else 0.04
                else:
                    val = 0.06 if not is_light else 0.94
                buf[i] = val
                buf[i + 1] = val
                buf[i + 2] = val
                buf[i + 3] = 1.0
    return buf


def validate_manifest(m: dict, expected_name: str, expected_cat: str) -> list[dict]:
    assert m["api"] == 2
    assert m["id"] == EFFECT_ID
    assert m["name"] == expected_name, f"got name={m['name']!r}, expected {expected_name!r}"
    assert m["category"] == expected_cat, f"got category={m['category']!r}, expected {expected_cat!r}"
    assert m.get("description"), "missing description"
    params = m["params"]
    assert len(params) == 9, f"expected 9 params, got {len(params)}"
    seen_ids = set()
    for p in params:
        pid = p["id"]
        assert pid not in seen_ids, f"duplicate param id {pid}"
        seen_ids.add(pid)
        assert p.get("name"), f"missing name for {pid}"
        assert p.get("group"), f"missing group for {pid}"
        ptype = p["type"]
        if ptype == "slider":
            assert p["min"] <= p["default"] <= p["max"], f"default out of bounds for {pid}"
            if "sliderMin" in p and "sliderMax" in p:
                assert p["sliderMin"] <= p["sliderMax"], f"slider range inverted for {pid}"
        elif ptype == "popup":
            opts = p["options"]
            assert isinstance(opts, list) and len(opts) >= 2
            assert isinstance(p["default"], int) and 0 <= p["default"] < len(opts)
        elif ptype == "checkbox":
            assert isinstance(p["default"], bool)
        else:
            raise AssertionError(f"unexpected param type {ptype} for {pid}")
    return params


def test_localization(binary: Path) -> None:
    print("[1/5] Testing hello/describe localization (zh, en, overrides, mos-suite.json)...")
    c_zh = HelperClient(binary, {"MOS_LANG": "zh"})
    try:
        h_zh = c_zh.hello()
        assert h_zh["op"] == "hello" and h_zh["version"] == 1 and h_zh["name"] == "mos_去带"
        d_zh = c_zh.describe()
        assert d_zh["op"] == "effects" and d_zh["errors"] == []
        eff_zh = d_zh["effects"][0]
        assert eff_zh["padding"] is False, "padding must be false"
        p_zh = validate_manifest(eff_zh["manifest"], "mos_去带", "MOS 修复")
        assert c_zh.ping()["op"] == "pong"
        assert c_zh.padding(default_flat())["pixels"] == 0
    finally:
        c_zh.close()

    c_en = HelperClient(binary, {"MOS_LANG": "en"})
    try:
        h_en = c_en.hello()
        assert h_en["op"] == "hello" and h_en["name"] == "mos_deband"
        eff_en = c_en.describe()["effects"][0]
        assert eff_en["padding"] is False
        p_en = validate_manifest(eff_en["manifest"], "mos_deband", "MOS Repair")
    finally:
        c_en.close()

    # Cross-check zh & en structure matches exactly.
    for a, b in zip(p_zh, p_en):
        assert a["id"] == b["id"] and a["type"] == b["type"]
        if a["type"] == "popup":
            assert len(a["options"]) == len(b["options"]), f"popup length mismatch on {a['id']}"

    # Verify mos-suite.json via EFFECTCRAFT_HELPER_STATE_DIR.
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "mos-suite.json").write_text(json.dumps({
            "schema": 2,
            "namesResolved": "en",
            "paramsResolved": "zh",
        }))
        c_mix = HelperClient(binary, {"EFFECTCRAFT_HELPER_STATE_DIR": td})
        try:
            assert c_mix.hello()["name"] == "mos_deband"
            m = c_mix.describe()["effects"][0]["manifest"]
            assert m["name"] == "mos_deband" and m["category"] == "MOS Repair"
            assert m["params"][0]["name"] == "阈值 (8-bit 色阶)"
        finally:
            c_mix.close()
    print("  OK: zh/en manifests, popup lengths, padding=false, mos-suite.json verified.")


def region_horiz_laplacian_var(buf: list[float], w: int, x0: int, x1: int, y0: int, y1: int) -> float:
    vals = []
    for y in range(y0, y1):
        for x in range(x0 + 1, x1 - 1):
            c = buf[(y * w + x) * 4 + 2]
            l = buf[(y * w + x - 1) * 4 + 2]
            r = buf[(y * w + x + 1) * 4 + 2]
            vals.append(l - 2.0 * c + r)
    mean = sum(vals) / len(vals)
    return sum((v - mean) ** 2 for v in vals) / len(vals)


def region_blue_rmse(buf: list[float], w: int, x0: int, x1: int, y0: int, y1: int, step_8bit: float) -> float:
    q = step_8bit / 255.0
    sq = 0.0
    n = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            u = x / max(1, w - 1)
            ideal = (0.30 + 0.46 * u) - 0.5 * q
            d = buf[(y * w + x) * 4 + 2] - ideal
            sq += d * d
            n += 1
    return math.sqrt(sq / max(1, n))


def max_col_step_discontinuity(buf: list[float], w: int, x0: int, x1: int, y0: int, y1: int) -> float:
    col_means = []
    rows = y1 - y0
    for x in range(x0, x1):
        col_means.append(sum(buf[(y * w + x) * 4 + 2] for y in range(y0, y1)) / rows)
    return max(abs(col_means[i] - col_means[i - 1]) for i in range(1, len(col_means)))


def test_algorithm_and_visuals(binary: Path) -> Path:
    print("[2/5] Testing debanding math, edge preservation, TPDF dither, modes, alpha/HDR/NaN...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w, h = 512, 320
    inp = make_banded_test_image(w, h, step_8bit=6.0)
    inp_png = OUT_DIR / "input_banded.png"
    write_png_rgba8(inp_png, w, h, inp)

    client = HelperClient(binary)
    try:
        client.hello()

        # Unknown effect yields error without killing helper.
        err = client.send_recv({
            "op": "render", "effect": "mos.doesnotexist", "instance": 1, "time": 0.0,
            "frame": {"offset": 0, "width": 4, "height": 4, "origin": [0, 0], "scale": 1.0},
            "layer_size": [4.0, 4.0], "flat": [], "texts": [],
        })
        assert err["op"] == "error"
        assert client.ping()["op"] == "pong"

        # 1) mix=0 exact identity (compare against f32 round-tripped input).
        inp_f32 = list(struct.unpack(f"<{len(inp)}f", struct.pack(f"<{len(inp)}f", *inp)))
        p_id = default_flat()
        p_id[I_MIX] = 0.0
        out_id = client.render(inp, w, h, p_id)
        assert out_id == inp_f32, "mix=0 must be exact identity"

        # 2) Debanding without dither for clean quantitative gradient/edge metrics.
        p_deb = default_flat()
        p_deb[I_THRESHOLD] = 8.0
        p_deb[I_RADIUS] = 24.0
        p_deb[I_ITERATIONS] = 3.0
        p_deb[I_EDGE_PRESERVE] = 65.0
        p_deb[I_DITHER_STRENGTH] = 0.0
        out_deb = client.render(inp, w, h, p_deb)
        assert all(math.isfinite(v) for v in out_deb), "non-finite values in output"

        split_y = h * 2 // 3
        lap_before = region_horiz_laplacian_var(inp, w, 32, w - 32, 16, split_y - 16)
        lap_after = region_horiz_laplacian_var(out_deb, w, 32, w - 32, 16, split_y - 16)
        step_before = max_col_step_discontinuity(inp, w, 32, w - 32, 16, split_y - 16)
        step_after = max_col_step_discontinuity(out_deb, w, 32, w - 32, 16, split_y - 16)
        rmse_before = region_blue_rmse(inp, w, 32, w - 32, 16, split_y - 16, 6.0)
        rmse_after = region_blue_rmse(out_deb, w, 32, w - 32, 16, split_y - 16, 6.0)
        print(
            f"  Horiz Laplacian var: {lap_before:.3e} -> {lap_after:.3e} ({(1 - lap_after / lap_before) * 100:.1f}% drop)"
        )
        print(
            f"  Max band step jump:  {step_before:.4f} -> {step_after:.4f} ({(1 - step_after / step_before) * 100:.1f}% drop)"
        )
        print(
            f"  Continuous RMSE:     {rmse_before:.5f} -> {rmse_after:.5f} ({(1 - rmse_after / rmse_before) * 100:.1f}% drop)"
        )
        assert lap_after < lap_before * 0.70, "Horiz Laplacian variance did not drop enough"
        assert step_after < step_before * 0.20, "Band step discontinuity did not drop enough"
        assert rmse_after < rmse_before * 0.40, "Ramp RMSE did not drop enough"

        # Sharp edge preservation in bottom third.
        y_edge = split_y + 50
        left_px = out_deb[(y_edge * w + w // 2 - 1) * 4]
        right_px = out_deb[(y_edge * w + w // 2) * 4]
        orig_contrast = inp[(y_edge * w + w // 2) * 4] - inp[(y_edge * w + w // 2 - 1) * 4]
        out_contrast = right_px - left_px
        assert abs(out_contrast - orig_contrast) < 1e-4, f"edge degraded: {orig_contrast} -> {out_contrast}"
        # Thin bar edge (x=39 -> 40 at ly=45).
        y_bar = split_y + 45
        bar_out = out_deb[(y_bar * w + 39) * 4]
        bar_in = out_deb[(y_bar * w + 40) * 4]
        assert abs(bar_out - 0.06) < 1e-4 and abs(bar_in - 0.96) < 1e-4, "thin stroke blurred"

        # 3) Visual outputs (with TPDF dither enabled for result, plus Diff x16 and Deband Mask).
        p_vis = list(p_deb)
        p_vis[I_DITHER_STRENGTH] = 1.0
        p_vis[I_DITHER_BITS] = 0.0
        out_vis = client.render(inp, w, h, p_vis)
        write_png_rgba8(OUT_DIR / "deband_result.png", w, h, out_vis)

        p_diff = list(p_vis)
        p_diff[I_OUTPUT_MODE] = 1.0
        out_diff = client.render(inp, w, h, p_diff)
        write_png_rgba8(OUT_DIR / "deband_diff_x16.png", w, h, out_diff)
        # Sharp edge in diff mode (without dither) is exact 0.5.
        p_diff_nd = list(p_deb)
        p_diff_nd[I_OUTPUT_MODE] = 1.0
        out_diff_nd = client.render(inp, w, h, p_diff_nd)
        assert abs(out_diff_nd[(y_edge * w + w // 2 - 1) * 4] - 0.5) < 1e-4

        p_mask = list(p_deb)
        p_mask[I_OUTPUT_MODE] = 2.0
        out_mask = client.render(inp, w, h, p_mask)
        write_png_rgba8(OUT_DIR / "deband_mask.png", w, h, out_mask)
        assert out_mask[(80 * w + 200) * 4] > 0.7, "expected active mask in banded gradient"
        assert out_mask[(y_edge * w + w // 2 - 1) * 4] < 0.05, "expected zero mask at sharp edge"

        # 5) Temporal seed determinism (use valid 64x64 slice of image).
        small64 = inp[:64 * 64 * 4]
        p_static = list(p_vis)
        p_static[I_TEMPORAL_SEED] = 0.0
        s0 = client.render(small64, 64, 64, p_static, time_s=0.0)
        s1 = client.render(small64, 64, 64, p_static, time_s=2.5)
        assert s0 == s1, "static seed must match across times"
        p_temp = list(p_vis)
        p_temp[I_TEMPORAL_SEED] = 1.0
        t0 = client.render(small64, 64, 64, p_temp, time_s=0.0)
        t1 = client.render(small64, 64, 64, p_temp, time_s=0.04)
        assert t0 != t1, "temporal seed must vary with time"

        # 5) TPDF bit depth amplitudes (8, 10, 12 bit).
        flat_buf = [0.5, 0.5, 0.5, 1.0] * (128 * 128)
        for idx, lsb in ((0.0, 1.0 / 255.0), (1.0, 1.0 / 1023.0), (2.0, 1.0 / 4095.0)):
            pd = default_flat()
            pd[I_THRESHOLD] = 0.0
            pd[I_DITHER_STRENGTH] = 1.0
            pd[I_DITHER_BITS] = idx
            od = client.render(flat_buf, 128, 128, pd)
            max_abs = max(abs(od[i * 4] - 0.5) for i in range(128 * 128))
            mean_d = sum(od[i * 4] - 0.5 for i in range(128 * 128)) / (128 * 128)
            assert max_abs <= lsb * 1.001 and max_abs > lsb * 0.75, f"bad TPDF amp {max_abs} for lsb {lsb}"
            assert abs(mean_d) < lsb * 0.05

        # 6) Premul alpha + HDR + NaN/Inf safety.
        sw, sh = 32, 16
        dirty = [0.0] * (sw * sh * 4)
        for y in range(sh):
            for x in range(sw):
                o = (y * sw + x) * 4
                if x < 8:
                    dirty[o:o + 4] = [0.5, float("nan"), float("inf"), 0.0]
                elif x < 16:
                    dirty[o:o + 4] = [0.3, 0.2, 0.1, 0.5]
                else:
                    dirty[o:o + 4] = [2.2, 1.5, 0.9, 1.0]
        dirty[20 * 4] = float("nan")
        dirty_out = client.render(dirty, sw, sh, default_flat())
        assert all(math.isfinite(v) for v in dirty_out), "NaN/Inf leaked"
        assert dirty_out[0:4] == [0.0, 0.0, 0.0, 0.0], "transparent pixel modified"
        assert abs(dirty_out[10 * 4 + 3] - 0.5) < 1e-6, "semi-transparent alpha altered"
        assert dirty_out[(8 * sw + 28) * 4] > 2.1, "HDR value lost"

        # 7) 1080p performance sanity check.
        print("[3/5] Benchmarking 1920x1080 render...")
        bw, bh = 1920, 1080
        big = [0.25, 0.35, 0.55, 1.0] * (bw * bh)
        t_start = time.perf_counter()
        big_out = client.render(big, bw, bh, default_flat())
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        assert len(big_out) == bw * bh * 4 and math.isfinite(big_out[0])
        print(f"  OK: 1920x1080 default (2 iter + TPDF) roundtrip incl. disk I/O = {elapsed_ms:.1f} ms")
    finally:
        client.close()

    return inp_png


def test_effectcraft_e2e(binary: Path, inp_png: Path) -> None:
    print("[4/5] Running real effectcraft-cli end-to-end render...")
    if not EC_CLI.is_file():
        raise AssertionError(f"effectcraft-cli not found at {EC_CLI}")

    env = os.environ.copy()
    env["EFFECTCRAFT_HELPERS"] = "1"
    env["EFFECTCRAFT_HELPER_PATH"] = str(binary.resolve())
    env["MOS_LANG"] = "en"

    out_png = OUT_DIR / "ec_e2e_deband.png"
    base_png = OUT_DIR / "ec_e2e_base.png"
    with tempfile.TemporaryDirectory(prefix="mos-deband-ec-") as td:
        proj_base = Path(td) / "base.ecproj"
        proj_fx = Path(td) / "fx.ecproj"

        # Step A: Import the banded PNG as a new comp, save baseline project, render baseline.
        cmds_base = [
            {"command": "file.import", "params": {"paths": [str(inp_png)], "newComp": True}},
        ]
        r_base = subprocess.run(
            [str(EC_CLI), "--empty", "run", "--commands", "-", "--save-as", str(proj_base), "--json"],
            input=json.dumps(cmds_base),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert r_base.returncode == 0, f"effectcraft-cli base setup failed:\nstdout={r_base.stdout}\nstderr={r_base.stderr}"

        r_rf_base = subprocess.run(
            [str(EC_CLI), "--project", str(proj_base), "render-frame", "--time", "0", "--out", str(base_png)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert r_rf_base.returncode == 0, f"baseline render-frame failed:\n{r_rf_base.stderr}"

        # Step B: Apply mos.deband, list props to confirm helper registration, save & render-frame.
        cmds_fx = [
            {"command": "effect.helpers.list", "params": {}},
            {"command": "layer.select", "params": {"layers": ["#1"]}},
            {"command": "effect.apply", "params": {"effect": EFFECT_ID}},
            {"command": "effect.plugins.list", "params": {}},
        ]
        r_fx = subprocess.run(
            [str(EC_CLI), "--project", str(proj_base), "run", "--commands", "-", "--save-as", str(proj_fx), "--json"],
            input=json.dumps(cmds_fx),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert r_fx.returncode == 0, f"effectcraft-cli apply failed:\nstdout={r_fx.stdout}\nstderr={r_fx.stderr}"
        assert EFFECT_ID in r_fx.stdout, f"expected {EFFECT_ID} in helper/plugin output:\n{r_fx.stdout}"

        r_rf = subprocess.run(
            [str(EC_CLI), "--project", str(proj_fx), "render-frame", "--time", "0", "--out", str(out_png)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert r_rf.returncode == 0, f"effectcraft-cli render-frame failed:\nstdout={r_rf.stdout}\nstderr={r_rf.stderr}"

    # Validate output PNG and verify EffectCraft actually rendered mos.deband pixels.
    assert out_png.is_file() and out_png.stat().st_size > 1000, f"missing or tiny E2E PNG: {out_png}"
    bw, bh, b_px = read_png_info_and_pixels(base_png)
    ow, oh, o_px = read_png_info_and_pixels(out_png)
    assert (bw, bh) == (ow, oh) and len(b_px) == len(o_px)
    changed = sum(1 for a, b in zip(b_px, o_px) if a != b)
    assert changed > 1000, f"E2E render barely changed relative to baseline ({changed} bytes)"
    print(f"  OK: effectcraft-cli rendered {ow}x{oh} PNG ({out_png.stat().st_size} bytes), {changed} channel bytes modified.")


def test_output_files() -> None:
    print("[5/5] Checking generated sample PNGs in tests/out/...")
    for name in ("input_banded.png", "deband_result.png", "deband_diff_x16.png", "deband_mask.png", "ec_e2e_deband.png"):
        p = OUT_DIR / name
        assert p.is_file() and p.stat().st_size > 0, f"missing sample output {p}"
        w, h, _ = read_png_info_and_pixels(p)
        print(f"  {name}: {w}x{h} ({p.stat().st_size} bytes)")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path-to-helper-binary>", file=sys.stderr)
        return 2
    binary = Path(sys.argv[1]).resolve()
    if not binary.is_file():
        print(f"Binary not found: {binary}", file=sys.stderr)
        return 2
    test_localization(binary)
    inp_png = test_algorithm_and_visuals(binary)
    test_effectcraft_e2e(binary, inp_png)
    test_output_files()
    print("ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
