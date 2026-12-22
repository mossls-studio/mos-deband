# mos_去带 / mos_deband

EffectCraft 外部效果辅助程序（`mos.deband`，分类 `MOS 修复 / MOS Repair`）。

- 对应 AE 原插件概念：BCC+去带 (`BCC_DEBAND`)
- 状态：**`v1.0.0` 已实现并通过单元测试、协议测试及 `effectcraft-cli` 端到端渲染验证**
- 协议：EffectCraft Helper Protocol v1 / Plug-in API 2（单输入、`padding: false`、无回调）

## 实现特性

- **多迭代对称 4 抽头随机空间去色带（Deband）**：参考 libplacebo / gradfun 思路的原创纯 Rust 实现。
  - 每轮迭代 `k = 1..=iterations` 通过确定性空间哈希（可选 `temporal_seed` 混入图层时间）在 `[0, radius * k * scale]` 范围内采样第一象限偏移 `(dx, dy)`。
  - 双线性夹紧读取 4 个旋转对称邻点 `(x±dx, y±dy)`、`(x∓dy, y±dx)`，联合均值偏差、对偶中点偏差、局部 4 邻域梯度与 Alpha 边界差异判定，有效抹平 `1/255–16/255` 色阶断层的同时保持文字、细线与抗锯齿锐边清晰无光晕。
  - 多轮迭代按权重累加合并，降低单次随机采样残余噪点。
- **三角分布（TPDF）抖动防断层**：支持 `8-bit` / `10-bit` / `12-bit` 量化步长（单色 `u1 - u2` 零均值 1 LSB 抖动），防止下游 8/10-bit 导出重新出现色带。
- **预乘 Alpha 与 HDR 安全**：安全反预乘与 NaN/Inf 消毒；完全透明像素保持 `(0, 0, 0, 0)`；Alpha 通道原样保留避免边缘噪声；HDR RGB（`> 1.0`）不被截断。
- **双语本地化**：按 `mos-suite.json`（及 `MOS_LANG` / `MOS_NAMES_LANG` / `MOS_PARAMS_LANG` 环境变量）实时切换中/英文插件名、分类、分组、参数名与下拉选项。

## 参数说明（9 项）

| 分组 (zh / en) | 参数 ID | 类型 | 默认值 | 说明 |
|---|---|---|---|---|
| 去色带 / Deband | `threshold` | slider | `4.0` | 阈值（8-bit 色阶，范围 `0..64`，常用滑块 `0..24`） |
| 去色带 / Deband | `radius` | slider | `16.0` | 基础采样半径 px（`0..128`，按 `scale` 缩放） |
| 去色带 / Deband | `iterations` | slider (int) | `2` | 迭代次数（`1..4`） |
| 去色带 / Deband | `edge_preserve` | slider | `65.0` | 边缘保护 %（`0..100`） |
| 抖动防断层 / Dithering | `dither_strength` | slider | `1.0` | TPDF 抖动强度（LSB 倍数，`0..4`） |
| 抖动防断层 / Dithering | `dither_bits` | popup | `0` | 抖动位深：`8-bit` / `10-bit` / `12-bit` |
| 抖动防断层 / Dithering | `temporal_seed` | checkbox | `false` | 随图层时间改变确定性随机种子 |
| 输出 / Output | `output_mode` | popup | `0` | `处理结果` / `差异放大 (×16)`（0.5 中灰中心） / `去带遮罩` |
| 输出 / Output | `mix` | slider | `100.0` | 总体混合 %（`0..100`，`0` 为无损直通） |

## 目录结构

```text
mos_去带/
  helper/
    Cargo.toml        固定离线依赖与 Release 优化配置
    Cargo.lock        离线可复现依赖锁
    src/
      engine.rs       纯 Rust 去带与 TPDF 抖动核心引擎（无协议/JSON/I/O 依赖，含单元测试）
      manifest.rs     API 2 参数清单与 flat 参数解析
      lang.rs         多路径 mos-suite.json 本地化逻辑
      i18n.json       完整中/英翻译表
      main.rs         Helper Protocol v1 通信壳
  tools/
    test_helper.py    协议、本地化、定量去带/护边/TPDF 测试及 effectcraft-cli 端到端验证
  tests/              测试占位与本地输出目录（tests/out/ 不入库）
```

## 构建与验证

```bash
# 1. 运行 Rust 单元测试
cargo test --manifest-path helper/Cargo.toml --offline

# 2. 构建 Release 二进制并暂存到 dist/
cargo build --release --manifest-path helper/Cargo.toml --offline
mkdir -p dist
cp helper/target/release/effectcraft-helper-mos-deband dist/effectcraft-helper-mos-deband
chmod +x dist/effectcraft-helper-mos-deband

# 3. 运行协议 + 图像质量定量验证 + effectcraft-cli 端到端渲染测试
python3 tools/test_helper.py dist/effectcraft-helper-mos-deband
```

## 许可

Apache-2.0，见 `LICENSE`。
