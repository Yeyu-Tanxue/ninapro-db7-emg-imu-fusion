# 高阶目标 4：高密度表面肌电探索（CapgMyo DB-a）

本目录作为《健康与医学信息处理》期末大作业**高阶目标 4（CapgMyo DB-a，18 名受试者、8 类稳定手势、1,440 试次、8×16 阵列 128 路 1 kHz）**的核心代码提交，不改动仓库原有文件。

## 包含文件（5 个核心脚本，已去除注释与 docstring）

```text
advanced4_capgmyo/
├── experiment.py                        # 100 ms log-RMS 收缩 LDA 基线（128 / Pooled 32 / Sparse 32 / Sparse 8）与公用函数
├── capg_offsets.py                      # 2x2（4 种）与 4x4（16 种）采样偏移及块内平均对照
├── official_bench/
│   ├── capg_official.py                 # 1 ms 官方统一口径基准（[1,16,8] 无转置、全局 train-only z-score、奇偶切分、1/40/150 ms 投票）
│   └── capg_dense_rope_5m.py            # 同口径 5.002M DenseNet + 2D-RoPE 模型（强正则）
└── model_compare/
    └── audit_capg_leakage.py            # blake2b 试次/窗/帧查重、前 5 后 5 顺序切分与 32 次打乱标签负对照
```

## 主要结果（18 人）

- **100 ms `log-RMS` 收缩 LDA**（`[8, 16]` 转置网格）：`Full 128` **`99.08% ± 0.99%`**、`Pooled 32` `97.50% ± 2.27%`、`Sparse 32` `96.57% ± 3.63%`、`Sparse 8` `82.07% ± 7.57%`；泄漏审计零重复，前 5 后 5 顺序切分 `96.04%`，打乱试次标签负对照均值 `12.87%`。
- **1 ms 瞬时有符号帧基准**（`[1, 16, 8]` 无转置，`exp1_full`，1 / 40 / 150 ms）：
  - `LDA`（默认 SVD）：`17.10% / 22.11% / 24.22%`（交流肌电类别均值近零，`S01` 实测 `median|μ_c| = 0.0022`、标准差跨 47 倍，线性判别无法利用二阶能量）
  - `XGBoost`（100 树）：`72.57% / 92.81% / 95.45%`
  - `ConvNeXt`（55.7k）：`82.56% / 98.44% / 99.34%`
  - `RoFormer`（72.2k）：`83.63% / 98.67% / 99.55%`
  - `DenseRoPE5M`（5.002M，强正则）：`86.16% / 98.36% / 99.18%`

## 说明与限制

- 本 PR 仅保留 5 个核心脚本，未包含原始数据（Figshare `dba-s1..18.zip` 与 `capg_files.json`）、模型权重、结果表和 `model_compare/` 下的 6 个辅助依赖文件（`fit_capg_instantaneous.py`、`fit_rope.py`、`fit_xgb_followup.py`、`noise_ablation.py`、`fit_alternatives.py`、`prepare_inputs.py`）。`experiment.py` 与 `capg_offsets.py` 可直接运行；直接运行 `official_bench/` 与 `audit_capg_leakage.py` 需补齐上述依赖文件。
- `DenseRoPE5M` 相对 `ConvNeXt`/`RoFormer` 同时调整了分辨率、`BatchNorm2d`、参数量、正则化和 `bfloat16`，不能单因子归因。
