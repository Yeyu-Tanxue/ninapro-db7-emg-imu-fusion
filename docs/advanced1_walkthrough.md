# 高阶目标 1：多传感融合与可解释人工智能分析（Walkthrough）

本总结汇总了在 **NinaPro DB7 全部 22 名受试者（20 名健全人 S1–S20 + 2 名经桡骨截肢者 S21–S22）** 上完成的高阶目标 1 全部代码、验证与核心科学发现。

---

## 一、环境与代码变更总览

- **独立 GPU 环境**：在 F 盘新建 `F:\pytorch_env`（缓存与临时目录均在 `F:\pytorch_env_cache\`，不占 C 盘空间），安装 `torch 2.5.1+cu121`（验证 `CUDA=True`，RTX 3060 Laptop GPU）与 `shap 0.51.0`。
- **新增代码模块**：
  - [adv_common.py](../src/adv_common.py)：缓存加载、防泄漏重复划分、配对 Wilcoxon 符号秩检验 + Holm 多重比较校正。
  - [cache_features.py](../src/cache_features.py)：一次性预处理并缓存 22 人 4 模态特征（`EMG` 72 维、`ACC`/`GYRO`/`MAG` 各 144 维）及连续信号（EMG `float16` @ 2 kHz，IMU 降采样 @ 100 Hz）。
  - [modality_ablation.py](../src/modality_ablation.py)：子目标 1——11 种传感组合 × LDA/RF 消融与统计检验。
  - [fusion_compare.py](../src/fusion_compare.py)：子目标 2——传统融合策略 `F0`–`F5`（特征级与决策级，训练重复内部 `GroupKFold(4)` 严格防泄漏）。
  - [deep_fusion.py](../src/deep_fusion.py)：子目标 2——`F6` 门控双分支 1D-CNN（端到端原始波形输入 + 可解释门控权重 $g$ 导出）。
  - [xai_analysis.py](../src/xai_analysis.py)：子目标 3——分组置换重要性（22 人）+ TreeSHAP（代表健全人 + 全部截肢者）+ CNN 门控权重交叉验证。
  - [README.md](../README.md)：补充高阶目标 1 完整复现命令。

### 完整性与防泄漏验证
- **基线一致性检验**：基于缓存重跑 `F0_EarlyConcat`（22 人平均 **92.87%**）与基础任务 `task2_subject_results.csv`（**92.88%**）完全一致（最大单人误差仅 0.30%，来自随机森林列顺序抽样微小波动）。
- **防泄漏校验**：`fusion_compare.py` 与 `deep_fusion.py` 均通过 `assert` 断言，确保 OOF 概率、验证集权重与早停均严格限定在训练重复 `{1,3,4,6}` 内，测试重复 `{2,5}` 零参与。

---

## 二、子目标 1：不同传感模式对分类结果的影响

全部 22 名受试者、11 种传感组合的 **随机森林（RF）** 与 **LDA** 汇总结果（均值 ± 标准差，%）：

| 传感组合 | 特征维数 | RF 准确率 (%) | RF Macro-F1 (%) | LDA 准确率 (%) | LDA Macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| `EMG` | 72 | 86.06 ± 4.67 | 75.32 ± 6.34 | 80.16 ± 5.64 | 63.77 ± 6.88 |
| `ACC` | 144 | 87.80 ± 5.08 | 82.06 ± 7.82 | 86.52 ± 4.61 | 79.38 ± 6.12 |
| `GYRO` | 144 | 69.32 ± 6.58 | 41.94 ± 9.88 | 66.10 ± 5.35 | 38.89 ± 4.39 |
| `MAG` | 144 | 88.02 ± 5.49 | 83.67 ± 6.71 | 85.87 ± 4.65 | 82.04 ± 3.61 |
| `EMG+ACC` | 216 | 91.82 ± 4.43 | 88.39 ± 5.51 | 88.95 ± 4.12 | 82.78 ± 4.95 |
| `EMG+GYRO` | 216 | 88.55 ± 4.54 | 80.74 ± 6.28 | 85.04 ± 5.19 | 74.18 ± 6.15 |
| `EMG+MAG` | 216 | 92.42 ± 4.50 | 89.75 ± 5.27 | 89.81 ± 3.93 | 84.55 ± 3.61 |
| `ACC+GYRO` | 288 | 88.98 ± 4.45 | 83.36 ± 7.23 | 89.03 ± 4.31 | 83.62 ± 5.54 |
| **`EMG+ACC+GYRO`（去磁力计）** | 360 | **92.33 ± 4.02** | **88.99 ± 5.37** | **90.49 ± 4.02** | **85.70 ± 4.72** |
| **`EMG+IMU_all`（全模态）** | 504 | **92.87 ± 4.05** | **90.30 ± 4.96** | **91.87 ± 3.64** | **88.85 ± 3.40** |
| `EMG+IMU_dyn`（去 IMU 静态均值） | 396 | 92.90 ± 3.91 | 90.21 ± 4.95 | 91.24 ± 3.72 | 87.52 ± 3.29 |

**关键结论**：
1. **单模态排序**：`MAG` ≈ `ACC` > `EMG` >> `GYRO`。陀螺仪仅在动作起止瞬间产生角速度脉冲，稳态保持阶段接近零，因此单用 `GYRO` 的 Macro-F1 仅 41.94%。
2. **磁力计"捷径"与工程取舍**：`MAG` 单模态高达 88.02%（印证了其在固定实验室磁场环境下捕获手臂静态朝向的能力）；而去掉磁力计的 **`EMG+ACC+GYRO`** 已达 **92.33% / 88.99% F1**，仅比全模态低 0.54%，在真实户外/复杂电磁环境的假肢部署中更具鲁棒性。
3. **截肢者边际增益更大**：融合 IMU 相对单用 EMG，在健全人上提升约 +14.5% Macro-F1，而在截肢者上提升高达 **+19.1% Macro-F1**。

![传感模式消融对比](../results/advanced1/figures/ablation_bar_comparison.png)

![不同IMU子模态相对EMG的边际增益](../results/advanced1/figures/ablation_marginal_gain.png)

---

## 三、子目标 2：七种多传感融合策略对比（F0–F6）

| 融合方法 | 融合层次 | 全体 Acc (%) | 全体 Macro-F1 (%) | 健全人 F1 (n=20) | **截肢者 F1 (n=2)** | 健全人 vs F0 ($p_{\text{holm}}$) |
|---|---|---:|---:|---:|---:|---:|
| `F0_EarlyConcat`（基线） | 特征级直接拼接 | 92.87 ± 4.05 | 90.31 ± 4.94 | 91.48 ± 3.16 | 78.57 ± 4.53 | — |
| `F1_BlockNorm` | 模态块等权 + L2-LR | 91.90 ± 3.87 | 87.94 ± 4.62 | 88.95 ± 3.41 | 77.80 ± 1.18 | $1.1\times 10^{-5}$ |
| **`F2_LDAReduceConcat`** | **分模态监督 LDA 等维降维 + RF** | **93.11 ± 3.54** | **90.92 ± 3.76** | **91.68 ± 2.95** | **83.36 ± 2.28** | 0.55（截肢者 **+4.79%**） |
| `F3_SoftVoting` | 决策级等权软投票 | 91.05 ± 3.89 | 87.69 ± 5.43 | 88.96 ± 3.71 | 75.01 ± 1.79 | $1.1\times 10^{-5}$ |
| `F4_WeightedVoting` | 决策级 OOF 加权投票 | 91.18 ± 4.03 | 88.01 ± 5.40 | 89.29 ± 3.60 | 75.25 ± 2.99 | $1.1\times 10^{-5}$ |
| `F5_Stacking` | 决策级 OOF 堆叠元学习器 | 92.93 ± 4.09 | 90.32 ± 5.09 | 91.47 ± 3.51 | 78.79 ± 4.11 | 1.00 |
| `F6_GatedCNN` | 端到端门控双分支 1D-CNN | 92.09 ± 4.50 | 88.67 ± 5.61 | 89.74 ± 4.40 | 77.93 ± 6.29 | 0.0036 |

**核心发现**：
1. **最优融合方案——`F2_LDAReduceConcat`**：先对 EMG、ACC、GYRO、MAG 各自做监督 LDA 降维至统一维度，再拼接送入 RF。全体受试者 Macro-F1 提升至 **90.92%**（标准差由 4.94% 显著收窄至 **3.76%**），**在截肢者上更是从 78.57% 跃升至 83.36%（+4.79 百分点）**！原因在于分模态 LDA 有效压缩了高维 IMU 噪声并平衡了四模态维度，防止弱残肢 EMG 被淹没。同时推理延迟甚至低于 `F0`（特征维数由 504 降至 100）。
2. **为什么简单决策级投票（F3/F4）显著弱于特征级融合（$p < 10^{-4}$）**：单模态独立决策丢失了**跨模态交互信息**（例如相同腕部姿态下，靠 EMG 区分不同手指动作）；而 `F5_Stacking` 通过元学习器重新建模跨模态概率相关性，追平了 `F0`。
3. **端到端深度学习（`F6_GatedCNN`）的价值**：不依赖任何手工特征，且少用了 1 次训练重复（第 6 次留作早停验证），仍达到 **92.09%** 准确率（最高 S10 达 97.33%），单窗口 GPU 推理仅 **~0.18 ms**，并自带样本级可解释门控权重。

![七种多传感融合策略对比](../results/advanced1/figures/fusion_methods_comparison.png)

![融合策略性能与推理延迟权衡](../results/advanced1/figures/fusion_speed_accuracy_tradeoff.png)

---

## 四、子目标 3：三重可解释人工智能（XAI）交叉验证

我们同时采用 **分组置换重要性（全部 22 人）**、**TreeSHAP（代表健全人 + 全部截肢者）** 与 **门控双分支 CNN 自适应权重（全部 22 人）** 三种完全独立的方法，得到了高度一致的科学结论：

| XAI 方法 | 健全人（Intact）EMG 依赖度 | 截肢者（Amputee）EMG 依赖度 | 一致性结论 |
|---|---:|---:|---|
| **分组置换重要性（RF）** | Macro-F1 下降 **39.41%** | Macro-F1 下降 **45.78%** | 截肢者更依赖 EMG |
| **TreeSHAP 归因占比（RF）** | EMG **35.3%** / IMU 64.7% | EMG **40.4%** / IMU 59.6% | 截肢者更依赖 EMG |
| **门控 CNN 权重 $g$（深度学习）** | $g_{\text{EMG}} \approx \mathbf{0.31}$ / IMU 0.69 | $g_{\text{EMG}} \approx \mathbf{0.38}$ / IMU 0.62 | 截肢者更依赖 EMG |

**四大可解释亮点（非常适合写进实验报告与 PPT 讨论）**：
1. **反直觉但极具生理意义的发现**：三重 XAI 一致表明，**经桡骨截肢者比健全人更依赖 EMG（权重高出约 5–7 个百分点）**。这是因为截肢者缺乏真实的腕/手部远端运动，导致 IMU 运动学区分度下降，模型被迫更多依赖残肢肌肉的神经电信号。
2. **动作级自适应模态切换**：`xai_cnn_gate_analysis.png` 右图清晰显示，CNN 给 **Exercise 1 精细手指动作（G1–G17）** 分配了更高的 EMG 门控权重 $g$，而给 **Exercise 2 大幅度抓握/功能动作（G18–G40）** 分配了更高的 IMU 权重——完美契合人类运动生物力学。
3. **传感器物理位置发现（为传感器数量优化铺路）**：在 12 个 Delsys 传感器中，位于上臂肱二/三头肌的 **`S11`、`S12`** 单传感器置换下降最大（截肢者上达 6.6%–8.1%），因为前臂环绕电极 `S1`–`S8` 彼此间存在较强空间冗余，而上臂传感器在截肢者身上保持完整且提供了不可替代的肘/肩姿态信息。
4. **特征类型解剖**：`IMU_mean`（下降 ~33%）与 `IMU_rms`（~22–29%）远高于 `IMU_std`/`IMU_delta`，而 EMG 中 **`EMG_WL`（波形长度）** 与 **`EMG_SSC`（斜率符号变化）** 稳居 Top-20 关键特征前列。

![模态级置换重要性与TreeSHAP对比](../results/advanced1/figures/xai_shap_modality_share.png)

![门控CNN自适应模态权重](../results/advanced1/figures/xai_cnn_gate_analysis.png)

![12个传感器位置重要性](../results/advanced1/figures/xai_perm_sensor_positions.png)

![S1与S21的Top-20关键特征SHAP对比](../results/advanced1/figures/xai_shap_top20_features.png)

---

## 五、全部产出文件索引

- **表格**（[results/advanced1/tables/](../results/advanced1/tables)）：`ablation_results.csv`、`ablation_wilcoxon_stats.csv`、`fusion_results.csv`、`fusion_f6_cnn_results.csv`、`fusion_wilcoxon_stats.csv`、`xai_group_importance.csv`、`xai_shap_modality_share.csv`、`xai_shap_gesture_modality.csv`、`xai_shap_top30_S*.csv`、`xai_cnn_gate_weights.csv`
- **图表**（[results/advanced1/figures/](../results/advanced1/figures)）：共 12 张高清 PNG 图表，全部已人工逐张核查完毕，可直接插入实验报告与答辩 PPT。

