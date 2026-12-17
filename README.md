# 课题1：基于 NinaPro DB7 的肌电（sEMG）与 IMU 信号处理

本项目对应《健康与医学信息处理》期末大作业**课题 1（基础任务）**，使用 Python 实现：
1. **任务 1（数据可视化与范式对齐）**：原始 sEMG/IMU 波形、实验范式标签对齐、`stimulus` vs `restimulus` 对比、Welch 功率谱、通道激活热力图。
2. **任务 2（全体受试者动作分类）**：基于标准 NinaPro 划分协议（第 1、3、4、6 次重复训练，第 2、5 次测试），提取时域特征，对比 **仅 EMG / 仅 IMU / EMG+IMU** 三种模态及 **LDA / SVM / 随机森林** 分类器。
3. **任务 3（健全人 vs 截肢者对比）**：对比健全人（S1–S20）与经桡骨截肢者（S21–S22）在分类准确率、模态增益、不同动作类别、信号信噪比（SNR）与特征空间（PCA/t-SNE）上的差异。

---

## 一、环境准备

建议使用 Python 3.9–3.11（或 Conda 虚拟环境）：

```bash
# 创建并激活虚拟环境（可选）
conda create -n emg python=3.10 -y
conda activate emg

# 安装依赖
pip install -r requirements.txt
```

---

## 二、NinaPro DB7 数据下载与存放

1. 打开 NinaPro 官网：https://ninapro.hevs.ch/instructions/DB7.html
2. 注册账号并下载 **DB7** 全部 22 名受试者的压缩包（S1–S20 为健全人，S21–S22 为经桡骨截肢者）。
3. 将解压后的 `.mat` 文件放到 `data/DB7/` 目录下（支持平铺或按子文件夹存放，代码会自动递归查找 `S{id}_E{1,2}_A1.mat`）：

```text
期末作业/
├── data/
│   └── DB7/
│       ├── S1_E1_A1.mat
│       ├── S1_E2_A1.mat
│       ├── ...
│       ├── S22_E1_A1.mat
│       └── S22_E2_A1.mat
├── src/
├── results/
│   ├── figures/
│   └── tables/
├── requirements.txt
└── README.md
```

---

## 三、运行步骤

> 提示：如果数据还没下载完，所有脚本都支持加 `--demo` 参数，用内置模拟数据先跑通全流程！

### 0. 检查数据文件结构（下载完第 1 个受试者后建议先运行）
```bash
python src/inspect_data.py --file data/DB7/S1_E1_A1.mat
```

### 1. 任务 1：代表受试者可视化与范式对齐
```bash
# 使用真实数据（默认画 S1 健全人，可指定 --subject 21 画截肢者）
python src/visualize.py --subject 1
python src/visualize.py --subject 21

# 暂未下载数据时用模拟数据试跑
python src/visualize.py --demo
```
输出图片保存至 `results/figures/task1_S{id}_*.png`。

### 2. 任务 2：全体受试者分类评估
```bash
# 先单跑 1 个受试者测试速度（例如 S1）
python src/train_eval.py --subjects 1

# 跑完所有已下载的受试者（默认 S1–S22）
python src/train_eval.py

# 不含休息类（仅 40 个动作类）
python src/train_eval.py --exclude-rest

# 暂未下载数据时用模拟数据试跑
python src/train_eval.py --demo
```
输出表格保存至 `results/tables/task2_*.csv`，汇总图表保存至 `results/figures/task2_*.png`。

### 3. 任务 3：健全人 vs 截肢者对比分析
（需先完成任务 2，或直接加 `--demo` 试跑）
```bash
python src/compare_groups.py

# 暂未下载数据时用模拟数据试跑
python src/compare_groups.py --demo
```
输出图表与汇总表保存至 `results/figures/task3_*.png` 与 `results/tables/task3_*.csv`。

---

## 四、目录说明

| 文件 | 功能 |
|---|---|
| `src/config.py` | 路径、采样率、滑窗参数、受试者分组、训练/测试划分配置 |
| `src/inspect_data.py` | 检查 `.mat` 文件的变量名、维度、标签范围 |
| `src/load_data.py` | 读取 DB7 数据、合并 E1/E2、生成模拟测试数据 |
| `src/preprocess.py` | EMG 带通+陷波滤波、IMU 低通滤波、训练集 z-score 标准化 |
| `src/features.py` | 滑动窗口切分、EMG 时域特征（MAV/RMS/WL/ZC/SSC/VAR）与 IMU 统计特征 |
| `src/visualize.py` | 任务 1：原始信号与实验范式可视化 |
| `src/train_eval.py` | 任务 2：多模态 × 多分类器全受试者训练与评估 |
| `src/compare_groups.py` | 任务 3：健全人与截肢者多维度对比分析 |
| `src/cache_features.py` | 高阶目标 1：一次性缓存 22 人 4 模态特征与连续信号 |
| `src/modality_ablation.py` | 高阶目标 1（子目标 1）：11 种传感模态组合消融与统计检验 |
| `src/fusion_compare.py` | 高阶目标 1（子目标 2）：F0–F5 特征级/决策级多策略融合对比 |
| `src/deep_fusion.py` | 高阶目标 1（子目标 2）：F6 门控双分支 1D-CNN 融合与门控权重导出 |
| `src/xai_analysis.py` | 高阶目标 1（子目标 3）：分组置换重要性 + TreeSHAP + CNN 门控可解释分析 |

---

## 五、高阶目标 1：多传感融合与可解释分析运行命令

> 推荐使用包含 PyTorch (CUDA) 与 SHAP 的独立环境 `F:\pytorch_env\python.exe`：

```bash
# 1. 一次性缓存全部 22 名受试者的 4 模态特征与连续信号
F:\pytorch_env\python.exe src/cache_features.py --all --signals

# 2. 子目标 1：11 种传感模式消融 + 配对 Wilcoxon 检验
F:\pytorch_env\python.exe src/modality_ablation.py --resume

# 3. 子目标 2：传统融合策略 F0–F5 + 门控双分支 CNN (F6)
F:\pytorch_env\python.exe src/fusion_compare.py --resume --check-baseline
F:\pytorch_env\python.exe src/deep_fusion.py --resume

# 4. 子目标 3：分组置换重要性 + TreeSHAP + CNN 门控权重交叉验证
F:\pytorch_env\python.exe src/xai_analysis.py --all
```

结果输出至 `results/advanced1/tables/` 与 `results/advanced1/figures/`。
