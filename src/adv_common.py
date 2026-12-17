"""
高阶目标 1（多传感融合与可解释分析）公共工具模块。
提供：
1. 路径管理（results/advanced1/tables, results/advanced1/figures, data/features_cache, data/signals_cache）；
2. 缓存读取与按重复划分训练/测试集；
3. 配对 Wilcoxon 符号秩检验 + Holm 多重比较校正；
4. 统一 Matplotlib 中文与出版级样式配置。
"""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score

from config import (
    ALL_SUBJECTS,
    AMPUTEE_SUBJECTS,
    INTACT_SUBJECTS,
    PROJECT_ROOT,
    TEST_REPS,
    TRAIN_REPS,
)

# 缓存与输出目录
FEATURES_CACHE_DIR = PROJECT_ROOT / "data" / "features_cache"
SIGNALS_CACHE_DIR = PROJECT_ROOT / "data" / "signals_cache"
ADV1_DIR = PROJECT_ROOT / "results" / "advanced1"
ADV1_TABLES_DIR = ADV1_DIR / "tables"
ADV1_FIGURES_DIR = ADV1_DIR / "figures"

for _d in (FEATURES_CACHE_DIR, SIGNALS_CACHE_DIR, ADV1_TABLES_DIR, ADV1_FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def setup_plot_style() -> None:
    """统一中文字体与图表风格。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["figure.dpi"] = 150


def list_cached_subjects(cache_dir: Path = FEATURES_CACHE_DIR) -> List[int]:
    """列出已生成特征缓存的受试者编号。"""
    found = []
    for sid in ALL_SUBJECTS:
        if (cache_dir / f"S{sid}.npz").exists():
            found.append(sid)
    return found


def load_cached_features(subject_id: int, cache_dir: Path = FEATURES_CACHE_DIR) -> Dict[str, np.ndarray]:
    """加载单个受试者的特征缓存。"""
    path = cache_dir / f"S{subject_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"未找到特征缓存 {path}，请先运行 python src/cache_features.py")
    npz = np.load(path, allow_pickle=True)
    return {k: npz[k] for k in npz.files}


def load_cached_signals(subject_id: int, cache_dir: Path = SIGNALS_CACHE_DIR) -> Dict[str, np.ndarray]:
    """加载单个受试者的连续信号缓存（供门控双分支 CNN 使用）。"""
    path = cache_dir / f"S{subject_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"未找到信号缓存 {path}，请先运行 python src/cache_features.py --signals")
    npz = np.load(path, allow_pickle=True)
    return {k: npz[k] for k in npz.files}


def split_cached_by_rep(
    cached: Dict[str, np.ndarray],
    train_reps: Sequence[int] = TRAIN_REPS,
    test_reps: Sequence[int] = TEST_REPS,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """按重复编号划分训练/测试集，仅切分样本级数组。"""
    rep = cached["rep"]
    tr_mask = np.isin(rep, train_reps)
    te_mask = np.isin(rep, test_reps)

    sample_keys = [k for k in ("X_emg", "X_acc", "X_gyro", "X_mag", "y", "rep") if k in cached]
    tr = {k: cached[k][tr_mask] for k in sample_keys}
    te = {k: cached[k][te_mask] for k in sample_keys}
    return tr, te


def get_dynamic_imu_indices(n_axes: int = 36) -> np.ndarray:
    """
    单个 IMU 模态（acc/gyro/mag）特征布局为 [mean(36) | std(36) | rms(36) | delta(36)]，共 144 维。
    返回去掉静态 mean 后的动态特征索引 [36..143]（共 108 维），用于检验静态姿态捷径。
    """
    return np.arange(n_axes, n_axes * 4, dtype=np.int64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    """返回 (accuracy, macro_f1)。"""
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return acc, f1


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni 多重比较校正。"""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_wilcoxon_table(
    df: pd.DataFrame,
    group_col: str,
    baseline_name: str,
    value_col: str = "accuracy",
    subject_col: str = "subject_id",
    intact_only: bool = True,
) -> pd.DataFrame:
    """
    以 baseline_name 为基准，对其他组做配对 Wilcoxon 符号秩检验 + Holm 校正。
    默认仅在健全人（n=20）上做统计检验；截肢者 n=2 不做显著性检验。
    """
    work = df[df[subject_col].isin(INTACT_SUBJECTS)] if intact_only else df
    pivot = work.pivot(index=subject_col, columns=group_col, values=value_col)
    if baseline_name not in pivot.columns:
        return pd.DataFrame()

    base = pivot[baseline_name]
    rows = []
    for col in pivot.columns:
        if col == baseline_name:
            continue
        pair = pd.concat([base, pivot[col]], axis=1).dropna()
        diff = pair.iloc[:, 1].values - pair.iloc[:, 0].values
        if len(diff) < 3 or np.allclose(diff, 0.0):
            stat, pval = np.nan, 1.0
        else:
            stat, pval = wilcoxon(diff, alternative="two-sided")
        rows.append({
            "comparison": f"{col} vs {baseline_name}",
            "method": col,
            "baseline": baseline_name,
            "metric": value_col,
            "n_subjects": len(diff),
            "mean_diff_pct": float(np.mean(diff) * 100.0),
            "median_diff_pct": float(np.median(diff) * 100.0),
            "wilcoxon_stat": float(stat) if not np.isnan(stat) else np.nan,
            "p_raw": float(pval),
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm_bonferroni(out["p_raw"].values)
        out["sig_005"] = out["p_holm"] < 0.05
    return out


def subject_group_label(subject_id: int) -> str:
    return "Amputee" if subject_id in AMPUTEE_SUBJECTS else "Intact"
