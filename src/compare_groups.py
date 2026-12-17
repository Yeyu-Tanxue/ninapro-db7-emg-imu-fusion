"""
任务 3：健全人（S1-S20）与经桡骨截肢者（S21-S22）多维度对比分析。
包含：
1. 分类准确率与模态融合增益对比（箱线图 + 散点，因截肢者仅 2 人做描述性比较）；
2. 分动作类别的准确率差异对比（找出截肢者性能下降最显著的动作）；
3. 信号层面对比：动作段 vs 休息段信噪比（SNR）与 12 通道激活热力图；
4. 特征空间对比：代表健全人 vs 截肢者的 PCA / t-SNE 二维投影。

用法：
    python src/compare_groups.py         # 基于任务 2 输出的 CSV 与真实数据运行
    python src/compare_groups.py --demo  # 基于 --demo 模式生成的结果运行
"""

import argparse
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from config import AMPUTEE_SUBJECTS, FIGURES_DIR, INTACT_SUBJECTS, RANDOM_STATE, TABLES_DIR
from features import build_window_dataset
from load_data import generate_demo_subject, list_available_subjects, load_subject_data
from preprocess import preprocess_emg, preprocess_imu
from visualize import setup_matplotlib


def plot_group_accuracy(df: pd.DataFrame, best_clf: str, suffix: str = "") -> None:
    """图 1：健全人 vs 截肢者在 EMG / IMU / EMG+IMU 三种模态下的准确率与宏平均 F1 分布。"""
    sub = df[df["classifier"] == best_clf]
    modalities = ["EMG", "IMU", "EMG+IMU"]
    metrics = [("accuracy", "总体分类准确率 (%)"), ("macro_f1", "宏平均 F1 (%)")]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    positions_intact = np.arange(len(modalities)) - 0.18
    positions_amp = np.arange(len(modalities)) + 0.18

    for ax, (metric_col, ylabel) in zip(axes, metrics):
        intact_data = [sub[(sub["group"] == "Intact") & (sub["modality"] == m)][metric_col].values * 100 for m in modalities]
        amp_data = [sub[(sub["group"] == "Amputee") & (sub["modality"] == m)][metric_col].values * 100 for m in modalities]

        bp = ax.boxplot(intact_data, positions=positions_intact, widths=0.28, patch_artist=True)
        for box in bp["boxes"]:
            box.set(facecolor="lightblue", alpha=0.7)

        for i, vals in enumerate(intact_data):
            if len(vals) > 0:
                ax.scatter(np.full_like(vals, positions_intact[i]), vals, color="steelblue", s=24, alpha=0.8, label="健全人 (Intact)" if i == 0 else None)
        for i, vals in enumerate(amp_data):
            if len(vals) > 0:
                ax.scatter(np.full_like(vals, positions_amp[i]), vals, color="crimson", marker="D", s=55, zorder=5, label="截肢者 (Amputee, n=2)" if i == 0 else None)

        ax.set_xticks(range(len(modalities)))
        ax.set_xticklabels(modalities)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 105)
        ax.set_title(f"{ylabel.replace(' (%)', '')}对比 ({best_clf})")
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("健全人 (S1–S20) vs 经桡骨截肢者 (S21–S22) 分类性能对比", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"task3_group_accuracy{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def plot_per_gesture_diff(df_cls: pd.DataFrame, best_clf: str, suffix: str = "") -> None:
    """图 2：分动作类别的健全人 vs 截肢者准确率差异（EMG+IMU）。"""
    sub = df_cls[(df_cls["classifier"] == best_clf) & (df_cls["modality"] == "EMG+IMU")]
    sub = sub[sub["gesture"] > 0]  # 聚焦非休息动作
    if sub.empty:
        return

    grp = sub.groupby(["gesture", "group"])["accuracy"].mean().unstack()
    if "Intact" not in grp.columns or "Amputee" not in grp.columns:
        print("[提示] 缺少健全人或截肢者分组数据，跳过分动作差异图。")
        return

    grp["diff"] = (grp["Intact"] - grp["Amputee"]) * 100
    grp = grp.sort_values("diff", ascending=False)

    fig, ax = plt.subplots(figsize=(max(9, len(grp) * 0.35), 5))
    x = np.arange(len(grp))
    ax.bar(x - 0.18, grp["Intact"].values * 100, width=0.36, color="steelblue", label="健全人均值")
    ax.bar(x + 0.18, grp["Amputee"].values * 100, width=0.36, color="salmon", label="截肢者均值")
    ax.set_xticks(x)
    ax.set_xticklabels([f"G{g}" for g in grp.index], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("动作分类准确率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"各动作类别准确率对比（按健全人-截肢者差值降序排列，{best_clf}）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"task3_per_gesture_diff{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def compute_channel_snr_db(emg_filt: np.ndarray, restimulus: np.ndarray) -> np.ndarray:
    """计算每个通道的信噪比 SNR (dB) = 20 * log10(RMS_active / RMS_rest)。"""
    active = emg_filt[restimulus > 0]
    rest = emg_filt[restimulus == 0]
    rms_active = np.sqrt(np.mean(active ** 2, axis=0)) + 1e-12
    rms_rest = np.sqrt(np.mean(rest ** 2, axis=0)) + 1e-12
    return 20.0 * np.log10(rms_active / rms_rest)


def plot_signal_snr_comparison(intact_ids: List[int], amputee_ids: List[int], demo: bool, suffix: str = "") -> None:
    """图 3：健全人 vs 截肢者 12 通道 sEMG 信噪比（SNR）对比。"""
    intact_snrs = []
    amputee_snrs = []

    for sid in intact_ids:
        d = generate_demo_subject(sid) if demo else load_subject_data(sid)
        intact_snrs.append(compute_channel_snr_db(preprocess_emg(d["emg"]), d["restimulus"]))
    for sid in amputee_ids:
        d = generate_demo_subject(sid) if demo else load_subject_data(sid)
        amputee_snrs.append(compute_channel_snr_db(preprocess_emg(d["emg"]), d["restimulus"]))

    if not intact_snrs or not amputee_snrs:
        return

    intact_snrs = np.vstack(intact_snrs)
    amputee_snrs = np.vstack(amputee_snrs)
    n_ch = intact_snrs.shape[1]
    x = np.arange(n_ch)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - 0.18, intact_snrs.mean(axis=0), width=0.36, yerr=intact_snrs.std(axis=0), capsize=3, color="steelblue", label=f"健全人 (n={len(intact_ids)})")
    ax.bar(x + 0.18, amputee_snrs.mean(axis=0), width=0.36, yerr=amputee_snrs.std(axis=0), capsize=3, color="salmon", label=f"截肢者 (n={len(amputee_ids)})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ch{i + 1}" for i in range(n_ch)])
    ax.set_ylabel("信噪比 SNR (dB)")
    ax.set_title("健全人 vs 截肢者各通道 sEMG 信噪比 (动作段 RMS / 休息段 RMS)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"task3_channel_snr{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_space_comparison(intact_sid: int, amputee_sid: int, demo: bool, suffix: str = "") -> None:
    """图 4：代表健全人 vs 截肢者的 EMG 特征空间可视化（PCA + t-SNE，取前 8 个动作便于观察聚类）。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pairs = [(intact_sid, f"健全人代表 S{intact_sid}"), (amputee_sid, f"截肢者代表 S{amputee_sid}")]

    for ax, (sid, title) in zip(axes, pairs):
        d = generate_demo_subject(sid) if demo else load_subject_data(sid)
        ds = build_window_dataset(
            emg=preprocess_emg(d["emg"]),
            imu=preprocess_imu(d["imu"]),
            labels=d["restimulus"],
            rerepetition=d["rerepetition"],
            exclude_rest=True,
        )
        # 选取前 8 个动作并最多采样 1200 个窗口以加快 t-SNE
        keep = ds["y"] <= 8
        X = ds["X_emg"][keep]
        y = ds["y"][keep]
        if len(y) > 1200:
            rng = np.random.default_rng(RANDOM_STATE)
            idx = rng.choice(len(y), size=1200, replace=False)
            X, y = X[idx], y[idx]

        X_std = StandardScaler().fit_transform(X)
        n_pca = min(20, X_std.shape[1], X_std.shape[0] - 1)
        X_pca = PCA(n_components=n_pca, random_state=RANDOM_STATE).fit_transform(X_std)
        perp = min(30, max(5, len(y) // 10))
        emb = TSNE(n_components=2, perplexity=perp, random_state=RANDOM_STATE, init="pca", learning_rate="auto").fit_transform(X_pca)

        for g in np.unique(y):
            m = y == g
            ax.scatter(emb[m, 0], emb[m, 1], s=14, alpha=0.75, label=f"动作 {g}")
        ax.set_title(f"{title} sEMG 特征 t-SNE 分布 (动作 1–8)")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.grid(alpha=0.25)

    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"task3_tsne_comparison{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="任务 3：健全人与截肢者对比分析")
    parser.add_argument("--demo", action="store_true", help="基于模拟数据结果运行")
    args = parser.parse_args()

    setup_matplotlib()
    suffix = "_demo" if args.demo else ""
    res_csv = TABLES_DIR / f"task2_subject_results{suffix}.csv"
    cls_csv = TABLES_DIR / f"task2_per_class_accuracy{suffix}.csv"

    if not res_csv.exists():
        raise FileNotFoundError(
            f"未找到任务 2 结果文件 {res_csv}，请先运行: python src/train_eval.py{' --demo' if args.demo else ''}"
        )

    df = pd.read_csv(res_csv)
    df_cls = pd.read_csv(cls_csv) if cls_csv.exists() else pd.DataFrame()

    # 输出分组统计表
    summary = df.groupby(["group", "modality", "classifier"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summary_path = TABLES_DIR / f"task3_group_summary{suffix}.csv"
    summary.to_csv(summary_path, encoding="utf-8-sig")

    print("=== 任务 3 分组统计结果（均值 ± 标准差，%）===")
    print((summary * 100).round(2))

    # 选用 EMG+IMU 上平均准确率最高的分类器画图
    best_clf = df[df["modality"] == "EMG+IMU"].groupby("classifier")["accuracy"].mean().idxmax()
    plot_group_accuracy(df, best_clf, suffix=suffix)
    if not df_cls.empty:
        plot_per_gesture_diff(df_cls, best_clf, suffix=suffix)

    # 信号层面与特征空间对比
    if args.demo:
        intact_ids, amputee_ids = [1, 2, 3], [21, 22]
    else:
        avail = set(list_available_subjects())
        intact_ids = [s for s in INTACT_SUBJECTS if s in avail]
        amputee_ids = [s for s in AMPUTEE_SUBJECTS if s in avail]

    if intact_ids and amputee_ids:
        plot_signal_snr_comparison(intact_ids, amputee_ids, demo=args.demo, suffix=suffix)
        plot_feature_space_comparison(intact_ids[0], amputee_ids[0], demo=args.demo, suffix=suffix)
    else:
        print("[提示] 需要同时存在健全人与截肢者数据文件，才能绘制 SNR 与 t-SNE 对比图。")

    print(f"\n任务 3 统计表已保存至: {summary_path}")
    print(f"任务 3 图表已保存至: {FIGURES_DIR} (前缀: task3_*)")


if __name__ == "__main__":
    main()
