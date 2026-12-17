"""
高阶目标 1 - 子目标 1：不同传感模式对最终分类结果的影响（模态消融实验）。

在全部 22 名受试者（20 健全人 + 2 截肢者）上评估 11 种传感组合：
- 单模态：EMG, ACC, GYRO, MAG
- 两两组合：EMG+ACC, EMG+GYRO, EMG+MAG, ACC+GYRO
- 三模态（去磁力计）：EMG+ACC+GYRO
- 全模态（基线）：EMG+ACC+GYRO+MAG
- 动态 IMU 对照（去静态 mean，检验姿态捷径）：EMG+IMU_dyn

分类器：LDA + RF（支持 --resume 断点续跑）。

用法：
    python src/modality_ablation.py --subjects 1 21
    python src/modality_ablation.py --resume
"""

import argparse
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from adv_common import (
    ADV1_FIGURES_DIR,
    ADV1_TABLES_DIR,
    compute_metrics,
    get_dynamic_imu_indices,
    list_cached_subjects,
    load_cached_features,
    paired_wilcoxon_table,
    setup_plot_style,
    split_cached_by_rep,
    subject_group_label,
)
from config import AMPUTEE_SUBJECTS, RANDOM_STATE

DYN_IDX = get_dynamic_imu_indices(36)

# 11 种传感模态组合定义
COMBO_SPECS: List[Tuple[str, List[Tuple[str, bool]]]] = [
    ("EMG", [("X_emg", False)]),
    ("ACC", [("X_acc", False)]),
    ("GYRO", [("X_gyro", False)]),
    ("MAG", [("X_mag", False)]),
    ("EMG+ACC", [("X_emg", False), ("X_acc", False)]),
    ("EMG+GYRO", [("X_emg", False), ("X_gyro", False)]),
    ("EMG+MAG", [("X_emg", False), ("X_mag", False)]),
    ("ACC+GYRO", [("X_acc", False), ("X_gyro", False)]),
    ("EMG+ACC+GYRO", [("X_emg", False), ("X_acc", False), ("X_gyro", False)]),
    ("EMG+IMU_all", [("X_emg", False), ("X_acc", False), ("X_gyro", False), ("X_mag", False)]),
    ("EMG+IMU_dyn", [("X_emg", False), ("X_acc", True), ("X_gyro", True), ("X_mag", True)]),
]


def assemble_combo(split: Dict[str, np.ndarray], spec: List[Tuple[str, bool]]) -> np.ndarray:
    parts = []
    for key, dyn_only in spec:
        arr = split[key]
        parts.append(arr[:, DYN_IDX] if dyn_only else arr)
    return np.hstack(parts) if len(parts) > 1 else parts[0]


def make_classifiers(selected: List[str]) -> Dict[str, Pipeline]:
    pool = {
        "LDA": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis()),
        ]),
        "RF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }
    return {k: pool[k] for k in selected if k in pool}


def plot_ablation_figures(df: pd.DataFrame) -> None:
    setup_plot_style()
    combo_order = [c[0] for c in COMBO_SPECS]

    # 图 1：各传感组合均值 ± 标准差（RF，健全人 vs 截肢者对比）
    rf_df = df[df["classifier"] == "RF"] if "RF" in df["classifier"].values else df
    clf_label = "RF" if "RF" in df["classifier"].values else df["classifier"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, (metric, title) in zip(axes, [("accuracy", "总体准确率 (%)"), ("macro_f1", "宏平均 F1 (%)")]):
        intact = rf_df[rf_df["group"] == "Intact"].groupby("combo")[metric].agg(["mean", "std"]).reindex(combo_order)
        amp = rf_df[rf_df["group"] == "Amputee"].groupby("combo")[metric].agg(["mean", "std"]).reindex(combo_order)

        y_pos = np.arange(len(combo_order))
        h = 0.36
        ax.barh(y_pos - h / 2, intact["mean"] * 100, height=h, xerr=intact["std"].fillna(0) * 100, capsize=3, color="steelblue", label="健全人 (n=20)")
        ax.barh(y_pos + h / 2, amp["mean"] * 100, height=h, xerr=amp["std"].fillna(0) * 100, capsize=3, color="salmon", label="截肢者 (n=2)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(combo_order)
        ax.invert_yaxis()
        ax.set_xlabel(title)
        ax.set_xlim(0, 105)
        ax.set_title(f"{title} — 传感模式消融 ({clf_label})")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(ADV1_FIGURES_DIR / "ablation_bar_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 图 2：热力图（模态组合 × 受试者，RF Macro-F1）
    piv = rf_df.pivot(index="combo", columns="subject_id", values="macro_f1").reindex(combo_order) * 100
    fig, ax = plt.subplots(figsize=(max(10, piv.shape[1] * 0.55), 5.5))
    im = ax.imshow(piv.values, aspect="auto", cmap="YlGnBu", vmin=30, vmax=100)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"S{s}*" if s in AMPUTEE_SUBJECTS else f"S{s}" for s in piv.columns], rotation=45, ha="right")
    ax.set_xlabel("受试者（带 * 为截肢者）")
    ax.set_title(f"各传感组合在全体受试者上的宏平均 F1 (%) 热力图 ({clf_label})")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Macro-F1 (%)")
    fig.tight_layout()
    fig.savefig(ADV1_FIGURES_DIR / "ablation_heatmap_f1.png", bbox_inches="tight")
    plt.close(fig)

    # 图 3：相对 EMG 单模态的边际增益（ΔAcc 与 ΔMacro-F1）
    emg_base = rf_df[rf_df["combo"] == "EMG"].set_index("subject_id")[["accuracy", "macro_f1"]]
    gain_combos = [c for c in combo_order if c.startswith("EMG+")]
    gain_rows = []
    for c in gain_combos:
        sub = rf_df[rf_df["combo"] == c].set_index("subject_id")
        common = sub.index.intersection(emg_base.index)
        for sid in common:
            gain_rows.append({
                "combo": c,
                "group": subject_group_label(sid),
                "d_acc": (sub.loc[sid, "accuracy"] - emg_base.loc[sid, "accuracy"]) * 100,
                "d_f1": (sub.loc[sid, "macro_f1"] - emg_base.loc[sid, "macro_f1"]) * 100,
            })
    gdf = pd.DataFrame(gain_rows)
    if not gdf.empty:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        x = np.arange(len(gain_combos))
        w = 0.2
        for idx, (grp, col, color) in enumerate([
            ("Intact", "d_acc", "steelblue"),
            ("Intact", "d_f1", "navy"),
            ("Amputee", "d_acc", "salmon"),
            ("Amputee", "d_f1", "crimson"),
        ]):
            means = gdf[gdf["group"] == grp].groupby("combo")[col].mean().reindex(gain_combos)
            lbl = f"{'健全人' if grp == 'Intact' else '截肢者'} {'ΔAcc' if col == 'd_acc' else 'ΔMacro-F1'}"
            ax.bar(x + (idx - 1.5) * w, means.values, width=w, color=color, label=lbl)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(gain_combos, rotation=20, ha="right")
        ax.set_ylabel("相对单用 EMG 的提升 (百分点)")
        ax.set_title(f"引入不同 IMU 子模态相对单用 EMG 的边际增益 ({clf_label})")
        ax.legend(ncol=2)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(ADV1_FIGURES_DIR / "ablation_marginal_gain.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="高阶目标1-子目标1：传感模态消融实验")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="指定受试者编号列表")
    parser.add_argument("--classifiers", type=str, nargs="+", default=["LDA", "RF"], choices=["LDA", "RF"])
    parser.add_argument("--resume", action="store_true", help="断点续跑，跳过已完成受试者")
    args = parser.parse_args()

    targets = args.subjects if args.subjects else list_cached_subjects()
    if not targets:
        raise FileNotFoundError("未找到特征缓存，请先运行 python src/cache_features.py --all")

    out_csv = ADV1_TABLES_DIR / "ablation_results.csv"
    rows = []
    done_pairs = set()
    if args.resume and out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done_pairs = set(zip(prev["subject_id"], prev["combo"], prev["classifier"]))
        print(f"[断点续跑] 已加载 {len(rows)} 条历史记录。", flush=True)

    clfs = make_classifiers(args.classifiers)

    for sid in tqdm(targets, desc="模态消融"):
        cached = load_cached_features(sid)
        tr, te = split_cached_by_rep(cached)
        y_tr, y_te = tr["y"], te["y"]
        grp = subject_group_label(sid)

        for combo_name, spec in COMBO_SPECS:
            X_tr = assemble_combo(tr, spec)
            X_te = assemble_combo(te, spec)
            for clf_name, pipe in clfs.items():
                if (sid, combo_name, clf_name) in done_pairs:
                    continue
                t0 = time.time()
                pipe.fit(X_tr, y_tr)
                y_pred = pipe.predict(X_te)
                acc, f1 = compute_metrics(y_te, y_pred)
                rows.append({
                    "subject_id": sid,
                    "group": grp,
                    "combo": combo_name,
                    "classifier": clf_name,
                    "n_features": X_tr.shape[1],
                    "accuracy": acc,
                    "macro_f1": f1,
                    "elapsed_sec": round(time.time() - t0, 2),
                })

        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n=== 传感模态消融汇总（全体受试者，%）===")
    summary = df.groupby(["classifier", "combo"])[["accuracy", "macro_f1"]].agg(["mean", "std"]) * 100
    print(summary.round(2))

    # 配对 Wilcoxon 统计检验（健全人 n=20，以 EMG 和 EMG+IMU_all 为双基准）
    stat_parts = []
    for clf_name in df["classifier"].unique():
        sub = df[df["classifier"] == clf_name]
        for base in ("EMG", "EMG+IMU_all"):
            for metric in ("accuracy", "macro_f1"):
                t = paired_wilcoxon_table(sub, group_col="combo", baseline_name=base, value_col=metric, intact_only=True)
                if not t.empty:
                    t["classifier"] = clf_name
                    stat_parts.append(t)
    if stat_parts:
        stats_df = pd.concat(stat_parts, ignore_index=True)
        stats_df.to_csv(ADV1_TABLES_DIR / "ablation_wilcoxon_stats.csv", index=False, encoding="utf-8-sig")

    plot_ablation_figures(df)
    print(f"\n结果已保存至 {out_csv} 与 {ADV1_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
