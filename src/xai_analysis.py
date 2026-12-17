"""
高阶目标 1 - 子目标 3：可解释人工智能（XAI）多模态分析。

包含三大互补可解释视角：
1. 分组置换重要性（全部 22 名受试者）：
   - 按传感模态（EMG / ACC / GYRO / MAG）打乱，量化各自对 Macro-F1 的真实依赖度；
   - 按 12 个传感器物理位置（S1–S12）打乱，揭示最关键的前臂采集位置；
   - 按特征类型（EMG 6 类 + IMU mean/std/rms/delta）打乱，检验模型对静态姿态 mean 的依赖程度。
2. TreeSHAP 细粒度归因（代表健全人 S1, S5, S10, S15 + 全部截肢者 S21, S22）：
   - 模态贡献占比（健全人 vs 截肢者）；
   - 40 个动作 × 4 种模态 SHAP 贡献热力图；
   - S1 与 S21 的 Top-20 关键特征对比条形图。
3. 门控双分支 CNN 权重交叉验证（读取 xai_cnn_gate_weights.csv）：
   - 健全人 vs 截肢者学到的 EMG/IMU 门控权重分布，以及各动作 EMG 门控权重，与 SHAP 结论互相印证。

用法：
    F:\pytorch_env\python.exe src/xai_analysis.py --subjects 1 21
    F:\pytorch_env\python.exe src/xai_analysis.py --all
"""

import argparse
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from adv_common import (
    ADV1_FIGURES_DIR,
    ADV1_TABLES_DIR,
    list_cached_subjects,
    load_cached_features,
    setup_plot_style,
    split_cached_by_rep,
    subject_group_label,
)
from config import RANDOM_STATE

MODALITIES = ["X_emg", "X_acc", "X_gyro", "X_mag"]
MOD_LABELS = ["EMG", "ACC", "GYRO", "MAG"]
DEFAULT_SHAP_SUBJECTS = [1, 5, 10, 15, 21, 22]


def build_feature_groups(feature_names: List[str]) -> Dict[str, Dict[str, List[int]]]:
    """根据特征名称构建三套分组索引：模态、传感器位置 (S1-S12)、特征类型。"""
    by_mod: Dict[str, List[int]] = {m: [] for m in MOD_LABELS}
    by_sensor: Dict[str, List[int]] = {f"S{i}": [] for i in range(1, 13)}
    by_ftype: Dict[str, List[int]] = {}

    for idx, name in enumerate(feature_names):
        parts = str(name).split("_")
        mod = parts[0]  # EMG / ACC / GYRO / MAG
        sensor = parts[1]  # S1 .. S12
        ftype = f"EMG_{parts[2]}" if mod == "EMG" else f"IMU_{parts[3]}"

        by_mod[mod].append(idx)
        by_sensor[sensor].append(idx)
        by_ftype.setdefault(ftype, []).append(idx)

    return {"modality": by_mod, "sensor": by_sensor, "feature_type": by_ftype}


def grouped_permutation_importance(
    clf: RandomForestClassifier,
    X_te: np.ndarray,
    y_te: np.ndarray,
    groups: Dict[str, List[int]],
    n_repeats: int = 3,
    seed: int = RANDOM_STATE,
) -> Dict[str, float]:
    """对每组特征同步做行置换，计算 Macro-F1 下降值（百分点）。"""
    rng = np.random.default_rng(seed)
    base_f1 = f1_score(y_te, clf.predict(X_te), average="macro", zero_division=0)
    drops: Dict[str, float] = {}

    for gname, cols in groups.items():
        if not cols:
            continue
        col_arr = np.asarray(cols, dtype=np.int64)
        vals = []
        for _ in range(n_repeats):
            X_perm = X_te.copy()
            perm_idx = rng.permutation(len(X_te))
            X_perm[:, col_arr] = X_te[perm_idx][:, col_arr]
            f1_p = f1_score(y_te, clf.predict(X_perm), average="macro", zero_division=0)
            vals.append((base_f1 - f1_p) * 100.0)
        drops[gname] = float(np.mean(vals))
    return drops


def compute_subject_shap(
    clf: RandomForestClassifier,
    X_te: np.ndarray,
    y_te: np.ndarray,
    feature_names: List[str],
    sample_size: int = 400,
    seed: int = RANDOM_STATE,
) -> dict:
    """使用 TreeExplainer 对分层抽样的测试窗口计算多分类 SHAP 归因。"""
    if len(y_te) > sample_size:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=sample_size, random_state=seed)
        try:
            _, idx = next(sss.split(X_te, y_te))
        except ValueError:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(y_te), size=sample_size, replace=False)
        X_sub, y_sub = X_te[idx], y_te[idx]
    else:
        X_sub, y_sub = X_te, y_te

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_sub, check_additivity=False)

    # 兼容新旧版 shap 返回格式：ndarray [N, F, C] 或 list of C arrays [N, F]
    if isinstance(sv, list):
        sv_arr = np.stack(sv, axis=-1)  # [N, F, C]
    else:
        sv_arr = np.asarray(sv)

    classes = clf.classes_
    cls_to_pos = {int(c): i for i, c in enumerate(classes)}

    # 提取每个样本“真实类别”对应的 |SHAP|，形状 [N, F]
    abs_true = np.zeros((len(y_sub), X_sub.shape[1]), dtype=np.float32)
    for i, c in enumerate(y_sub):
        pos = cls_to_pos.get(int(c), None)
        if pos is not None:
            abs_true[i] = np.abs(sv_arr[i, :, pos])
        else:
            abs_true[i] = np.mean(np.abs(sv_arr[i]), axis=-1)

    groups = build_feature_groups(feature_names)
    # 1. 全局特征重要度（跨样本平均 |SHAP|）
    feat_imp = abs_true.mean(axis=0)

    # 2. 按模态汇总每个样本的 SHAP 能量占比
    mod_sums = {m: abs_true[:, groups["modality"][m]].sum(axis=1) for m in MOD_LABELS}
    total_per_sample = sum(mod_sums.values()) + 1e-12
    mod_share = {m: float(np.mean(mod_sums[m] / total_per_sample)) for m in MOD_LABELS}

    # 3. 按动作类别汇总模态占比
    gesture_mod_rows = []
    for g in np.unique(y_sub):
        mask = y_sub == g
        row = {"gesture": int(g), "n_samples": int(mask.sum())}
        for m in MOD_LABELS:
            row[m] = float(np.mean((mod_sums[m] / total_per_sample)[mask]))
        gesture_mod_rows.append(row)

    return {
        "feat_imp": feat_imp,
        "mod_share": mod_share,
        "gesture_mod_rows": gesture_mod_rows,
    }


def plot_permutation_figures(perm_df: pd.DataFrame) -> None:
    setup_plot_style()

    # 图 1：模态级分组置换重要性（健全人 vs 截肢者）
    m_df = perm_df[perm_df["level"] == "modality"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(MOD_LABELS))
    w = 0.35
    intact = m_df[m_df["group"] == "Intact"].groupby("item")["f1_drop_pct"].agg(["mean", "std"]).reindex(MOD_LABELS)
    amp = m_df[m_df["group"] == "Amputee"].groupby("item")["f1_drop_pct"].agg(["mean", "std"]).reindex(MOD_LABELS)
    ax.bar(x - w / 2, intact["mean"], width=w, yerr=intact["std"].fillna(0), capsize=4, color="steelblue", label="健全人 (n=20)")
    ax.bar(x + w / 2, amp["mean"], width=w, yerr=amp["std"].fillna(0), capsize=4, color="salmon", label="截肢者 (n=2)")
    ax.set_xticks(x)
    ax.set_xticklabels(MOD_LABELS)
    ax.set_ylabel("打乱后 Macro-F1 下降 (百分点)")
    ax.set_title("模态级分组置换重要性（下降越多说明模型越依赖该模态）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ADV1_FIGURES_DIR / "xai_perm_modality.png", bbox_inches="tight")
    plt.close(fig)

    # 图 2：12 个传感器位置重要性（前臂 1-8 环绕 + 9-10 屈伸指肌 + 11-12 肱二/三头肌）
    s_df = perm_df[perm_df["level"] == "sensor"]
    sensors = [f"S{i}" for i in range(1, 13)]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(sensors))
    w = 0.36
    intact = s_df[s_df["group"] == "Intact"].groupby("item")["f1_drop_pct"].agg(["mean", "std"]).reindex(sensors)
    amp = s_df[s_df["group"] == "Amputee"].groupby("item")["f1_drop_pct"].agg(["mean", "std"]).reindex(sensors)
    ax.bar(x - w / 2, intact["mean"], width=w, yerr=intact["std"].fillna(0), capsize=3, color="steelblue", label="健全人 (n=20)")
    ax.bar(x + w / 2, amp["mean"], width=w, yerr=amp["std"].fillna(0), capsize=3, color="salmon", label="截肢者 (n=2)")
    ax.set_xticks(x)
    ax.set_xticklabels(sensors)
    ax.set_xlabel("Delsys 传感器编号（S1–S8 前臂环绕，S9–S10 屈/伸指肌，S11–S12 肱二/三头肌）")
    ax.set_ylabel("打乱后 Macro-F1 下降 (百分点)")
    ax.set_title("12 个传感器物理位置的分组置换重要性（EMG + 9 轴 IMU）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ADV1_FIGURES_DIR / "xai_perm_sensor_positions.png", bbox_inches="tight")
    plt.close(fig)

    # 图 3：特征类型重要性（EMG 时域 6 类 vs IMU mean/std/rms/delta）
    f_df = perm_df[perm_df["level"] == "feature_type"]
    order = f_df.groupby("item")["f1_drop_pct"].mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(order))
    w = 0.36
    intact = f_df[f_df["group"] == "Intact"].groupby("item")["f1_drop_pct"].agg(["mean", "std"]).reindex(order)
    amp = f_df[f_df["group"] == "Amputee"].groupby("item")["f1_drop_pct"].agg(["mean", "std"]).reindex(order)
    ax.bar(x - w / 2, intact["mean"], width=w, yerr=intact["std"].fillna(0), capsize=3, color="steelblue", label="健全人 (n=20)")
    ax.bar(x + w / 2, amp["mean"], width=w, yerr=amp["std"].fillna(0), capsize=3, color="salmon", label="截肢者 (n=2)")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=28, ha="right")
    ax.set_ylabel("打乱后 Macro-F1 下降 (百分点)")
    ax.set_title("不同特征类型的分组置换重要性（检验 IMU 静态均值 mean 依赖程度）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ADV1_FIGURES_DIR / "xai_perm_feature_types.png", bbox_inches="tight")
    plt.close(fig)


def plot_shap_figures(
    shap_mod_df: pd.DataFrame,
    shap_gest_df: pd.DataFrame,
    top_feats_by_subj: Dict[int, pd.DataFrame],
) -> None:
    setup_plot_style()

    # 图 4：SHAP 模态贡献堆叠柱状图（健全人 vs 截肢者）
    if not shap_mod_df.empty:
        grp_mean = shap_mod_df.groupby("group")[MOD_LABELS].mean() * 100
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        bottom = np.zeros(len(grp_mean))
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
        for m, c in zip(MOD_LABELS, colors):
            vals = grp_mean[m].values
            ax.bar(grp_mean.index, vals, bottom=bottom, color=c, width=0.45, label=m)
            for i, v in enumerate(vals):
                if v > 4:
                    ax.text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
            bottom += vals
        ax.set_ylabel("SHAP 归因贡献占比 (%)")
        ax.set_ylim(0, 105)
        ax.set_title("TreeSHAP 多模态贡献占比对比（健全人 vs 截肢者）")
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(ADV1_FIGURES_DIR / "xai_shap_modality_share.png", bbox_inches="tight")
        plt.close(fig)

    # 图 5：40 个动作 × 4 种模态 SHAP 贡献热力图（跨代表健全人平均）
    if not shap_gest_df.empty:
        intact_g = shap_gest_df[(shap_gest_df["group"] == "Intact") & (shap_gest_df["gesture"] > 0)]
        if not intact_g.empty:
            piv = intact_g.groupby("gesture")[MOD_LABELS].mean() * 100
            fig, ax = plt.subplots(figsize=(7.2, max(6.5, len(piv) * 0.22)))
            im = ax.imshow(piv.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=60)
            ax.set_xticks(range(len(MOD_LABELS)))
            ax.set_xticklabels(MOD_LABELS)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([f"动作 {g}" for g in piv.index], fontsize=8)
            ax.set_title("各动作类别的 TreeSHAP 模态归因占比 (%)（健全人代表平均）")
            cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
            cbar.set_label("贡献占比 (%)")
            fig.tight_layout()
            fig.savefig(ADV1_FIGURES_DIR / "xai_shap_gesture_modality_heatmap.png", bbox_inches="tight")
            plt.close(fig)

    # 图 6：代表受试者（S1 健全人 vs S21 截肢者）Top-20 关键特征 SHAP 对比
    pair_ids = [sid for sid in (1, 21) if sid in top_feats_by_subj]
    if pair_ids:
        fig, axes = plt.subplots(1, len(pair_ids), figsize=(7.0 * len(pair_ids), 6.2))
        if len(pair_ids) == 1:
            axes = [axes]
        color_map = {"EMG": "#1f77b4", "ACC": "#ff7f0e", "GYRO": "#2ca02c", "MAG": "#9467bd"}
        for ax, sid in zip(axes, pair_ids):
            tdf = top_feats_by_subj[sid].head(20).iloc[::-1]
            bar_colors = [color_map.get(n.split("_")[0], "gray") for n in tdf["feature"]]
            ax.barh(tdf["feature"], tdf["mean_abs_shap"], color=bar_colors)
            grp_cn = "截肢者" if subject_group_label(sid) == "Amputee" else "健全人"
            ax.set_title(f"S{sid}（{grp_cn}）Top-20 最重要特征 (TreeSHAP)")
            ax.set_xlabel("平均 |SHAP| 值")
            ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(ADV1_FIGURES_DIR / "xai_shap_top20_features.png", bbox_inches="tight")
        plt.close(fig)


def plot_cnn_gate_xai() -> None:
    """图 7：门控双分支 CNN 学到的 EMG/IMU 权重分析（与 SHAP 交叉验证）。"""
    gate_csv = ADV1_TABLES_DIR / "xai_cnn_gate_weights.csv"
    if not gate_csv.exists():
        print("[提示] 未找到 xai_cnn_gate_weights.csv，跳过 CNN 门控权重可视化。")
        return
    setup_plot_style()
    gdf = pd.read_csv(gate_csv)
    if gdf.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # 左图：健全人 vs 截肢者平均 EMG / IMU 门控权重
    subj_mean = gdf.groupby(["subject_id", "group"])[["emg_gate_mean", "imu_gate_mean"]].mean().reset_index()
    grp_agg = subj_mean.groupby("group")[["emg_gate_mean", "imu_gate_mean"]].agg(["mean", "std"])
    x = np.arange(len(grp_agg))
    w = 0.34
    axes[0].bar(x - w / 2, grp_agg[("emg_gate_mean", "mean")], width=w, yerr=grp_agg[("emg_gate_mean", "std")].fillna(0), capsize=4, color="#1f77b4", label="EMG 门控权重 g")
    axes[0].bar(x + w / 2, grp_agg[("imu_gate_mean", "mean")], width=w, yerr=grp_agg[("imu_gate_mean", "std")].fillna(0), capsize=4, color="#ff7f0e", label="IMU 门控权重 1-g")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(grp_agg.index)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("平均门控权重")
    axes[0].set_title("门控 CNN 自适应模态权重（健全人 vs 截肢者）")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # 右图：各动作类别上的 EMG 门控权重（按降序展示全部非休息动作）
    gest = gdf[gdf["gesture"] > 0].groupby("gesture")["emg_gate_mean"].mean().sort_values(ascending=False)
    axes[1].bar(range(len(gest)), gest.values, color="steelblue", alpha=0.85)
    axes[1].axhline(0.5, color="crimson", linestyle="--", linewidth=1.0, label="均衡线 (0.5)")
    axes[1].set_xticks(range(0, len(gest), 2))
    axes[1].set_xticklabels([f"G{g}" for g in gest.index[::2]], rotation=60, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("EMG 门控权重 g")
    axes[1].set_title("各动作类别上 CNN 分配给 EMG 的平均门控权重")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(ADV1_FIGURES_DIR / "xai_cnn_gate_analysis.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="高阶目标1-子目标3：可解释人工智能 (XAI) 分析")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="执行置换重要性的受试者列表（默认全部）")
    parser.add_argument("--shap-subjects", type=int, nargs="+", default=None, help="执行 TreeSHAP 的受试者列表")
    parser.add_argument("--shap-samples", type=int, default=400, help="每名受试者 SHAP 分层抽样窗口数")
    parser.add_argument("--all", action="store_true", help="对全部已缓存受试者运行置换重要性，并对代表受试者运行 SHAP")
    args = parser.parse_args()

    targets = args.subjects if args.subjects else list_cached_subjects()
    if not targets:
        raise FileNotFoundError("未找到特征缓存，请先运行 python src/cache_features.py --all")

    if args.shap_subjects is not None:
        shap_targets = set(args.shap_subjects)
    elif args.subjects is not None:
        shap_targets = set(args.subjects)
    else:
        shap_targets = set(DEFAULT_SHAP_SUBJECTS) & set(targets)

    perm_rows = []
    shap_mod_rows = []
    shap_gest_rows = []
    top_feats_by_subj: Dict[int, pd.DataFrame] = {}

    for sid in tqdm(targets, desc="XAI 分析"):
        cached = load_cached_features(sid)
        tr, te = split_cached_by_rep(cached)
        X_tr = np.hstack([tr[m] for m in MODALITIES])
        X_te = np.hstack([te[m] for m in MODALITIES])
        y_tr, y_te = tr["y"], te["y"]
        grp = subject_group_label(sid)

        feature_names = (
            list(cached["names_emg"])
            + list(cached["names_acc"])
            + list(cached["names_gyro"])
            + list(cached["names_mag"])
        )
        groups = build_feature_groups(feature_names)

        # 训练 100 棵树 RF（兼顾精度与 TreeSHAP 速度）
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE)
        clf.fit(X_tr, y_tr)

        # 1. 分组置换重要性（三套粒度）
        for level_name, gdict in groups.items():
            drops = grouped_permutation_importance(clf, X_te, y_te, gdict, n_repeats=3, seed=RANDOM_STATE + sid)
            for item, val in drops.items():
                perm_rows.append({
                    "subject_id": sid,
                    "group": grp,
                    "level": level_name,
                    "item": item,
                    "f1_drop_pct": val,
                })

        # 2. 代表受试者执行 TreeSHAP
        if sid in shap_targets:
            print(f"  [S{sid}] 正在计算 TreeSHAP (n={args.shap_samples})...", flush=True)
            s_out = compute_subject_shap(clf, X_te, y_te, feature_names, sample_size=args.shap_samples, seed=RANDOM_STATE + sid)
            shap_mod_rows.append({"subject_id": sid, "group": grp, **s_out["mod_share"]})
            for gr in s_out["gesture_mod_rows"]:
                shap_gest_rows.append({"subject_id": sid, "group": grp, **gr})

            top_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": s_out["feat_imp"]}).sort_values("mean_abs_shap", ascending=False)
            top_feats_by_subj[sid] = top_df
            top_df.head(30).to_csv(ADV1_TABLES_DIR / f"xai_shap_top30_S{sid}.csv", index=False, encoding="utf-8-sig")

    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(ADV1_TABLES_DIR / "xai_group_importance.csv", index=False, encoding="utf-8-sig")

    shap_mod_df = pd.DataFrame(shap_mod_rows)
    shap_gest_df = pd.DataFrame(shap_gest_rows)
    if not shap_mod_df.empty:
        shap_mod_df.to_csv(ADV1_TABLES_DIR / "xai_shap_modality_share.csv", index=False, encoding="utf-8-sig")
    if not shap_gest_df.empty:
        shap_gest_df.to_csv(ADV1_TABLES_DIR / "xai_shap_gesture_modality.csv", index=False, encoding="utf-8-sig")

    plot_permutation_figures(perm_df)
    plot_shap_figures(shap_mod_df, shap_gest_df, top_feats_by_subj)
    plot_cnn_gate_xai()

    print("\n=== 模态级置换重要性均值（Macro-F1 下降百分点）===")
    print(perm_df[perm_df["level"] == "modality"].groupby(["group", "item"])["f1_drop_pct"].agg(["mean", "std"]).round(2))
    if not shap_mod_df.empty:
        print("\n=== TreeSHAP 模态归因占比（%）===")
        print((shap_mod_df.groupby("group")[MOD_LABELS].mean() * 100).round(2))
    print(f"\nXAI 结果表格与图表已保存至 {ADV1_TABLES_DIR} 与 {ADV1_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
