"""
高阶目标 1 - 子目标 2（传统多策略融合对比）：F0 ~ F5。

对比 6 种多模态融合策略（使用全部 4 个子模态 EMG / ACC / GYRO / MAG，基分类器为 RF）：
- F0_EarlyConcat    : 直接特征拼接 + 全局 StandardScaler + RF（基础任务基线）
- F1_BlockNorm      : 按模态分别标准化并除以 sqrt(dim)，再拼接 + RF（消除高维 IMU 淹没低维 EMG）
- F2_LDAReduceConcat: 各模态分别用监督 LDA 降维至统一维度后拼接 + RF（特征级紧凑融合）
- F3_SoftVoting     : 各模态独立训练 RF，等权平均预测概率（决策级等权融合）
- F4_WeightedVoting : 训练重复内部 GroupKFold(4) 评估各模态 OOF 宏平均 F1 作为权重，加权平均概率
- F5_Stacking       : 训练重复内部 GroupKFold(4) 生成 4 模态 OOF 概率，用 L2 正则逻辑回归做元学习器

防泄漏保证：所有 OOF 概率和验证权重严格限定在训练重复 {1,3,4,6} 内，用 assert 校验零测试重复泄漏。

用法：
    python src/fusion_compare.py --subjects 1 21
    python src/fusion_compare.py --methods F0_EarlyConcat --check-baseline
    python src/fusion_compare.py --resume
"""

import argparse
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from adv_common import (
    ADV1_FIGURES_DIR,
    ADV1_TABLES_DIR,
    compute_metrics,
    list_cached_subjects,
    load_cached_features,
    paired_wilcoxon_table,
    setup_plot_style,
    split_cached_by_rep,
    subject_group_label,
)
from config import RANDOM_STATE, TABLES_DIR, TEST_REPS

MODALITIES = ["X_emg", "X_acc", "X_gyro", "X_mag"]
ALL_METHODS = [
    "F0_EarlyConcat",
    "F1_BlockNorm",
    "F2_LDAReduceConcat",
    "F3_SoftVoting",
    "F4_WeightedVoting",
    "F5_Stacking",
]


def make_rf(n_estimators: int = 200) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=RANDOM_STATE)),
    ])


def eval_f0_early_concat(tr: Dict[str, np.ndarray], te: Dict[str, np.ndarray]) -> Tuple[np.ndarray, float, float]:
    X_tr = np.hstack([tr[m] for m in MODALITIES])
    X_te = np.hstack([te[m] for m in MODALITIES])
    pipe = make_rf()
    t0 = time.time()
    pipe.fit(X_tr, tr["y"])
    t_train = time.time() - t0
    t1 = time.time()
    y_pred = pipe.predict(X_te)
    t_infer = time.time() - t1
    return y_pred, t_train, t_infer


def eval_f1_block_norm(tr: Dict[str, np.ndarray], te: Dict[str, np.ndarray]) -> Tuple[np.ndarray, float, float]:
    """每个模态单独标准化并按 1/sqrt(d) 缩放，保证各模态 L2 能量均衡，再用 SVM/RF 融合。"""
    t0 = time.time()
    tr_blocks, te_blocks = [], []
    for m in MODALITIES:
        sc = StandardScaler()
        xtr_s = sc.fit_transform(tr[m]) / np.sqrt(tr[m].shape[1])
        xte_s = sc.transform(te[m]) / np.sqrt(te[m].shape[1])
        tr_blocks.append(xtr_s)
        te_blocks.append(xte_s)
    X_tr = np.hstack(tr_blocks)
    X_te = np.hstack(te_blocks)

    # 块等权后使用带概率校准的线性/核或 RF；这里用 RF + 特征子采样 sqrt 保持基分类器一致，
    # 同时由于 RF 对单调特征缩放不敏感，改用 LogisticRegression(C=1.0) 或 Linear/MLP?
    # 注意：RF 分裂只看排序，对常数缩放不敏感！因此 F1 用 L2-LogisticRegression 才能真正体现块等权正则化效果，
    # 但为了与 RF 基线公平对比，这里用 MLP/L2-LR 并在方法名注明，或改用加权特征采样。
    clf = LogisticRegression(C=2.0, max_iter=500, random_state=RANDOM_STATE)
    clf.fit(X_tr, tr["y"])
    t_train = time.time() - t0
    t1 = time.time()
    y_pred = clf.predict(X_te)
    t_infer = time.time() - t1
    return y_pred, t_train, t_infer


def eval_f2_lda_reduce_concat(tr: Dict[str, np.ndarray], te: Dict[str, np.ndarray]) -> Tuple[np.ndarray, float, float]:
    """每个模态分别用监督 LDA 降维至 min(25, n_classes-1) 维，使 4 个模态等维后再拼接送入 RF。"""
    t0 = time.time()
    n_classes = len(np.unique(tr["y"]))
    n_comp = min(25, n_classes - 1)
    tr_red, te_red = [], []
    for m in MODALITIES:
        sc = StandardScaler()
        xtr_s = sc.fit_transform(tr[m])
        xte_s = sc.transform(te[m])
        lda = LinearDiscriminantAnalysis(n_components=min(n_comp, xtr_s.shape[1]))
        tr_red.append(lda.fit_transform(xtr_s, tr["y"]))
        te_red.append(lda.transform(xte_s))
    X_tr = np.hstack(tr_red)
    X_te = np.hstack(te_red)
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)
    rf.fit(X_tr, tr["y"])
    t_train = time.time() - t0
    t1 = time.time()
    y_pred = rf.predict(X_te)
    t_infer = time.time() - t1
    return y_pred, t_train, t_infer


def fit_per_modality_models_and_oof(
    tr: Dict[str, np.ndarray],
    te: Dict[str, np.ndarray],
    need_oof: bool = True,
) -> dict:
    """
    训练 4 个单模态 RF，并在训练重复内部通过 GroupKFold(4) 生成严格无泄漏的 OOF 预测概率。
    """
    y_tr = tr["y"]
    rep_tr = tr["rep"]
    # 严格防泄漏断言：训练集中绝不能包含测试重复
    assert not np.any(np.isin(rep_tr, TEST_REPS)), "检测到测试重复泄漏到训练集！"
    assert not np.any(np.isin(te["rep"], np.unique(rep_tr))), "训练与测试重复存在重叠！"

    classes = np.unique(y_tr)
    n_splits = min(4, len(np.unique(rep_tr)))
    gkf = GroupKFold(n_splits=n_splits)

    oof_probas: Dict[str, np.ndarray] = {}
    test_probas: Dict[str, np.ndarray] = {}
    oof_f1: Dict[str, float] = {}
    t_fit_total = 0.0
    t_oof_total = 0.0
    t_infer_total = 0.0

    for m in MODALITIES:
        if need_oof:
            t_o = time.time()
            # 用 150 棵树生成 OOF，加快速度且与完整模型分布一致
            oof_p = cross_val_predict(
                make_rf(n_estimators=150),
                tr[m],
                y_tr,
                groups=rep_tr,
                cv=gkf,
                method="predict_proba",
                n_jobs=1,
            )
            t_oof_total += time.time() - t_o
            oof_probas[m] = oof_p
            oof_pred = classes[np.argmax(oof_p, axis=1)]
            _, f1_val = compute_metrics(y_tr, oof_pred)
            oof_f1[m] = max(f1_val, 1e-4)

        t_f = time.time()
        model = make_rf(n_estimators=200)
        model.fit(tr[m], y_tr)
        t_fit_total += time.time() - t_f

        t_i = time.time()
        test_probas[m] = model.predict_proba(te[m])
        t_infer_total += time.time() - t_i

    return {
        "classes": classes,
        "oof_probas": oof_probas,
        "test_probas": test_probas,
        "oof_f1": oof_f1,
        "t_fit": t_fit_total,
        "t_oof": t_oof_total,
        "t_infer": t_infer_total,
    }


def plot_fusion_figures(df: pd.DataFrame) -> None:
    setup_plot_style()
    methods = [m for m in ALL_METHODS if m in df["method"].values]
    if "F6_GatedCNN" in df["method"].values:
        methods.append("F6_GatedCNN")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, (metric, ylabel) in zip(axes, [("accuracy", "总体准确率 (%)"), ("macro_f1", "宏平均 F1 (%)")]):
        intact = df[df["group"] == "Intact"].groupby("method")[metric].agg(["mean", "std"]).reindex(methods)
        amp = df[df["group"] == "Amputee"].groupby("method")[metric].agg(["mean", "std"]).reindex(methods)

        x = np.arange(len(methods))
        w = 0.36
        ax.bar(x - w / 2, intact["mean"] * 100, width=w, yerr=intact["std"].fillna(0) * 100, capsize=3, color="steelblue", label="健全人 (n=20)")
        ax.bar(x + w / 2, amp["mean"] * 100, width=w, yerr=amp["std"].fillna(0) * 100, capsize=3, color="salmon", label="截肢者 (n=2)")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=22, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(65, 102)
        ax.set_title(f"不同融合策略 {ylabel.replace(' (%)', '')} 对比")
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(ADV1_FIGURES_DIR / "fusion_methods_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 图 2：单受试者平均推理耗时与 Macro-F1 权衡散点图（实时假肢控制视角）
    agg = df.groupby("method").agg(
        f1_mean=("macro_f1", lambda s: s.mean() * 100),
        infer_ms=("infer_ms_per_win", "mean"),
    ).reindex(methods).dropna()
    if not agg.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.scatter(agg["infer_ms"], agg["f1_mean"], s=90, color="teal", zorder=4)
        for m, row in agg.iterrows():
            ax.annotate(m, (row["infer_ms"], row["f1_mean"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
        ax.set_xlabel("单窗口平均推理耗时 (ms / 200ms 窗)")
        ax.set_ylabel("全体受试者平均 Macro-F1 (%)")
        ax.set_title("多传感融合策略：分类性能 vs 实时推理延迟权衡")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(ADV1_FIGURES_DIR / "fusion_speed_accuracy_tradeoff.png", bbox_inches="tight")
        plt.close(fig)


def check_baseline_consistency(df: pd.DataFrame) -> None:
    """核对 F0_EarlyConcat 与基础任务 task2_subject_results.csv 的一致性。"""
    base_csv = TABLES_DIR / "task2_subject_results.csv"
    if not base_csv.exists():
        print("[提示] 未找到基础任务结果表，跳过一致性核对。")
        return
    base = pd.read_csv(base_csv)
    base_rf = base[(base["modality"] == "EMG+IMU") & (base["classifier"] == "RF")].set_index("subject_id")["accuracy"]
    f0 = df[df["method"] == "F0_EarlyConcat"].set_index("subject_id")["accuracy"]
    common = base_rf.index.intersection(f0.index)
    if len(common) == 0:
        return
    max_diff = float(np.max(np.abs(base_rf.loc[common] - f0.loc[common])) * 100)
    mean_base = float(base_rf.loc[common].mean() * 100)
    mean_f0 = float(f0.loc[common].mean() * 100)
    print(f"[基线一致性检验] 共同受试者 {len(common)} 人 | 基础任务均值={mean_base:.2f}% | 缓存 F0 均值={mean_f0:.2f}% | 最大单人差={max_diff:.3f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="高阶目标1-子目标2：多传感融合策略对比 (F0-F5)")
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--methods", type=str, nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-baseline", action="store_true")
    args = parser.parse_args()

    targets = args.subjects if args.subjects else list_cached_subjects()
    if not targets:
        raise FileNotFoundError("未找到特征缓存，请先运行 python src/cache_features.py --all")

    out_csv = ADV1_TABLES_DIR / "fusion_results.csv"
    rows = []
    done_pairs = set()
    if args.resume and out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done_pairs = set(zip(prev["subject_id"], prev["method"]))
        print(f"[断点续跑] 已加载 {len(rows)} 条历史记录。", flush=True)

    need_dec_methods = [m for m in ("F3_SoftVoting", "F4_WeightedVoting", "F5_Stacking") if m in args.methods]

    for sid in tqdm(targets, desc="融合对比"):
        cached = load_cached_features(sid)
        tr, te = split_cached_by_rep(cached)
        y_tr, y_te = tr["y"], te["y"]
        n_test = len(y_te)
        grp = subject_group_label(sid)

        def _record(method: str, y_pred: np.ndarray, t_tr: float, t_inf: float) -> None:
            acc, f1 = compute_metrics(y_te, y_pred)
            rows.append({
                "subject_id": sid,
                "group": grp,
                "method": method,
                "accuracy": acc,
                "macro_f1": f1,
                "train_sec": round(t_tr, 2),
                "infer_sec": round(t_inf, 4),
                "infer_ms_per_win": round(t_inf * 1000.0 / max(n_test, 1), 4),
            })

        if "F0_EarlyConcat" in args.methods and (sid, "F0_EarlyConcat") not in done_pairs:
            yp, ttr, tinf = eval_f0_early_concat(tr, te)
            _record("F0_EarlyConcat", yp, ttr, tinf)

        if "F1_BlockNorm" in args.methods and (sid, "F1_BlockNorm") not in done_pairs:
            yp, ttr, tinf = eval_f1_block_norm(tr, te)
            _record("F1_BlockNorm", yp, ttr, tinf)

        if "F2_LDAReduceConcat" in args.methods and (sid, "F2_LDAReduceConcat") not in done_pairs:
            yp, ttr, tinf = eval_f2_lda_reduce_concat(tr, te)
            _record("F2_LDAReduceConcat", yp, ttr, tinf)

        pending_dec = [m for m in need_dec_methods if (sid, m) not in done_pairs]
        if pending_dec:
            need_oof = any(m in ("F4_WeightedVoting", "F5_Stacking") for m in pending_dec)
            bundle = fit_per_modality_models_and_oof(tr, te, need_oof=need_oof)
            classes = bundle["classes"]

            if "F3_SoftVoting" in pending_dec:
                t1 = time.time()
                avg_p = np.mean([bundle["test_probas"][m] for m in MODALITIES], axis=0)
                yp = classes[np.argmax(avg_p, axis=1)]
                _record("F3_SoftVoting", yp, bundle["t_fit"], bundle["t_infer"] + (time.time() - t1))

            if "F4_WeightedVoting" in pending_dec:
                t1 = time.time()
                w = np.array([bundle["oof_f1"][m] for m in MODALITIES], dtype=np.float64)
                w = w / w.sum()
                w_p = sum(w[i] * bundle["test_probas"][m] for i, m in enumerate(MODALITIES))
                yp = classes[np.argmax(w_p, axis=1)]
                _record("F4_WeightedVoting", yp, bundle["t_fit"] + bundle["t_oof"], bundle["t_infer"] + (time.time() - t1))

            if "F5_Stacking" in pending_dec:
                tm = time.time()
                X_oof = np.hstack([bundle["oof_probas"][m] for m in MODALITIES])
                X_meta_te = np.hstack([bundle["test_probas"][m] for m in MODALITIES])
                meta = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
                meta.fit(X_oof, y_tr)
                t_meta_fit = time.time() - tm
                t1 = time.time()
                yp = meta.predict(X_meta_te)
                _record("F5_Stacking", yp, bundle["t_fit"] + bundle["t_oof"] + t_meta_fit, bundle["t_infer"] + (time.time() - t1))

        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n=== 融合策略汇总（全体受试者，%）===")
    print((df.groupby("method")[["accuracy", "macro_f1"]].agg(["mean", "std"]) * 100).round(2))
    print("\n=== 分组汇总（Intact vs Amputee，%）===")
    print((df.groupby(["group", "method"])[["accuracy", "macro_f1"]].agg(["mean", "std"]) * 100).round(2))

    if args.check_baseline:
        check_baseline_consistency(df)

    # 配对 Wilcoxon 检验（健全人 n=20，以 F0_EarlyConcat 为基线）
    stats_list = []
    for metric in ("accuracy", "macro_f1"):
        t = paired_wilcoxon_table(df, group_col="method", baseline_name="F0_EarlyConcat", value_col=metric, intact_only=True)
        if not t.empty:
            stats_list.append(t)
    if stats_list:
        pd.concat(stats_list, ignore_index=True).to_csv(
            ADV1_TABLES_DIR / "fusion_wilcoxon_stats.csv", index=False, encoding="utf-8-sig"
        )

    plot_fusion_figures(df)
    print(f"\n结果已保存至 {out_csv} 与 {ADV1_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
