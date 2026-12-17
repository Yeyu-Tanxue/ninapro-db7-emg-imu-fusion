"""
任务 2：全体受试者多模态动作分类评估（subject-dependent）。
按 NinaPro 标准协议：第 1,3,4,6 次重复训练，第 2,5 次重复测试。
对比 3 种模态（EMG / IMU / EMG+IMU）× 3 种分类器（LDA / SVM-RBF / RandomForest）。

用法：
    python src/train_eval.py                 # 跑完 data/DB7 下全部已下载受试者
    python src/train_eval.py --subjects 1 21 # 仅跑指定受试者
    python src/train_eval.py --exclude-rest  # 剔除休息类（仅 40 类动作）
    python src/train_eval.py --demo          # 用模拟数据试跑全流程
"""

import argparse
import gc
import time
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from config import (
    AMPUTEE_SUBJECTS,
    FIGURES_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TEST_REPS,
    TRAIN_REPS,
)
from features import build_window_dataset, split_by_repetition
from load_data import generate_demo_subject, list_available_subjects, load_subject_data
from preprocess import preprocess_emg, preprocess_imu
from visualize import setup_matplotlib


def get_classifiers(selected: List[str]) -> Dict[str, Pipeline]:
    """构建带训练集 z-score 标准化的分类器流水线。"""
    all_clfs = {
        "LDA": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis()),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", cache_size=1000, random_state=RANDOM_STATE)),
        ]),
        "RF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }
    return {name: all_clfs[name] for name in selected if name in all_clfs}


def evaluate_subject(
    data: Dict[str, np.ndarray],
    classifiers: Dict[str, Pipeline],
    exclude_rest: bool = False,
) -> tuple:
    """对单个受试者完成预处理、滑窗提特征、多模态×多分类器训练评估。"""
    subject_id = int(data["subject_id"])
    group = "Amputee" if bool(data["is_amputee"]) else "Intact"

    t0 = time.time()
    emg_filt = preprocess_emg(data["emg"])
    imu_filt = preprocess_imu(data["imu"])

    dataset = build_window_dataset(
        emg=emg_filt,
        imu=imu_filt,
        labels=data["restimulus"],
        rerepetition=data["rerepetition"],
        exclude_rest=exclude_rest,
        pure_windows_only=True,
    )
    del emg_filt, imu_filt
    gc.collect()
    train_set, test_set = split_by_repetition(dataset, TRAIN_REPS, TEST_REPS)
    print(f"  [S{subject_id}] 预处理+滑窗耗时 {time.time() - t0:.1f}s (train={len(train_set['y'])}, test={len(test_set['y'])})", flush=True)

    modalities = {
        "EMG": (train_set["X_emg"], test_set["X_emg"]),
        "IMU": (train_set["X_imu"], test_set["X_imu"]),
        "EMG+IMU": (
            np.hstack([train_set["X_emg"], train_set["X_imu"]]),
            np.hstack([test_set["X_emg"], test_set["X_imu"]]),
        ),
    }

    y_train = train_set["y"]
    y_test = test_set["y"]
    classes = np.unique(y_test)

    rows = []
    per_class_rows = []
    best_cm_info = None

    for mod_name, (X_tr, X_te) in modalities.items():
        for clf_name, pipe in classifiers.items():
            tc = time.time()
            pipe.fit(X_tr, y_train)
            y_pred = pipe.predict(X_te)

            acc = accuracy_score(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
            print(f"    [{mod_name:<7} | {clf_name:<3}] acc={acc * 100:5.2f}%, macro_f1={macro_f1 * 100:5.2f}% ({time.time() - tc:.1f}s)", flush=True)
            rows.append({
                "subject_id": subject_id,
                "group": group,
                "modality": mod_name,
                "classifier": clf_name,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "n_train": len(y_train),
                "n_test": len(y_test),
            })

            # 记录每个动作类别的召回率/准确率，供任务 3 深入对比
            for c in classes:
                mask = y_test == c
                cls_acc = float(np.mean(y_pred[mask] == c)) if np.any(mask) else np.nan
                per_class_rows.append({
                    "subject_id": subject_id,
                    "group": group,
                    "modality": mod_name,
                    "classifier": clf_name,
                    "gesture": int(c),
                    "accuracy": cls_acc,
                })

            # 保留 EMG+IMU 最佳分类器的混淆矩阵（用于代表受试者可视化）
            if mod_name == "EMG+IMU" and (best_cm_info is None or acc > best_cm_info["acc"]):
                best_cm_info = {
                    "acc": acc,
                    "clf_name": clf_name,
                    "cm": confusion_matrix(y_test, y_pred, labels=classes, normalize="true"),
                    "classes": classes,
                }

    return rows, per_class_rows, best_cm_info


def plot_task2_results(df: pd.DataFrame, suffix: str = "") -> None:
    """绘制任务 2 汇总图：各受试者准确率柱状图 & 模态×分类器对比图。"""
    setup_matplotlib()

    # 图 1：各模态 × 各分类器平均准确率
    summary = df.groupby(["modality", "classifier"])["accuracy"].agg(["mean", "std"]).reset_index()
    modalities = ["EMG", "IMU", "EMG+IMU"]
    clfs = list(df["classifier"].unique())

    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(modalities))
    width = 0.25
    for i, clf in enumerate(clfs):
        sub = summary[summary["classifier"] == clf].set_index("modality").reindex(modalities)
        ax.bar(
            x + (i - (len(clfs) - 1) / 2) * width,
            sub["mean"] * 100,
            width=width,
            yerr=sub["std"].fillna(0) * 100,
            capsize=4,
            label=clf,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(modalities)
    ax.set_ylabel("分类准确率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("不同传感模态与分类器的全体受试者平均准确率 (均值 ± 标准差)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"task2_modality_classifier_summary{suffix}.png", bbox_inches="tight")
    plt.close(fig)

    # 图 2：选最优分类器，绘制每名受试者在 EMG / IMU / EMG+IMU 下的准确率柱状图
    best_clf = df[df["modality"] == "EMG+IMU"].groupby("classifier")["accuracy"].mean().idxmax()
    sub_df = df[df["classifier"] == best_clf]
    pivot = sub_df.pivot(index="subject_id", columns="modality", values="accuracy").reindex(columns=modalities)

    fig, ax = plt.subplots(figsize=(max(9, len(pivot) * 0.55), 5))
    sids = pivot.index.tolist()
    x = np.arange(len(sids))
    w = 0.26
    for i, mod in enumerate(modalities):
        if mod in pivot.columns:
            ax.bar(x + (i - 1) * w, pivot[mod].values * 100, width=w, label=mod)

    labels = [f"S{s}*" if s in AMPUTEE_SUBJECTS else f"S{s}" for s in sids]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("分类准确率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"各受试者分类准确率对比（分类器: {best_clf}，带 * 为截肢者）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"task2_subject_accuracy{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, classes: np.ndarray, subject_id: int, clf_name: str, suffix: str = "") -> None:
    setup_matplotlib()
    size = max(6.5, len(classes) * 0.22)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    im = ax.imshow(cm * 100, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=7, rotation=90)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"S{subject_id} 归一化混淆矩阵 (EMG+IMU, {clf_name})")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("准确率 (%)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"task2_confusion_matrix_S{subject_id}{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="任务 2：全体受试者多模态动作分类")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="指定受试者编号列表，默认跑全部已下载受试者")
    parser.add_argument("--classifiers", type=str, nargs="+", default=["LDA", "SVM", "RF"], choices=["LDA", "SVM", "RF"], help="要运行的分类器")
    parser.add_argument("--exclude-rest", action="store_true", help="剔除休息类（0），仅对动作类分类")
    parser.add_argument("--resume", action="store_true", help="断点续跑：跳过 CSV 中已完成评估的受试者")
    parser.add_argument("--demo", action="store_true", help="使用模拟数据（S1-S5 健全人 + S21-S22 截肢者）试跑")
    args = parser.parse_args()

    suffix = "_demo" if args.demo else ""
    classifiers = get_classifiers(args.classifiers)

    if args.demo:
        subject_ids = args.subjects if args.subjects else [1, 2, 3, 4, 5, 21, 22]
        print(f"[Demo 模式] 将评估模拟受试者: {subject_ids}")
    else:
        subject_ids = args.subjects if args.subjects else list_available_subjects()
        if not subject_ids:
            raise FileNotFoundError(
                "未在 data/DB7 下找到任何受试者 .mat 文件！请先下载 DB7 数据，或加上 --demo 参数试跑。"
            )
        print(f"检测到本地受试者: {subject_ids}")

    res_csv = TABLES_DIR / f"task2_subject_results{suffix}.csv"
    cls_csv = TABLES_DIR / f"task2_per_class_accuracy{suffix}.csv"

    all_rows = []
    all_class_rows = []
    done_subjects = set()
    if args.resume and res_csv.exists():
        prev_df = pd.read_csv(res_csv)
        all_rows = prev_df.to_dict("records")
        done_subjects = set(prev_df["subject_id"].unique().tolist())
        if cls_csv.exists():
            all_class_rows = pd.read_csv(cls_csv).to_dict("records")
        print(f"[断点续跑] 已加载 {len(done_subjects)} 名已完成受试者: {sorted(done_subjects)}")

    first_cm = None

    for sid in tqdm(subject_ids, desc="评估受试者"):
        if sid in done_subjects:
            continue
        data = generate_demo_subject(subject_id=sid) if args.demo else load_subject_data(subject_id=sid)
        rows, cls_rows, cm_info = evaluate_subject(data, classifiers, exclude_rest=args.exclude_rest)
        all_rows.extend(rows)
        all_class_rows.extend(cls_rows)

        # 每完成 1 名受试者立即落盘保存，避免长任务中途丢失进度
        pd.DataFrame(all_rows).to_csv(res_csv, index=False, encoding="utf-8-sig")
        pd.DataFrame(all_class_rows).to_csv(cls_csv, index=False, encoding="utf-8-sig")

        if first_cm is None and cm_info is not None:
            first_cm = (sid, cm_info)

    df_res = pd.DataFrame(all_rows)
    df_cls = pd.DataFrame(all_class_rows)
    df_res.to_csv(res_csv, index=False, encoding="utf-8-sig")
    df_cls.to_csv(cls_csv, index=False, encoding="utf-8-sig")

    print("\n=== 任务 2 汇总结果（全体受试者均值 ± 标准差）===")
    summary = df_res.groupby(["modality", "classifier"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
    print((summary * 100).round(2))

    plot_task2_results(df_res, suffix=suffix)
    if first_cm is not None:
        sid, info = first_cm
        plot_confusion_matrix(info["cm"], info["classes"], sid, info["clf_name"], suffix=suffix)

    print(f"\n结果表格已保存至: {res_csv}")
    print(f"图表已保存至: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
