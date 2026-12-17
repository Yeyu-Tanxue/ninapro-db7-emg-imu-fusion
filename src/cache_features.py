"""
一次性预处理并缓存 NinaPro DB7 全部 22 名受试者的多模态特征（以及可选的连续信号，供 CNN 使用）。

特点：
1. 复用基础任务完全相同的滤波、滑窗与特征提取逻辑，保证可复现与零偏差；
2. 将 432 维 IMU 特征精确拆分为 X_acc (144)、X_gyro (144)、X_mag (144)，
   并附带完整的特征名称与传感器编号映射，供模态消融与 XAI 分析使用；
3. 启用 --signals 时，额外保存滤波后 EMG (float16, 2000 Hz) 与降采样 IMU (float32, 100 Hz)
   及合法窗口起点索引，供门控双分支 CNN 高效按需切窗。

用法：
    python src/cache_features.py --all --signals
    python src/cache_features.py --subjects 1 21 --signals
"""

import argparse
import gc
import time
from typing import List, Tuple
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm

from adv_common import FEATURES_CACHE_DIR, SIGNALS_CACHE_DIR
from config import ALL_SUBJECTS, FS, N_EMG_CHANNELS, STEP_SAMPLES, WINDOW_SAMPLES
from features import build_window_dataset
from load_data import list_available_subjects, load_subject_data
from preprocess import assign_rest_repetitions, preprocess_emg, preprocess_imu

IMU_DOWNSAMPLE_FACTOR = 20  # 2000 Hz -> 100 Hz（原始 IMU 约 148 Hz）


def split_imu_features(X_imu: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    将 [N, 432] 的 IMU 特征拆分为 acc / gyro / mag，各 [N, 144]。
    原布局为 [mean(108) | std(108) | rms(108) | delta(108)]，
    其中 108 轴依次为 acc(0:36), gyro(36:72), mag(72:108)。
    """
    blocks = np.split(X_imu, 4, axis=1)
    take = lambda sl: np.hstack([b[:, sl] for b in blocks]).astype(np.float32)
    return take(slice(0, 36)), take(slice(36, 72)), take(slice(72, 108))


def build_feature_names() -> dict:
    """生成各模态特征的可读名称（供 SHAP 与分组重要性分析使用）。"""
    emg_feats = ["MAV", "RMS", "WL", "ZC", "SSC", "VAR"]
    emg_names = [f"EMG_S{ch + 1}_{ft}" for ft in emg_feats for ch in range(N_EMG_CHANNELS)]

    imu_feats = ["mean", "std", "rms", "delta"]
    axes = ["x", "y", "z"]

    def _imu_names(prefix: str) -> List[str]:
        return [
            f"{prefix}_S{s + 1}_{ax}_{ft}"
            for ft in imu_feats
            for s in range(12)
            for ax in axes
        ]

    return {
        "emg": np.array(emg_names, dtype=object),
        "acc": np.array(_imu_names("ACC"), dtype=object),
        "gyro": np.array(_imu_names("GYRO"), dtype=object),
        "mag": np.array(_imu_names("MAG"), dtype=object),
    }


def compute_valid_window_starts(
    labels: np.ndarray,
    rerepetition: np.ndarray,
    window_size: int = WINDOW_SAMPLES,
    step_size: int = STEP_SAMPLES,
) -> np.ndarray:
    """计算与 build_window_dataset(pure_windows_only=True) 完全一致的窗口起始采样点索引。"""
    rep_filled = assign_rest_repetitions(rerepetition)
    label_views = sliding_window_view(labels, window_shape=window_size)[::step_size]
    rep_views = sliding_window_view(rep_filled, window_shape=window_size)[::step_size]
    pure_mask = np.all(label_views == label_views[:, [0]], axis=1) & np.all(rep_views == rep_views[:, [0]], axis=1)
    valid_win_idx = np.flatnonzero(pure_mask)
    return (valid_win_idx * step_size).astype(np.int32)


def cache_subject(subject_id: int, save_signals: bool = False, overwrite: bool = False) -> None:
    feat_path = FEATURES_CACHE_DIR / f"S{subject_id}.npz"
    sig_path = SIGNALS_CACHE_DIR / f"S{subject_id}.npz"

    need_feat = overwrite or (not feat_path.exists())
    need_sig = save_signals and (overwrite or (not sig_path.exists()))
    if not need_feat and not need_sig:
        print(f"[跳过] S{subject_id} 缓存已存在。", flush=True)
        return

    t0 = time.time()
    data = load_subject_data(subject_id)
    emg_filt = preprocess_emg(data["emg"])
    imu_filt = preprocess_imu(data["imu"])

    if need_feat:
        ds = build_window_dataset(
            emg=emg_filt,
            imu=imu_filt,
            labels=data["restimulus"],
            rerepetition=data["rerepetition"],
            exclude_rest=False,
            pure_windows_only=True,
        )
        X_acc, X_gyro, X_mag = split_imu_features(ds["X_imu"])
        names = build_feature_names()

        np.savez_compressed(
            feat_path,
            X_emg=ds["X_emg"].astype(np.float32),
            X_acc=X_acc,
            X_gyro=X_gyro,
            X_mag=X_mag,
            y=ds["y"].astype(np.int32),
            rep=ds["rep"].astype(np.int32),
            names_emg=names["emg"],
            names_acc=names["acc"],
            names_gyro=names["gyro"],
            names_mag=names["mag"],
            subject_id=np.array(subject_id, dtype=np.int32),
            is_amputee=data["is_amputee"],
        )

    if need_sig:
        win_starts = compute_valid_window_starts(data["restimulus"], data["rerepetition"])
        # 与 features 缓存保持严格同序的 y 与 rep
        rep_filled = assign_rest_repetitions(data["rerepetition"])
        y_win = data["restimulus"][win_starts].astype(np.int32)
        rep_win = rep_filled[win_starts].astype(np.int32)

        # EMG 保存为 float16 节省约 50% 磁盘；IMU 降采样 20 倍至 100 Hz
        emg_f16 = emg_filt.astype(np.float16)
        imu_ds = imu_filt[::IMU_DOWNSAMPLE_FACTOR].astype(np.float32)

        np.savez(
            sig_path,
            emg=emg_f16,
            imu_ds=imu_ds,
            imu_ds_factor=np.array(IMU_DOWNSAMPLE_FACTOR, dtype=np.int32),
            win_starts=win_starts,
            window_samples=np.array(WINDOW_SAMPLES, dtype=np.int32),
            y=y_win,
            rep=rep_win,
            subject_id=np.array(subject_id, dtype=np.int32),
            is_amputee=data["is_amputee"],
        )

    del data, emg_filt, imu_filt
    gc.collect()
    print(f"[完成] S{subject_id} 缓存耗时 {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="预处理并缓存 DB7 多模态特征与连续信号")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="指定受试者编号列表")
    parser.add_argument("--all", action="store_true", help="缓存全部本地已下载受试者")
    parser.add_argument("--signals", action="store_true", help="额外缓存连续信号供深度学习模型使用")
    parser.add_argument("--overwrite", action="store_true", help="强制覆盖已有缓存")
    args = parser.parse_args()

    if args.subjects:
        targets = args.subjects
    elif args.all:
        targets = list_available_subjects()
    else:
        targets = list_available_subjects()

    if not targets:
        raise FileNotFoundError("data/DB7 下未检测到受试者 .mat 文件。")

    print(f"准备缓存 {len(targets)} 名受试者 (signals={args.signals}): {targets}", flush=True)
    for sid in tqdm(targets, desc="缓存受试者"):
        cache_subject(sid, save_signals=args.signals, overwrite=args.overwrite)
    print("全部缓存完成！", flush=True)


if __name__ == "__main__":
    main()
