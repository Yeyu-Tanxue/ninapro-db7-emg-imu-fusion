"""
滑窗切分与特征提取模块。
- EMG 时域特征（每通道 6 维，12 通道共 72 维）：MAV, RMS, WL, ZC, SSC, VAR
- IMU 统计特征（每轴 4 维，108 轴共 432 维；或仅用 acc+gyro 72 轴共 288 维）：Mean, Std, RMS, Delta
"""

from typing import Dict, Tuple
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from config import STEP_SAMPLES, WINDOW_SAMPLES
from preprocess import assign_rest_repetitions


def extract_emg_features_batch(windows: np.ndarray, zc_thresh: float = 1e-6, ssc_thresh: float = 1e-12) -> np.ndarray:
    """
    批量提取 sEMG 时域特征。
    输入: windows 形状 [B, C, W]
    输出: features 形状 [B, C * 6]
    """
    # 1. MAV (Mean Absolute Value)
    mav = np.mean(np.abs(windows), axis=2)

    # 2. RMS (Root Mean Square)
    rms = np.sqrt(np.mean(windows ** 2, axis=2))

    # 3. WL (Waveform Length)
    diff1 = np.diff(windows, axis=2)
    wl = np.sum(np.abs(diff1), axis=2)

    # 4. ZC (Zero Crossings)
    sign_change = (windows[:, :, :-1] * windows[:, :, 1:]) < 0
    mag_pass = np.abs(diff1) >= zc_thresh
    zc = np.sum(sign_change & mag_pass, axis=2).astype(np.float32)

    # 5. SSC (Slope Sign Changes)
    d_prev = windows[:, :, 1:-1] - windows[:, :, :-2]
    d_next = windows[:, :, 1:-1] - windows[:, :, 2:]
    ssc = np.sum((d_prev * d_next) >= ssc_thresh, axis=2).astype(np.float32)

    # 6. VAR (Variance)
    var = np.var(windows, axis=2)

    feats = np.concatenate([mav, rms, wl, zc, ssc, var], axis=1)
    return feats.astype(np.float32)


def extract_imu_features_batch(windows: np.ndarray) -> np.ndarray:
    """
    批量提取 IMU 统计特征。
    输入: windows 形状 [B, C, W]
    输出: features 形状 [B, C * 4]
    """
    mean = np.mean(windows, axis=2)
    std = np.std(windows, axis=2)
    rms = np.sqrt(np.mean(windows ** 2, axis=2))
    delta = windows[:, :, -1] - windows[:, :, 0]
    feats = np.concatenate([mean, std, rms, delta], axis=1)
    return feats.astype(np.float32)


def build_window_dataset(
    emg: np.ndarray,
    imu: np.ndarray,
    labels: np.ndarray,
    rerepetition: np.ndarray,
    window_size: int = WINDOW_SAMPLES,
    step_size: int = STEP_SAMPLES,
    exclude_rest: bool = False,
    pure_windows_only: bool = True,
    batch_size: int = 2048,
) -> Dict[str, np.ndarray]:
    """
    对单个受试者的连续信号进行滑窗切分并提取 EMG / IMU 特征。

    参数说明：
    - pure_windows_only=True：仅保留窗内标签完全一致的窗口（去除动作切换过渡段，标准且干净）；
      设为 False 时取窗口中心点的标签。
    - exclude_rest=True：剔除标签为 0（休息）的窗口，仅做 40 类动作分类。
    """
    rep_filled = assign_rest_repetitions(rerepetition)

    # 零拷贝滑窗视图: [N_win, W]
    label_views = sliding_window_view(labels, window_shape=window_size)[::step_size]
    rep_views = sliding_window_view(rep_filled, window_shape=window_size)[::step_size]

    if pure_windows_only:
        pure_label = np.all(label_views == label_views[:, [0]], axis=1)
        pure_rep = np.all(rep_views == rep_views[:, [0]], axis=1)
        keep_mask = pure_label & pure_rep
        win_labels = label_views[:, 0]
        win_reps = rep_views[:, 0]
    else:
        center = window_size // 2
        keep_mask = np.ones(len(label_views), dtype=bool)
        win_labels = label_views[:, center]
        win_reps = rep_views[:, center]

    if exclude_rest:
        keep_mask &= (win_labels > 0)

    valid_indices = np.flatnonzero(keep_mask)
    win_labels = win_labels[valid_indices].astype(np.int32)
    win_reps = win_reps[valid_indices].astype(np.int32)

    # 分批提取特征，控制内存占用
    emg_views = sliding_window_view(emg, window_shape=window_size, axis=0)[::step_size]
    imu_views = sliding_window_view(imu, window_shape=window_size, axis=0)[::step_size]

    emg_feat_list = []
    imu_feat_list = []
    for start in range(0, len(valid_indices), batch_size):
        idx_chunk = valid_indices[start : start + batch_size]
        # sliding_window_view on axis=0 produces [N_win, C, W]
        emg_chunk = np.asarray(emg_views[idx_chunk], dtype=np.float32)
        imu_chunk = np.asarray(imu_views[idx_chunk], dtype=np.float32)
        emg_feat_list.append(extract_emg_features_batch(emg_chunk))
        imu_feat_list.append(extract_imu_features_batch(imu_chunk))

    X_emg = np.vstack(emg_feat_list) if emg_feat_list else np.empty((0, emg.shape[1] * 6), dtype=np.float32)
    X_imu = np.vstack(imu_feat_list) if imu_feat_list else np.empty((0, imu.shape[1] * 4), dtype=np.float32)

    return {
        "X_emg": X_emg,
        "X_imu": X_imu,
        "y": win_labels,
        "rep": win_reps,
    }


def split_by_repetition(
    dataset: Dict[str, np.ndarray],
    train_reps,
    test_reps,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """按重复次数划分训练集与测试集。"""
    train_mask = np.isin(dataset["rep"], train_reps)
    test_mask = np.isin(dataset["rep"], test_reps)

    train_set = {k: v[train_mask] for k, v in dataset.items()}
    test_set = {k: v[test_mask] for k, v in dataset.items()}
    return train_set, test_set
