"""
信号预处理模块：
1. sEMG：20-450 Hz 4 阶 Butterworth 零相位带通滤波 + 50 Hz 工频陷波滤波；
2. IMU：20 Hz 4 阶 Butterworth 零相位低通滤波；
3. sEMG 包络提取（全波整流 + 5 Hz 低通，用于任务1可视化）；
4. 基于训练集的通道/特征 z-score 标准化工具（防止数据泄漏）。
"""

from typing import Tuple
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

from config import (
    EMG_BANDPASS,
    EMG_NOTCH_FREQ,
    EMG_NOTCH_Q,
    FILTER_ORDER,
    FS,
    IMU_LOWPASS,
)


def preprocess_emg(
    emg: np.ndarray,
    fs: int = FS,
    bandpass: Tuple[float, float] = EMG_BANDPASS,
    notch_freq: float = EMG_NOTCH_FREQ,
    notch_q: float = EMG_NOTCH_Q,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """对 sEMG [N, C] 逐通道执行带通滤波与 50 Hz 陷波滤波，控制峰值内存占用。"""
    nyq = 0.5 * fs
    low, high = bandpass[0] / nyq, bandpass[1] / nyq
    b_bp, a_bp = butter(order, [low, high], btype="bandpass")
    b_notch, a_notch = (None, None)
    if notch_freq is not None and 0 < notch_freq < nyq:
        b_notch, a_notch = iirnotch(notch_freq / nyq, notch_q)

    out = np.empty_like(emg, dtype=np.float32)
    for c in range(emg.shape[1]):
        sig = filtfilt(b_bp, a_bp, emg[:, c].astype(np.float64))
        if b_notch is not None:
            sig = filtfilt(b_notch, a_notch, sig)
        out[:, c] = sig.astype(np.float32)
    return out


def preprocess_imu(
    imu: np.ndarray,
    fs: int = FS,
    lowpass: float = IMU_LOWPASS,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """对 IMU [N, C] 逐通道执行低通滤波以抑制高频噪声，避免百通道 float64 峰值内存溢出。"""
    nyq = 0.5 * fs
    b_lp, a_lp = butter(order, lowpass / nyq, btype="lowpass")
    out = np.empty_like(imu, dtype=np.float32)
    for c in range(imu.shape[1]):
        out[:, c] = filtfilt(b_lp, a_lp, imu[:, c].astype(np.float64)).astype(np.float32)
    return out


def compute_emg_envelope(emg_filtered: np.ndarray, fs: int = FS, cutoff: float = 5.0) -> np.ndarray:
    """计算 sEMG 线性包络：全波整流 + 5 Hz 零相位低通滤波。"""
    nyq = 0.5 * fs
    b, a = butter(4, cutoff / nyq, btype="lowpass")
    rectified = np.abs(emg_filtered.astype(np.float64))
    env = filtfilt(b, a, rectified, axis=0)
    return np.maximum(env, 0.0).astype(np.float32)


def assign_rest_repetitions(rerepetition: np.ndarray) -> np.ndarray:
    """
    在 NinaPro 数据中，休息段（restimulus == 0）对应的 rerepetition 通常为 0。
    为保证按重复划分训练/测试集（如 1,3,4,6 训练，2,5 测试）时既能保留休息类、
    又不会造成时间上的数据泄漏，将每个休息段归属到其紧邻的重复编号（先向后填，再向前填）。
    """
    rep = rerepetition.astype(np.int32).copy()
    nonzero_idx = np.flatnonzero(rep > 0)
    if nonzero_idx.size == 0:
        return rep

    # 向后填充（休息段跟随前一次重复）
    last_rep = rep[nonzero_idx[0]]
    for i in range(len(rep)):
        if rep[i] > 0:
            last_rep = rep[i]
        else:
            rep[i] = last_rep
    return rep
