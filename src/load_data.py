"""
NinaPro DB7 数据读取模块。
支持：
1. 自动递归查找 data/DB7 下的 S{id}_E{1,2}_A1.mat 文件；
2. 合并同一受试者的 Exercise 1 与 Exercise 2，并自动检查/对齐动作编号；
3. 生成内置模拟数据（--demo 模式），方便在未下载完真实数据时跑通全流程。
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.io import loadmat

from config import (
    ALL_SUBJECTS,
    AMPUTEE_SUBJECTS,
    DATA_DIR,
    EXERCISES,
    FS,
    N_EMG_CHANNELS,
)


def find_subject_files(subject_id: int, data_dir: Path = DATA_DIR) -> Dict[int, Path]:
    """递归查找指定受试者的 E1 / E2 .mat 文件。"""
    found: Dict[int, Path] = {}
    if not data_dir.exists():
        return found

    for ex in EXERCISES:
        pattern = f"S{subject_id}_E{ex}_A1.mat"
        matches = list(data_dir.rglob(pattern))
        if matches:
            found[ex] = matches[0]
    return found


def list_available_subjects(data_dir: Path = DATA_DIR) -> List[int]:
    """列出本地已下载（至少包含 E1 或 E2）的受试者编号。"""
    available = []
    for sid in ALL_SUBJECTS:
        if find_subject_files(sid, data_dir):
            available.append(sid)
    return available


def _load_single_mat(mat_path: Path) -> Dict[str, np.ndarray]:
    """读取单个 .mat 文件，返回标准化的 numpy 数组字典。"""
    raw = loadmat(str(mat_path))

    def _get_1d(key: str, fallback_key: Optional[str] = None) -> np.ndarray:
        if key in raw:
            return np.asarray(raw[key]).ravel().astype(np.int32)
        if fallback_key and fallback_key in raw:
            return np.asarray(raw[fallback_key]).ravel().astype(np.int32)
        raise KeyError(f"{mat_path.name} 中缺少变量 '{key}'")

    emg = np.asarray(raw["emg"], dtype=np.float32)
    acc = np.asarray(raw["acc"], dtype=np.float32) if "acc" in raw else np.zeros((len(emg), 36), dtype=np.float32)
    gyro = np.asarray(raw["gyro"], dtype=np.float32) if "gyro" in raw else np.zeros((len(emg), 36), dtype=np.float32)
    mag = np.asarray(raw["mag"], dtype=np.float32) if "mag" in raw else np.zeros((len(emg), 36), dtype=np.float32)

    stimulus = _get_1d("stimulus")
    restimulus = _get_1d("restimulus", fallback_key="stimulus")
    repetition = _get_1d("repetition")
    rerepetition = _get_1d("rerepetition", fallback_key="repetition")

    # 替换偶发 NaN，避免滤波与特征提取报错
    for arr in (emg, acc, gyro, mag):
        if np.isnan(arr).any():
            np.nan_to_num(arr, copy=False, nan=0.0)

    return {
        "emg": emg,
        "acc": acc,
        "gyro": gyro,
        "mag": mag,
        "stimulus": stimulus,
        "restimulus": restimulus,
        "repetition": repetition,
        "rerepetition": rerepetition,
    }


def load_subject_data(
    subject_id: int,
    data_dir: Path = DATA_DIR,
    exercises: Tuple[int, ...] = EXERCISES,
) -> Dict[str, np.ndarray]:
    """
    加载单个受试者的指定练习并拼接。
    若 E2 的非零标签与 E1 重叠（例如都从 1 开始），自动给 E2 加上 E1 的最大动作编号作为偏移，
    保证合并后的动作编号为连续的 1..40（0 为休息）。
    """
    files = find_subject_files(subject_id, data_dir)
    if not files:
        raise FileNotFoundError(
            f"在 {data_dir} 下未找到受试者 S{subject_id} 的 .mat 文件。\n"
            f"请将 S{subject_id}_E1_A1.mat / S{subject_id}_E2_A1.mat 放入 {data_dir}，或使用 --demo 模式。"
        )

    parts: List[Dict[str, np.ndarray]] = []
    max_label_so_far = 0

    for ex in exercises:
        if ex not in files:
            print(f"[警告] S{subject_id} 缺少 Exercise {ex} 文件，跳过该部分。")
            continue
        part = _load_single_mat(files[ex])

        # 检查 E2 标签是否需要偏移
        nonzero_restim = part["restimulus"][part["restimulus"] > 0]
        if max_label_so_far > 0 and nonzero_restim.size > 0:
            if nonzero_restim.min() <= max_label_so_far:
                offset = max_label_so_far
                part["stimulus"] = np.where(part["stimulus"] > 0, part["stimulus"] + offset, 0)
                part["restimulus"] = np.where(part["restimulus"] > 0, part["restimulus"] + offset, 0)

        curr_max = int(part["restimulus"].max()) if part["restimulus"].size > 0 else 0
        max_label_so_far = max(max_label_so_far, curr_max)
        parts.append(part)

    merged: Dict[str, np.ndarray] = {}
    for key in parts[0].keys():
        merged[key] = np.concatenate([p[key] for p in parts], axis=0)

    # 合并 IMU 为统一矩阵 [N, 108]（acc 36 + gyro 36 + mag 36）
    merged["imu"] = np.concatenate([merged["acc"], merged["gyro"], merged["mag"]], axis=1)
    merged["subject_id"] = np.array(subject_id, dtype=np.int32)
    merged["is_amputee"] = np.array(subject_id in AMPUTEE_SUBJECTS, dtype=bool)
    return merged


def generate_demo_subject(
    subject_id: int = 1,
    n_gestures: int = 8,
    n_reps: int = 6,
    gesture_sec: float = 2.0,
    rest_sec: float = 1.0,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    生成结构与 NinaPro DB7 完全一致的合成数据，用于在下载真实数据前验证代码。
    若 subject_id 在 AMPUTEE_SUBJECTS (21, 22) 中，会模拟更低的信噪比、
    更弱的远端通道激活以及更弱的 IMU 运动幅度，以反映截肢者数据的典型特征。
    """
    is_amputee = subject_id in AMPUTEE_SUBJECTS
    rng = np.random.default_rng(subject_id * 100 + 7 if seed is None else seed)

    n_gesture_samples = int(gesture_sec * FS)
    n_rest_samples = int(rest_sec * FS)
    trial_len = n_gesture_samples + n_rest_samples
    total_samples = n_gestures * n_reps * trial_len

    t = np.arange(total_samples, dtype=np.float32) / FS
    emg = rng.normal(0.0, 0.08 if not is_amputee else 0.14, size=(total_samples, N_EMG_CHANNELS)).astype(np.float32)
    # 加入微弱 50 Hz 工频干扰，便于在任务1功率谱图中观察陷波滤波效果
    emg += (0.04 * np.sin(2 * np.pi * 50.0 * t))[:, None].astype(np.float32)

    acc = rng.normal(0.0, 0.05, size=(total_samples, 36)).astype(np.float32)
    gyro = rng.normal(0.0, 0.05, size=(total_samples, 36)).astype(np.float32)
    mag = rng.normal(0.0, 0.05, size=(total_samples, 36)).astype(np.float32)

    stimulus = np.zeros(total_samples, dtype=np.int32)
    restimulus = np.zeros(total_samples, dtype=np.int32)
    repetition = np.zeros(total_samples, dtype=np.int32)
    rerepetition = np.zeros(total_samples, dtype=np.int32)

    # 为每个动作设定专属的肌肉激活模式与 IMU 姿态偏移
    emg_patterns = rng.uniform(0.2, 1.2, size=(n_gestures, N_EMG_CHANNELS)).astype(np.float32)
    for g in range(n_gestures):
        # 强化 2-3 个主导通道，模拟肌肉选择性激活
        dominant = rng.choice(N_EMG_CHANNELS, size=3, replace=False)
        emg_patterns[g, dominant] *= 2.5
    if is_amputee:
        # 截肢者远端肌肉萎缩、整体幅值偏小、动作间区分度下降
        emg_patterns *= 0.55
        emg_patterns[:, 8:] *= 0.4

    acc_patterns = rng.normal(0.0, 0.8 if not is_amputee else 0.25, size=(n_gestures, 36)).astype(np.float32)
    gyro_patterns = rng.normal(0.0, 0.5 if not is_amputee else 0.15, size=(n_gestures, 36)).astype(np.float32)

    idx = 0
    for g in range(1, n_gestures + 1):
        for r in range(1, n_reps + 1):
            start = idx
            end = idx + n_gesture_samples
            # 模拟人类反应延迟（~120 ms）：restimulus 略晚于 stimulus
            delay = int(0.12 * FS)
            re_start = min(start + delay, end - 100)
            re_end = min(end + delay // 2, idx + trial_len - 50)

            stimulus[start:end] = g
            repetition[start:end] = r
            restimulus[re_start:re_end] = g
            rerepetition[re_start:re_end] = r

            # 在实际动作段注入带限 sEMG 突发与 IMU 姿态变化
            seg_len = re_end - re_start
            t_seg = np.arange(seg_len, dtype=np.float32) / FS
            carrier = (
                np.sin(2 * np.pi * 85.0 * t_seg)
                + 0.7 * np.sin(2 * np.pi * 160.0 * t_seg)
                + rng.normal(0.0, 0.8, size=seg_len)
            ).astype(np.float32)
            env = np.hanning(seg_len).astype(np.float32) * 0.6 + 0.4
            rep_jitter = rng.normal(1.0, 0.12 if not is_amputee else 0.28, size=(1, N_EMG_CHANNELS)).astype(np.float32)
            emg[re_start:re_end] += (carrier * env)[:, None] * emg_patterns[g - 1][None, :] * rep_jitter

            acc[re_start:re_end] += env[:, None] * acc_patterns[g - 1][None, :]
            gyro[re_start:re_end] += np.gradient(env)[:, None] * 100.0 * gyro_patterns[g - 1][None, :]

            idx += trial_len

    return {
        "emg": emg,
        "acc": acc,
        "gyro": gyro,
        "mag": mag,
        "imu": np.concatenate([acc, gyro, mag], axis=1),
        "stimulus": stimulus,
        "restimulus": restimulus,
        "repetition": repetition,
        "rerepetition": rerepetition,
        "subject_id": np.array(subject_id, dtype=np.int32),
        "is_amputee": np.array(is_amputee, dtype=bool),
    }
