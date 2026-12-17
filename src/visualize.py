"""
任务 1：代表受试者的原始数据可视化与实验范式对齐。

用法：
    python src/visualize.py --subject 1
    python src/visualize.py --subject 21
    python src/visualize.py --demo
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from config import EMG_BANDPASS, EMG_NOTCH_FREQ, FIGURES_DIR, FS
from load_data import generate_demo_subject, load_subject_data
from preprocess import compute_emg_envelope, preprocess_emg, preprocess_imu


def setup_matplotlib() -> None:
    """配置中文显示与负号显示。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["figure.dpi"] = 140


def plot_overview(
    emg: np.ndarray,
    restimulus: np.ndarray,
    subject_id: int,
    out_path: Path,
    max_plot_points: int = 20000,
) -> None:
    """图 1：12 通道 sEMG 整段总览 + restimulus 实验范式阶梯曲线。"""
    n_samples, n_ch = emg.shape
    stride = max(1, n_samples // max_plot_points)
    t = np.arange(0, n_samples, stride) / FS
    emg_ds = emg[::stride]
    lbl_ds = restimulus[::stride]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [4, 1]}
    )

    # 逐通道垂直偏移叠放
    scale = np.percentile(np.abs(emg_ds), 99) * 2.5 + 1e-6
    for ch in range(n_ch):
        ax1.plot(t, emg_ds[:, ch] / scale + ch, linewidth=0.5)
    ax1.set_yticks(range(n_ch))
    ax1.set_yticklabels([f"Ch {i + 1}" for i in range(n_ch)])
    ax1.set_ylabel("sEMG 通道")
    ax1.set_title(f"S{subject_id} 原始 12 通道 sEMG 信号与实验范式总览")
    ax1.grid(axis="x", alpha=0.3)

    ax2.step(t, lbl_ds, where="post", color="tab:red", linewidth=1.0)
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("动作标签\n(restimulus)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_gesture_zoom(
    emg_raw: np.ndarray,
    emg_filt: np.ndarray,
    stimulus: np.ndarray,
    restimulus: np.ndarray,
    subject_id: int,
    gesture_id: int,
    out_path: Path,
) -> None:
    """图 2：单个动作 6 次重复放大图（滤波波形 + 包络 + stimulus/restimulus 对比）。"""
    idx = np.flatnonzero((restimulus == gesture_id) | (stimulus == gesture_id))
    if idx.size == 0:
        print(f"[警告] S{subject_id} 未找到动作 {gesture_id}，跳过放大图。")
        return

    margin = int(2.0 * FS)
    start = max(0, idx[0] - margin)
    end = min(len(emg_raw), idx[-1] + margin)

    t = np.arange(start, end) / FS
    # 自动挑选该动作下能量最强的代表通道
    active_mask = restimulus[start:end] == gesture_id
    ch_rms = np.sqrt(np.mean(emg_filt[start:end][active_mask] ** 2, axis=0))
    best_ch = int(np.argmax(ch_rms))

    env = compute_emg_envelope(emg_filt[start:end, best_ch : best_ch + 1])[:, 0]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot(t, emg_filt[start:end, best_ch], color="steelblue", alpha=0.6, linewidth=0.6, label="滤波后 sEMG")
    ax1.plot(t, env, color="darkorange", linewidth=1.5, label="线性包络 (5 Hz)")

    # 用浅色阴影标出 restimulus 动作段
    in_gesture = (restimulus[start:end] == gesture_id).astype(int)
    edges = np.diff(np.concatenate([[0], in_gesture, [0]]))
    onsets = np.flatnonzero(edges == 1)
    offsets = np.flatnonzero(edges == -1)
    for k, (on, off) in enumerate(zip(onsets, offsets)):
        ax1.axvspan(t[on], t[off - 1], color="salmon", alpha=0.18, label="restimulus 动作段" if k == 0 else None)

    ax1.set_ylabel(f"幅值 (Ch {best_ch + 1})")
    ax1.set_title(f"S{subject_id} 动作 {gesture_id}（6 次重复）sEMG 波形、包络与标签对齐")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    ax2.step(t, (stimulus[start:end] == gesture_id).astype(int), where="post", linestyle="--", color="gray", label="stimulus (视觉提示)")
    ax2.step(t, in_gesture, where="post", color="crimson", linewidth=1.3, label="restimulus (校正后实际动作)")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["休息", f"动作 {gesture_id}"])
    ax2.set_xlabel("时间 (s)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_imu_segment(
    acc: np.ndarray,
    gyro: np.ndarray,
    restimulus: np.ndarray,
    subject_id: int,
    gesture_id: int,
    out_path: Path,
) -> None:
    """图 3：同一时间段的 IMU（传感器 1 的加速度计与陀螺仪三轴）曲线。"""
    idx = np.flatnonzero(restimulus == gesture_id)
    if idx.size == 0:
        return
    margin = int(2.0 * FS)
    start = max(0, idx[0] - margin)
    end = min(len(acc), idx[-1] + margin)
    t = np.arange(start, end) / FS

    fig, axes = plt.subplots(3, 1, figsize=(14, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    axis_names = ["X 轴", "Y 轴", "Z 轴"]

    for i in range(3):
        axes[0].plot(t, acc[start:end, i], linewidth=1.0, label=axis_names[i])
        axes[1].plot(t, gyro[start:end, i], linewidth=1.0, label=axis_names[i])

    axes[0].set_ylabel("加速度 (Acc)")
    axes[0].set_title(f"S{subject_id} 动作 {gesture_id} 对应时段 IMU 信号（传感器 1）")
    axes[0].legend(loc="upper right", ncol=3)
    axes[0].grid(alpha=0.3)

    axes[1].set_ylabel("角速度 (Gyro)")
    axes[1].legend(loc="upper right", ncol=3)
    axes[1].grid(alpha=0.3)

    axes[2].step(t, restimulus[start:end], where="post", color="crimson")
    axes[2].set_ylabel("restimulus")
    axes[2].set_xlabel("时间 (s)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_psd_comparison(
    emg_raw: np.ndarray,
    emg_filt: np.ndarray,
    subject_id: int,
    out_path: Path,
) -> None:
    """图 4：Welch 功率谱密度（滤波前 vs 20-450 Hz 带通 + 50 Hz 陷波后）。"""
    f_raw, p_raw = welch(emg_raw, fs=FS, nperseg=2048, axis=0)
    f_flt, p_flt = welch(emg_filt, fs=FS, nperseg=2048, axis=0)

    # 跨 12 通道求平均功率谱
    p_raw_mean = np.mean(p_raw, axis=1)
    p_flt_mean = np.mean(p_flt, axis=1)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.semilogy(f_raw, p_raw_mean + 1e-16, label="原始 sEMG", alpha=0.75)
    ax.semilogy(f_flt, p_flt_mean + 1e-16, label="滤波后 sEMG (20-450 Hz + 50 Hz 陷波)", linewidth=1.4)
    ax.axvline(EMG_BANDPASS[0], color="green", linestyle="--", alpha=0.6, label="通带边界 (20 / 450 Hz)")
    ax.axvline(EMG_BANDPASS[1], color="green", linestyle="--", alpha=0.6)
    ax.axvline(EMG_NOTCH_FREQ, color="red", linestyle=":", alpha=0.7, label="50 Hz 工频陷波")

    ax.set_xlim(0, 600)
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("功率谱密度 (PSD)")
    ax.set_title(f"S{subject_id} sEMG 平均功率谱密度（滤波前后对比）")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_activation_heatmap(
    emg_filt: np.ndarray,
    restimulus: np.ndarray,
    subject_id: int,
    out_path: Path,
) -> None:
    """图 5：动作 × 12 通道的平均 RMS 激活热力图。"""
    gestures = [int(g) for g in np.unique(restimulus) if g > 0]
    n_ch = emg_filt.shape[1]
    mat = np.zeros((len(gestures), n_ch), dtype=np.float32)

    for i, g in enumerate(gestures):
        seg = emg_filt[restimulus == g]
        mat[i] = np.sqrt(np.mean(seg ** 2, axis=0))

    # 行归一化（可选：同时保留原始幅值观感，这里直接展示原始 RMS）
    fig_h = max(5.0, len(gestures) * 0.24)
    fig, ax = plt.subplots(figsize=(9, fig_h))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(n_ch))
    ax.set_xticklabels([f"Ch{i + 1}" for i in range(n_ch)])
    ax.set_yticks(range(len(gestures)))
    ax.set_yticklabels([f"动作 {g}" for g in gestures], fontsize=8)
    ax.set_xlabel("sEMG 通道")
    ax.set_ylabel("动作类别")
    ax.set_title(f"S{subject_id} 各动作在 12 个通道上的平均 RMS 激活强度")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("RMS 幅值")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_task1(subject_id: int = 1, gesture_id: int = 1, demo: bool = False) -> None:
    setup_matplotlib()
    if demo:
        print(f"[Demo 模式] 生成受试者 S{subject_id} 模拟数据...")
        data = generate_demo_subject(subject_id=subject_id)
    else:
        print(f"正在加载受试者 S{subject_id} 数据...")
        data = load_subject_data(subject_id=subject_id)

    emg_raw = data["emg"]
    emg_filt = preprocess_emg(emg_raw)
    acc_filt = preprocess_imu(data["acc"])
    gyro_filt = preprocess_imu(data["gyro"])
    stimulus = data["stimulus"]
    restimulus = data["restimulus"]

    prefix = f"task1_S{subject_id}{'_demo' if demo else ''}"
    plot_overview(emg_filt, restimulus, subject_id, FIGURES_DIR / f"{prefix}_overview.png")
    plot_gesture_zoom(emg_raw, emg_filt, stimulus, restimulus, subject_id, gesture_id, FIGURES_DIR / f"{prefix}_gesture{gesture_id}_zoom.png")
    plot_imu_segment(acc_filt, gyro_filt, restimulus, subject_id, gesture_id, FIGURES_DIR / f"{prefix}_gesture{gesture_id}_imu.png")
    plot_psd_comparison(emg_raw, emg_filt, subject_id, FIGURES_DIR / f"{prefix}_psd.png")
    plot_activation_heatmap(emg_filt, restimulus, subject_id, FIGURES_DIR / f"{prefix}_heatmap.png")

    print(f"任务 1 图表已保存至: {FIGURES_DIR} (前缀: {prefix}_*)")


def main() -> None:
    parser = argparse.ArgumentParser(description="任务 1：原始数据可视化与实验范式对齐")
    parser.add_argument("--subject", type=int, default=1, help="受试者编号（默认 1）")
    parser.add_argument("--gesture", type=int, default=1, help="放大展示的动作编号（默认 1）")
    parser.add_argument("--demo", action="store_true", help="使用模拟数据试跑")
    args = parser.parse_args()
    run_task1(subject_id=args.subject, gesture_id=args.gesture, demo=args.demo)


if __name__ == "__main__":
    main()
