"""
高阶目标 1 - 子目标 2（深度学习融合 F6）：门控双分支 1D-CNN (Gated Dual-Branch CNN)。

网络结构：
- EMG 分支：输入 [B, 12, 400]（200 ms @ 2000 Hz），3 层 1D-Conv + BN + ReLU + MaxPool + GAP -> 128 维
- IMU 分支：输入 [B, 108, 20]（200 ms @ 100 Hz，ACC+GYRO+MAG），2 层 1D-Conv + BN + ReLU + GAP -> 128 维
- 门控融合层：g = sigmoid(W[h_emg; h_imu])，h = g * h_emg + (1 - g) * h_imu
  其中 g 的均值直接表示每个样本上模型分配给 EMG 的注意力权重，(1 - g) 为分配给 IMU 的权重，
  结果自动保存至 results/advanced1/tables/xai_cnn_gate_weights.csv 供子目标 3 可解释分析交叉验证。

防泄漏保证：
- 仅使用训练重复 {1, 3, 4} 拟合参数，使用训练重复 {6} 作为验证集进行早停与学习率调度；
- 测试重复 {2, 5} 全程不参与训练、归一化与早停决策。

用法：
    F:\pytorch_env\python.exe src/deep_fusion.py --subjects 1 21
    F:\pytorch_env\python.exe src/deep_fusion.py --resume
"""

import argparse
import gc
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from adv_common import (
    ADV1_TABLES_DIR,
    SIGNALS_CACHE_DIR,
    compute_metrics,
    list_cached_subjects,
    load_cached_signals,
    paired_wilcoxon_table,
    subject_group_label,
)
from config import RANDOM_STATE, TEST_REPS, TRAIN_REPS
from fusion_compare import plot_fusion_figures


def set_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WindowSignalDataset(Dataset):
    """按窗口起始索引动态切窗，避免将所有重叠窗口展开到内存中。"""

    def __init__(
        self,
        emg: np.ndarray,
        imu_ds: np.ndarray,
        win_starts: np.ndarray,
        labels_idx: np.ndarray,
        window_samples: int,
        imu_ds_factor: int,
        emg_mean: np.ndarray,
        emg_std: np.ndarray,
        imu_mean: np.ndarray,
        imu_std: np.ndarray,
    ):
        self.emg = emg
        self.imu_ds = imu_ds
        self.win_starts = win_starts
        self.labels = labels_idx.astype(np.int64)
        self.win_emg = int(window_samples)
        self.ds_factor = int(imu_ds_factor)
        self.win_imu = int(window_samples // imu_ds_factor)
        self.emg_mean = emg_mean.astype(np.float32)
        self.emg_std = emg_std.astype(np.float32)
        self.imu_mean = imu_mean.astype(np.float32)
        self.imu_std = imu_std.astype(np.float32)

    def __len__(self) -> int:
        return len(self.win_starts)

    def __getitem__(self, idx: int):
        s = int(self.win_starts[idx])
        e_seg = self.emg[s : s + self.win_emg].astype(np.float32)
        e_seg = (e_seg - self.emg_mean) / self.emg_std

        si = s // self.ds_factor
        i_seg = self.imu_ds[si : si + self.win_imu].astype(np.float32)
        if len(i_seg) < self.win_imu:
            pad = np.repeat(i_seg[-1:], self.win_imu - len(i_seg), axis=0)
            i_seg = np.vstack([i_seg, pad])
        i_seg = (i_seg - self.imu_mean) / self.imu_std

        # 返回 [C, T]
        return (
            torch.from_numpy(e_seg.T.copy()),
            torch.from_numpy(i_seg.T.copy()),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class GatedDualBranchCNN(nn.Module):
    def __init__(self, emg_ch: int, imu_ch: int, n_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.emg_net = nn.Sequential(
            nn.Conv1d(emg_ch, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.imu_net = nn.Sequential(
            nn.Conv1d(imu_ch, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x_emg: torch.Tensor, x_imu: torch.Tensor):
        h_emg = self.emg_net(x_emg).squeeze(-1)
        h_imu = self.imu_net(x_imu).squeeze(-1)
        g = self.gate(torch.cat([h_emg, h_imu], dim=1))
        h = g * h_emg + (1.0 - g) * h_imu
        logits = self.classifier(h)
        return logits, g


def compute_channel_stats_from_windows(
    sig: np.ndarray, starts: np.ndarray, win_len: int, max_windows: int = 2000
) -> Tuple[np.ndarray, np.ndarray]:
    """仅基于训练窗口估计逐通道均值与标准差（防止测试集泄漏）。"""
    rng = np.random.default_rng(RANDOM_STATE)
    if len(starts) > max_windows:
        chosen = rng.choice(starts, size=max_windows, replace=False)
    else:
        chosen = starts
    chunks = [sig[int(s) : int(s) + win_len].astype(np.float32) for s in chosen]
    arr = np.concatenate(chunks, axis=0)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0) + 1e-6
    return mean, std


def train_eval_subject_cnn(
    sid: int,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 128,
    patience: int = 6,
    use_mag: bool = True,
) -> Tuple[dict, List[dict]]:
    cached = load_cached_signals(sid, SIGNALS_CACHE_DIR)
    emg = cached["emg"]
    imu_ds = cached["imu_ds"] if use_mag else cached["imu_ds"][:, :72]
    ds_factor = int(cached["imu_ds_factor"])
    win_samples = int(cached["window_samples"])
    starts = cached["win_starts"]
    y_raw = cached["y"]
    rep = cached["rep"]

    # 严格防泄漏划分：rep {1,3,4} 训练，{6} 早停验证，{2,5} 测试
    tr_mask = np.isin(rep, [1, 3, 4])
    va_mask = np.isin(rep, [6])
    te_mask = np.isin(rep, TEST_REPS)
    assert not np.any(tr_mask & te_mask) and not np.any(va_mask & te_mask), "检测到训练/验证与测试重复重叠！"

    classes = np.unique(y_raw[np.isin(rep, TRAIN_REPS)])
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    # 过滤测试集中极少数可能未在训练集中出现的标签（通常为空）
    valid_te = te_mask & np.isin(y_raw, classes)

    y_tr = np.array([cls_to_idx[int(c)] for c in y_raw[tr_mask]], dtype=np.int64)
    y_va = np.array([cls_to_idx[int(c)] for c in y_raw[va_mask]], dtype=np.int64)
    y_te_orig = y_raw[valid_te]
    y_te = np.array([cls_to_idx[int(c)] for c in y_te_orig], dtype=np.int64)

    emg_mean, emg_std = compute_channel_stats_from_windows(emg, starts[tr_mask], win_samples)
    imu_mean, imu_std = compute_channel_stats_from_windows(imu_ds, starts[tr_mask] // ds_factor, win_samples // ds_factor)

    ds_tr = WindowSignalDataset(emg, imu_ds, starts[tr_mask], y_tr, win_samples, ds_factor, emg_mean, emg_std, imu_mean, imu_std)
    ds_va = WindowSignalDataset(emg, imu_ds, starts[va_mask], y_va, win_samples, ds_factor, emg_mean, emg_std, imu_mean, imu_std)
    ds_te = WindowSignalDataset(emg, imu_ds, starts[valid_te], y_te, win_samples, ds_factor, emg_mean, emg_std, imu_mean, imu_std)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=256, shuffle=False, num_workers=0)

    set_seed(RANDOM_STATE + sid)
    model = GatedDualBranchCNN(emg_ch=emg.shape[1], imu_ch=imu_ds.shape[1], n_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_va_loss = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for xb_e, xb_i, yb in dl_tr:
            xb_e, xb_i, yb = xb_e.to(device), xb_i.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb_e, xb_i)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        va_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for xb_e, xb_i, yb in dl_va:
                xb_e, xb_i, yb = xb_e.to(device), xb_i.to(device), yb.to(device)
                logits, _ = model(xb_e, xb_i)
                va_loss += float(criterion(logits, yb).item()) * len(yb)
                n_va += len(yb)
        va_loss /= max(n_va, 1)

        if va_loss < best_va_loss - 1e-4:
            best_va_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    t_train = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # 测试集推理与门控权重采集
    model.eval()
    preds_idx, gates_emg = [], []
    t1 = time.time()
    with torch.no_grad():
        for xb_e, xb_i, _ in dl_te:
            xb_e, xb_i = xb_e.to(device), xb_i.to(device)
            logits, g = model(xb_e, xb_i)
            preds_idx.append(logits.argmax(dim=1).cpu().numpy())
            gates_emg.append(g.mean(dim=1).cpu().numpy())
    t_infer = time.time() - t1

    y_pred_orig = classes[np.concatenate(preds_idx)]
    g_emg_all = np.concatenate(gates_emg)
    acc, f1 = compute_metrics(y_te_orig, y_pred_orig)
    grp = subject_group_label(sid)

    res_row = {
        "subject_id": sid,
        "group": grp,
        "method": "F6_GatedCNN",
        "accuracy": acc,
        "macro_f1": f1,
        "train_sec": round(t_train, 2),
        "infer_sec": round(t_infer, 4),
        "infer_ms_per_win": round(t_infer * 1000.0 / max(len(y_te_orig), 1), 4),
    }

    # 按动作统计平均 EMG 门控权重（供子目标 3 可解释分析）
    gate_rows = []
    for c in np.unique(y_te_orig):
        m = y_te_orig == c
        gate_rows.append({
            "subject_id": sid,
            "group": grp,
            "gesture": int(c),
            "emg_gate_mean": float(g_emg_all[m].mean()),
            "emg_gate_std": float(g_emg_all[m].std()),
            "imu_gate_mean": float(1.0 - g_emg_all[m].mean()),
            "n_windows": int(m.sum()),
        })

    del cached, emg, imu_ds, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return res_row, gate_rows


def merge_into_fusion_results(cnn_df: pd.DataFrame) -> None:
    """将 F6_GatedCNN 结果合并进 fusion_results.csv，并更新统计检验与对比图。"""
    fusion_csv = ADV1_TABLES_DIR / "fusion_results.csv"
    if fusion_csv.exists():
        base = pd.read_csv(fusion_csv)
        base = base[base["method"] != "F6_GatedCNN"]
        merged = pd.concat([base, cnn_df], ignore_index=True)
    else:
        merged = cnn_df.copy()
    merged.to_csv(fusion_csv, index=False, encoding="utf-8-sig")

    stats_list = []
    for metric in ("accuracy", "macro_f1"):
        t = paired_wilcoxon_table(merged, group_col="method", baseline_name="F0_EarlyConcat", value_col=metric, intact_only=True)
        if not t.empty:
            stats_list.append(t)
    if stats_list:
        pd.concat(stats_list, ignore_index=True).to_csv(
            ADV1_TABLES_DIR / "fusion_wilcoxon_stats.csv", index=False, encoding="utf-8-sig"
        )
    plot_fusion_figures(merged)


def main() -> None:
    parser = argparse.ArgumentParser(description="高阶目标1-子目标2：门控双分支 CNN (F6)")
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-mag", action="store_true", help="IMU 分支仅使用 ACC+GYRO (72 轴)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    targets = args.subjects if args.subjects else list_cached_subjects(SIGNALS_CACHE_DIR)
    if not targets:
        raise FileNotFoundError("未找到连续信号缓存，请先运行 python src/cache_features.py --all --signals")

    cnn_csv = ADV1_TABLES_DIR / "fusion_f6_cnn_results.csv"
    gate_csv = ADV1_TABLES_DIR / "xai_cnn_gate_weights.csv"

    rows, gate_rows = [], []
    done_sids = set()
    if args.resume and cnn_csv.exists():
        prev = pd.read_csv(cnn_csv)
        rows = prev.to_dict("records")
        done_sids = set(prev["subject_id"].unique().tolist())
        if gate_csv.exists():
            gate_rows = pd.read_csv(gate_csv).to_dict("records")
        print(f"[断点续跑] 已加载 {len(done_sids)} 名已完成受试者。", flush=True)

    for sid in tqdm(targets, desc="门控 CNN 训练"):
        if sid in done_sids:
            continue
        r, g = train_eval_subject_cnn(
            sid, device=device, epochs=args.epochs, batch_size=args.batch_size, use_mag=(not args.no_mag)
        )
        rows.append(r)
        gate_rows.extend(g)
        print(
            f"  [S{sid}] F6_GatedCNN acc={r['accuracy']*100:.2f}%, macro_f1={r['macro_f1']*100:.2f}% "
            f"(train={r['train_sec']:.1f}s, infer={r['infer_ms_per_win']:.3f}ms/win)",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(cnn_csv, index=False, encoding="utf-8-sig")
        pd.DataFrame(gate_rows).to_csv(gate_csv, index=False, encoding="utf-8-sig")

    cnn_df = pd.DataFrame(rows)
    print("\n=== F6 门控双分支 CNN 汇总（%）===")
    print((cnn_df.groupby("group")[["accuracy", "macro_f1"]].agg(["mean", "std"]) * 100).round(2))

    merge_into_fusion_results(cnn_df)
    print(f"F6 结果已合并至 fusion_results.csv，门控权重已保存至 {gate_csv}", flush=True)


if __name__ == "__main__":
    main()
