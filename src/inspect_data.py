"""
快速检查 NinaPro DB7 的单个 .mat 文件结构。
用法：
    python src/inspect_data.py --file data/DB7/S1_E1_A1.mat
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat


def inspect_mat_file(mat_path: Path) -> None:
    if not mat_path.exists():
        raise FileNotFoundError(f"未找到文件: {mat_path}")

    print(f"=== 正在检查: {mat_path} ===")
    data = loadmat(str(mat_path))

    for key, val in data.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(val)
        info = f"  {key:<15} shape={str(arr.shape):<16} dtype={str(arr.dtype):<10}"
        if arr.size <= 5:
            info += f" value={arr.ravel().tolist()}"
        elif key in ("stimulus", "restimulus", "repetition", "rerepetition"):
            uniq = np.unique(arr)
            info += f" unique({len(uniq)})={uniq[:15].tolist()}{'...' if len(uniq) > 15 else ''}"
        else:
            info += f" min={np.nanmin(arr):.4g}, max={np.nanmax(arr):.4g}, nan={np.isnan(arr).sum()}"
        print(info)

    if "emg" in data:
        n_samples = data["emg"].shape[0]
        print(f"\n按 2000 Hz 估算时长: {n_samples / 2000.0:.1f} 秒 ({n_samples / 120000.0:.2f} 分钟)")


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 NinaPro DB7 .mat 文件结构")
    parser.add_argument("--file", type=Path, required=True, help=".mat 文件路径")
    args = parser.parse_args()
    inspect_mat_file(args.file)


if __name__ == "__main__":
    main()
