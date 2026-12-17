"""
自动下载并解压 NinaPro DB7 预处理数据集（Subject_1.zip ~ Subject_22.zip）。
使用系统 curl.exe 支持断点续传与重试，解压后自动删除 .zip 以节省磁盘空间。

用法：
    python src/download_db7.py --subjects 1 21          # 下载指定受试者
    python src/download_db7.py --all --workers 3        # 3 路并发下载全部 22 名受试者
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import zipfile
from pathlib import Path
from typing import List

from config import ALL_SUBJECTS, DATA_DIR

BASE_URL = "https://ninapro.hevs.ch/files/DB7_Preproc/Subject_{sid}.zip"


def is_subject_extracted(sid: int, data_dir: Path = DATA_DIR) -> bool:
    """检查该受试者是否已解压出至少一个 .mat 文件。"""
    subj_dir = data_dir / f"Subject_{sid}"
    if subj_dir.exists() and list(subj_dir.rglob("*.mat")):
        return True
    if list(data_dir.rglob(f"S{sid}_E*_A*.mat")):
        return True
    return False


def download_and_extract_subject(sid: int, data_dir: Path = DATA_DIR, keep_zip: bool = False, quiet: bool = False) -> bool:
    data_dir.mkdir(parents=True, exist_ok=True)
    if is_subject_extracted(sid, data_dir):
        print(f"[跳过] Subject_{sid} 已存在 .mat 文件。", flush=True)
        return True

    url = BASE_URL.format(sid=sid)
    zip_path = data_dir / f"Subject_{sid}.zip"
    extract_dir = data_dir / f"Subject_{sid}"

    print(f"[下载] Subject_{sid}: {url}", flush=True)
    cmd = [
        "curl.exe",
        "-L",
        "-C", "-",
        "--retry", "5",
        "--retry-delay", "5",
        "--fail",
    ]
    if quiet:
        cmd.append("-sS")
    cmd.extend(["-o", str(zip_path), url])

    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"[失败] Subject_{sid} 下载失败 (exit={res.returncode})", flush=True)
        return False

    print(f"[解压] {zip_path.name} -> {extract_dir}", flush=True)
    try:
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except Exception as e:
        print(f"[失败] Subject_{sid} 解压出错: {e}", flush=True)
        return False

    if not keep_zip and zip_path.exists():
        zip_path.unlink()
        print(f"[清理] 已删除 {zip_path.name}", flush=True)

    mats = list(extract_dir.rglob("*.mat"))
    print(f"[完成] Subject_{sid} 共解压 {len(mats)} 个 .mat 文件: {[m.name for m in mats]}", flush=True)
    return len(mats) > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并解压 NinaPro DB7 数据集")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="指定受试者编号列表")
    parser.add_argument("--all", action="store_true", help="下载全部 22 名受试者")
    parser.add_argument("--workers", type=int, default=1, help="并发下载数（建议 1-3）")
    parser.add_argument("--keep-zip", action="store_true", help="解压后保留 zip 压缩包")
    args = parser.parse_args()

    if args.all:
        targets: List[int] = ALL_SUBJECTS
    elif args.subjects:
        targets = args.subjects
    else:
        targets = [1, 21]

    failed = []
    if args.workers <= 1 or len(targets) == 1:
        for sid in targets:
            if not download_and_extract_subject(sid, keep_zip=args.keep_zip, quiet=False):
                failed.append(sid)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(download_and_extract_subject, sid, DATA_DIR, args.keep_zip, True): sid
                for sid in targets
            }
            for fut in as_completed(futs):
                sid = futs[fut]
                try:
                    if not fut.result():
                        failed.append(sid)
                except Exception as e:
                    print(f"[异常] Subject_{sid}: {e}", flush=True)
                    failed.append(sid)

    if failed:
        print(f"\n以下受试者下载/解压失败: {sorted(failed)}", flush=True)
        raise SystemExit(1)
    print("\n全部目标受试者下载并解压完成！", flush=True)


if __name__ == "__main__":
    main()
