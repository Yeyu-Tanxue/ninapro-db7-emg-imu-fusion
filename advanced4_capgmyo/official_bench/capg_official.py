import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model_compare"))

from audit_capg_leakage import KEYS, SAMPLES, read_trials
from experiment import CAPG_TEST
from fit_capg_instantaneous import VOTE_FRAMES, vote
from fit_rope import rotate

OUT = Path(__file__).resolve().parent / "capg_results"
SUBJECTS = list(range(1, 19))
TRIALS = np.asarray(KEYS)
HOLDOUT = np.isin(TRIALS[:, 1], CAPG_TEST)
TRAIN_Y = np.repeat(TRIALS[~HOLDOUT, 0] - 1, SAMPLES)
TEST_Y = TRIALS[HOLDOUT, :1]
SEED = 1127
DOWNSAMPLE = 9
WIDTH, HEAD_DIM, TOKENS = 48, 16, 32
XGB_PARAMS = dict(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    max_bin=64,
    tree_method="hist",
    objective="multi:softprob",
    n_jobs=3,
)


def atomic_json(path: Path, payload):
    stage = path.with_name(f"{path.name}.{os.getpid()}.part")
    stage.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stage.replace(path)


def grid_16x8(x):
    return x.reshape(-1, 1, 16, 8)


class ConvNeXtBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.dw = nn.Conv2d(WIDTH, WIDTH, kernel_size=5, padding=2, groups=WIDTH)
        self.pw = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        self.scale = nn.Parameter(torch.full((WIDTH,), 0.01))

    def forward(self, x):
        h = self.dw(x).permute(0, 2, 3, 1)
        return x + (self.pw(h) * self.scale).permute(0, 3, 1, 2)


class RoFormerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = WIDTH // HEAD_DIM
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        row = torch.arange(8).repeat_interleave(4)
        col = torch.arange(4).repeat(8)
        freq = 10000.0 ** (-torch.arange(4).float() / 4)
        angles = torch.cat((torch.outer(row, freq), torch.outer(col, freq)), dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).reshape(-1, TOKENS, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, self.cos, self.sin), rotate(k, self.cos, self.sin)
        attn = (q @ k.transpose(-2, -1)) * (HEAD_DIM ** -0.5)
        y = attn.softmax(dim=-1) @ v
        x = x + self.out(y.transpose(1, 2).reshape(-1, TOKENS, WIDTH))
        return x + self.ff(x)


class SpatialNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.stem = nn.Conv2d(1, WIDTH, kernel_size=2, stride=2)
        self.blocks = nn.Sequential(*(ConvNeXtBlock() if kind == "convnext" else RoFormerBlock() for _ in range(2)))
        self.head = nn.Sequential(nn.LayerNorm(TOKENS * WIDTH), nn.Linear(TOKENS * WIDTH, 8))

    def forward(self, x):
        x = self.stem(grid_16x8(x))
        x = self.blocks(x).flatten(2).transpose(1, 2) if self.kind == "convnext" else self.blocks(x.flatten(2).transpose(1, 2))
        return self.head(x.reshape(-1, TOKENS * WIDTH))


def load_subject(subject):
    frames = read_trials(subject).astype(np.float32)
    return frames[~HOLDOUT].reshape(-1, 128), frames[HOLDOUT].reshape(-1, 128)


def score_predictions(subject, regime, model_name, pred_1to8):
    assert pred_1to8.shape == (40, SAMPLES)
    rows = []
    for w in VOTE_FRAMES:
        voted = vote(pred_1to8, w)
        correct = int((voted == TEST_Y).sum())
        rows.append(dict(regime=regime, model=model_name, subject=subject, frames=w,
                         correct=correct, total=int(voted.size), accuracy=correct / voted.size))
    return rows


def run_classical_subject(args):
    subject, skip_xgb, xgb_device = args
    xtr, xte = load_subject(subject)
    mean = float(xtr.mean(dtype=np.float64))
    std = float(xtr.std(dtype=np.float64))
    assert std > 0 and math.isfinite(std)
    ztr = (xtr - mean) / std
    zte = (xte - mean) / std
    rows = []
    if not skip_xgb:
        from xgboost import XGBClassifier

    for regime, step in (("exp1_full", 1), ("exp2_ds9", DOWNSAMPLE)):
        if step == 1:
            atr, ytr = ztr, TRAIN_Y
        else:
            atr = ztr.reshape(40, SAMPLES, 128)[:, ::step, :].reshape(-1, 128)
            expected_per_trial = (SAMPLES + step - 1) // step
            ytr = np.repeat(TRIALS[~HOLDOUT, 0] - 1, expected_per_trial)
            assert len(atr) == len(ytr) == 40 * expected_per_trial
        lda = LinearDiscriminantAnalysis().fit(atr, ytr)
        rows.extend(score_predictions(subject, regime, "LDA", (lda.predict(zte) + 1).reshape(40, SAMPLES)))
        if not skip_xgb:
            params = dict(XGB_PARAMS, device=xgb_device, random_state=SEED + subject)
            if xgb_device == "cuda":
                params.pop("n_jobs", None)
            clf = XGBClassifier(**params)
            clf.fit(atr, ytr)
            rows.extend(score_predictions(subject, regime, "XGBoost", (clf.predict(zte) + 1).reshape(40, SAMPLES)))
    print(f"Capg classical S{subject:02d} done", flush=True)
    return rows


def train_epoch_loop(model, x, y, epochs, lr, batch, tag):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(epochs):
        factor = 0.1 ** sum(ep >= int(round(epochs * r)) for r in (16 / 28, 24 / 28))
        opt.param_groups[0]["lr"] = lr * factor
        order = torch.randperm(len(y), device=y.device)
        loss_sum = 0.0
        n = 0
        for idx in order.split(batch):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach().item()) * len(idx)
            n += len(idx)
        mean_loss = loss_sum / n
        assert math.isfinite(mean_loss), (tag, ep, mean_loss)
        if tag == "pretrain" or ep + 1 == epochs:
            print(f"{tag} ep {ep+1}/{epochs} lr={lr*factor:.5f} loss={mean_loss:.4f} t={time.perf_counter()-t0:.1f}s", flush=True)


@torch.inference_mode()
def predict_net(model, x, batch):
    model.eval()
    return (torch.cat([model(c).argmax(dim=-1) for c in x.split(batch)]).cpu().numpy().reshape(40, SAMPLES) + 1)


def set_deterministic():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def run_neural(kind, epochs, batch):
    set_deterministic()
    torch.set_num_threads(2)
    assert torch.cuda.is_available(), "CUDA required for neural run"
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    train_arr = np.empty((len(SUBJECTS), len(TRAIN_Y), 128), dtype=np.float32)
    tests = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (s, (tr, te)) in enumerate(zip(SUBJECTS, pool.map(load_subject, SUBJECTS))):
            train_arr[i] = tr
            tests[s] = te
    mean = float(train_arr.mean(dtype=np.float64))
    std = float(train_arr.std(dtype=np.float64))
    assert std > 0 and math.isfinite(std)
    x_all = torch.from_numpy((train_arr - mean) / std).cuda()
    y_one = torch.from_numpy(TRAIN_Y).cuda()

    model = SpatialNet(kind).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Capg {kind} params={n_params} mean={mean:.6f} std={std:.6f} epochs={epochs} bs={batch}", flush=True)
    pt_path = OUT / f"{kind}_pretrained.pt"
    if pt_path.is_file():
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        assert ckpt["epochs"] == epochs and ckpt["batch"] == batch
        pretrained = ckpt["weights"]
        print(f"Loaded cached pretrain {pt_path}", flush=True)
    else:
        train_epoch_loop(model, x_all.flatten(0, 1), y_one.repeat(len(SUBJECTS)), epochs, 0.003, batch, "pretrain")
        pretrained = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(dict(weights=pretrained, epochs=epochs, batch=batch, mean=mean, std=std), pt_path)

    rows = []
    subj_dir = OUT / f"{kind}_subjects"
    subj_dir.mkdir(exist_ok=True)
    for i, s in enumerate(SUBJECTS):
        s_file = subj_dir / f"s{s:02d}.json"
        if s_file.is_file():
            srec = json.loads(s_file.read_text(encoding="utf-8"))
            if srec.get("epochs") == epochs and srec.get("batch") == batch:
                rows.extend(srec["rows"])
                continue
        torch.manual_seed(SEED + s)
        torch.cuda.manual_seed_all(SEED + s)
        model.load_state_dict(pretrained)
        train_epoch_loop(model, x_all[i], y_one, epochs, 0.001, batch, f"s{s:02d}")
        xte = torch.from_numpy((tests[s] - mean) / std).cuda()
        pred = predict_net(model, xte, batch)
        srows = score_predictions(s, "exp1_full", kind, pred)
        atomic_json(s_file, dict(subject=s, epochs=epochs, batch=batch, rows=srows))
        rows.extend(srows)
        print(f"  {kind} S{s:02d}: {[round(r['accuracy'], 4) for r in srows]}", flush=True)

    atomic_json(OUT / f"{kind}_rows.json", dict(kind=kind, params=n_params, mean=mean, std=std, epochs=epochs, batch=batch, rows=rows))
    return rows


def check(use_cuda=True):
    torch.manual_seed(SEED)
    x = torch.arange(128.0)[None, :]
    g = grid_16x8(x)
    assert g.shape == (1, 1, 16, 8) and g[0, 0, 1, 2] == 10.0
    blk = RoFormerBlock()
    q, k = torch.randn(2, HEAD_DIM)
    rq = rotate(q, blk.cos[1], blk.sin[1])
    rk = rotate(k, blk.cos[10], blk.sin[10])
    dk = rotate(k, blk.cos[9], blk.sin[9])
    torch.testing.assert_close(rq.norm(), q.norm())
    torch.testing.assert_close(rq @ rk, q @ dk, atol=1e-5, rtol=1e-5)
    for kind in ("convnext", "roformer"):
        m = SpatialNet(kind)
        out = m(torch.randn(8, 128))
        assert out.shape == (8, 8) and out.abs().max() < 20.0, (kind, float(out.abs().max()))
        F.cross_entropy(out, torch.arange(8)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    if use_cuda and torch.cuda.is_available():
        set_deterministic()
        for kind in ("convnext", "roformer"):
            m = SpatialNet(kind).cuda()
            out = m(torch.randn(16, 128, device="cuda"))
            assert out.abs().max() < 20.0 and torch.isfinite(out).all()
            F.cross_entropy(out, torch.arange(16, device="cuda") % 8).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        print("CUDA deterministic 1-step forward/backward check passed", flush=True)
    print("Capg official [16,8] grid, 2D-RoPE (row+2,col+1) identity, activation scale & grads verified", flush=True)


def write_summary():
    all_rows = []
    classical = "classical_rows.json" if (OUT / "classical_rows.json").is_file() else "classical_lda_only_rows.json"
    for name in (classical, "convnext_rows.json", "roformer_rows.json", "dense_rope_5m_rows.json"):
        p = OUT / name
        if p.is_file():
            all_rows.extend(json.loads(p.read_text(encoding="utf-8"))["rows"])
    if not all_rows:
        return
    groups = sorted({(r["regime"], r["model"], r["frames"]) for r in all_rows})
    summary = []
    for regime, model, frames in groups:
        sub = [r for r in all_rows if r["regime"] == regime and r["model"] == model and r["frames"] == frames]
        subj_ids = [r["subject"] for r in sub]
        assert len(subj_ids) == len(set(subj_ids)), (regime, model, frames, subj_ids)
        corr, tot = sum(r["correct"] for r in sub), sum(r["total"] for r in sub)
        summary.append(dict(regime=regime, model=model, frames=frames, subjects=len(sub),
                            correct=corr, total=tot, accuracy=corr / tot))
    out_csv = OUT / "summary.csv"
    stage = out_csv.with_name(f"{out_csv.name}.{os.getpid()}.part")
    with stage.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    stage.replace(out_csv)
    atomic_json(OUT / "summary.json", summary)
    for r in summary:
        print(f"{r['regime']:10s} {r['model']:10s} {r['frames']:3d}ms  acc={100*r['accuracy']:.2f}%  (n={r['subjects']})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "classical", "convnext", "roformer", "summarize"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--skip-xgb", action="store_true")
    p.add_argument("--xgb-device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.task != "summarize":
        check(use_cuda=(args.task != "classical"))
    if args.task == "check":
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if args.task == "classical":
        if args.xgb_device == "cuda" and args.workers > 1:
            p.error("Use --workers 1 with --xgb-device cuda")
        rows = []
        if args.workers == 1:
            for s in SUBJECTS:
                rows.extend(run_classical_subject((s, args.skip_xgb, args.xgb_device)))
        else:
            import multiprocessing as mp
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
                for r in pool.map(run_classical_subject, [(s, args.skip_xgb, args.xgb_device) for s in SUBJECTS]):
                    rows.extend(r)
        fname = "classical_lda_only_rows.json" if args.skip_xgb else "classical_rows.json"
        atomic_json(OUT / fname, dict(rows=rows))
    elif args.task in ("convnext", "roformer"):
        run_neural(args.task, args.epochs, args.batch)
    write_summary()


if __name__ == "__main__":
    main()
