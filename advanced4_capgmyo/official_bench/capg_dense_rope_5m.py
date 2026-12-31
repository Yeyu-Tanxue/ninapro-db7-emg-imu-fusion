import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model_compare"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_capg_leakage import SAMPLES
from capg_official import (
    OUT, SEED, SUBJECTS, TRAIN_Y, atomic_json, grid_16x8, load_subject,
    score_predictions, write_summary,
)
from fit_rope import rotate

MODEL_NAME = "dense_rope_5m"
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.05
DENSE_DROP = 0.10
ROPE_DROP = 0.10
DROP_PATH = 0.15
HEAD_DROP = 0.15
PRETRAIN_LR = 1e-3
FINETUNE_LR = 2e-4
GRAD_CLIP = 1.0
REG_TAG = f"wd{WEIGHT_DECAY}_ls{LABEL_SMOOTHING}_dd{DENSE_DROP}_rd{ROPE_DROP}_dp{DROP_PATH}_hd{HEAD_DROP}_flr{FINETUNE_LR}"


def atomic_save(obj, path: Path):
    stage = path.with_name(f"{path.name}.{os.getpid()}.part")
    torch.save(obj, stage)
    stage.replace(path)


class DenseLayer(nn.Module):
    def __init__(self, in_ch, growth, drop_rate=DENSE_DROP):
        super().__init__()
        mid = 4 * growth
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, growth, kernel_size=3, padding=1, bias=False),
            nn.Dropout(drop_rate),
        )

    def forward(self, x):
        return torch.cat((x, self.net(x)), dim=1)


class DenseBlock(nn.Module):
    def __init__(self, in_ch, n_layers, growth, drop_rate=DENSE_DROP):
        super().__init__()
        self.layers = nn.ModuleList(DenseLayer(in_ch + i * growth, growth, drop_rate) for i in range(n_layers))
        self.out_ch = in_ch + n_layers * growth

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class RoPEBlock(nn.Module):
    def __init__(self, width, heads, rows=8, cols=4, drop=ROPE_DROP, drop_path=DROP_PATH):
        super().__init__()
        assert width % heads == 0 and (width // heads) % 4 == 0
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.tokens = rows * cols
        self.drop_path = drop_path
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Sequential(nn.Linear(width, width), nn.Dropout(drop))
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(4 * width, width),
            nn.Dropout(drop),
        )
        r = torch.arange(rows).repeat_interleave(cols)
        c = torch.arange(cols).repeat(rows)
        half = self.head_dim // 4
        freq = 10000.0 ** (-torch.arange(half).float() / half)
        angles = torch.cat((torch.outer(r, freq), torch.outer(c, freq)), dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def _residual(self, update):
        if self.training and self.drop_path > 0:
            keep = 1.0 - self.drop_path
            mask = torch.rand((update.shape[0], 1, 1), device=update.device, dtype=update.dtype) < keep
            return update * mask / keep
        return update

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).reshape(-1, self.tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = self.cos.to(q.dtype), self.sin.to(q.dtype)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        y = attn.softmax(dim=-1) @ v
        x = x + self._residual(self.out(y.transpose(1, 2).reshape(-1, self.tokens, self.width)))
        return x + self._residual(self.ff(x))


class DenseRoPE5M(nn.Module):
    def __init__(self, width=256, heads=8, rope_layers=4, growth=64, db_layers=(4, 4)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.db1 = DenseBlock(64, db_layers[0], growth)
        self.trans1 = nn.Sequential(
            nn.BatchNorm2d(self.db1.out_ch),
            nn.GELU(),
            nn.Conv2d(self.db1.out_ch, 192, kernel_size=1, bias=False),
        )
        self.db2 = DenseBlock(192, db_layers[1], growth)
        self.trans2 = nn.Sequential(
            nn.BatchNorm2d(self.db2.out_ch),
            nn.GELU(),
            nn.Conv2d(self.db2.out_ch, width, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.rope = nn.Sequential(*(RoPEBlock(width, heads, rows=8, cols=4) for _ in range(rope_layers)))
        self.proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32))
        self.head = nn.Sequential(nn.LayerNorm(32 * 32), nn.Dropout(HEAD_DROP), nn.Linear(32 * 32, 8))

    def forward(self, x):
        h = self.stem(grid_16x8(x))
        h = self.trans1(self.db1(h))
        h = self.trans2(self.db2(h))
        tok = h.flatten(2).transpose(1, 2)
        tok = self.rope(tok)
        return self.head(self.proj(tok).reshape(-1, 32 * 32))


def set_deterministic():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def make_optimizer(model, lr):
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def train_loop(model, x, y, epochs, lr, batch, tag, use_bf16=True):
    model.train()
    opt = make_optimizer(model, lr)
    t0 = time.perf_counter()
    for ep in range(epochs):
        factor = 0.1 ** sum(ep >= int(round(epochs * r)) for r in (16 / 28, 24 / 28))
        for g in opt.param_groups:
            g["lr"] = lr * factor
        order = torch.randperm(len(y), device=y.device)
        loss_sum, n = 0.0, 0
        for idx in order.split(batch):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = F.cross_entropy(model(x[idx]), y[idx], label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            loss_sum += float(loss.detach().item()) * len(idx)
            n += len(idx)
        mean_loss = loss_sum / n
        assert math.isfinite(mean_loss), (tag, ep, mean_loss)
        if tag == "pretrain" or ep + 1 == epochs:
            print(f"{tag} ep {ep+1}/{epochs} lr={lr*factor:.5f} loss={mean_loss:.4f} t={time.perf_counter()-t0:.1f}s", flush=True)


@torch.inference_mode()
def predict_net(model, x, batch, use_bf16=True):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        preds = [model(c).argmax(dim=-1) for c in x.split(batch)]
    return torch.cat(preds).cpu().numpy().reshape(40, SAMPLES) + 1


def check(batch=1000, use_bf16=True):
    torch.manual_seed(SEED)
    m = DenseRoPE5M()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"DenseRoPE5M params = {n_params:,} ({n_params/1e6:.3f}M) reg={REG_TAG}", flush=True)
    x = torch.randn(8, 128)
    m.train()
    out = m(x)
    assert out.shape == (8, 8) and torch.isfinite(out).all() and out.abs().max() < 20.0, float(out.abs().max())
    F.cross_entropy(out, torch.arange(8), label_smoothing=LABEL_SMOOTHING).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    with torch.no_grad():
        torch.testing.assert_close(m(x), m(x), rtol=0, atol=0)

    blk = m.rope[0]
    q, k = torch.randn(2, blk.head_dim)
    rq = rotate(q, blk.cos[1], blk.sin[1])
    rk = rotate(k, blk.cos[10], blk.sin[10])
    dk = rotate(k, blk.cos[9], blk.sin[9])
    torch.testing.assert_close(rq.norm(), q.norm())
    torch.testing.assert_close(rq @ rk, q @ dk, atol=1e-5, rtol=1e-5)

    if torch.cuda.is_available():
        set_deterministic()
        m = m.cuda().train()
        xb = torch.randn(16, 128, device="cuda")
        yb = torch.arange(16, device="cuda") % 8
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            o = m(xb)
            assert torch.isfinite(o).all() and o.abs().max() < 20.0
            F.cross_entropy(o, yb, label_smoothing=LABEL_SMOOTHING).backward()
        nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        print("CUDA deterministic regularized 1-step forward/backward check passed", flush=True)
    print("DenseRoPE5M check passed", flush=True)


def run(epochs, batch, use_bf16):
    set_deterministic()
    torch.set_num_threads(2)
    assert torch.cuda.is_available(), "CUDA required"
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

    model = DenseRoPE5M().cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_NAME} params={n_params} mean={mean:.6f} std={std:.6f} epochs={epochs} bs={batch} bf16={use_bf16} reg={REG_TAG}", flush=True)
    pt_path = OUT / f"{MODEL_NAME}_pretrained.pt"
    if pt_path.is_file():
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        assert (ckpt["epochs"], ckpt["batch"], ckpt["bf16"], ckpt["reg"], ckpt["params"]) == (epochs, batch, use_bf16, REG_TAG, n_params)
        assert math.isclose(ckpt["mean"], mean, rel_tol=1e-6, abs_tol=1e-8) and math.isclose(ckpt["std"], std, rel_tol=1e-6)
        pretrained = ckpt["weights"]
        print(f"Loaded cached pretrain {pt_path}", flush=True)
    else:
        train_loop(model, x_all.flatten(0, 1), y_one.repeat(len(SUBJECTS)), epochs, PRETRAIN_LR, batch, "pretrain", use_bf16)
        pretrained = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        atomic_save(dict(weights=pretrained, epochs=epochs, batch=batch, bf16=use_bf16, reg=REG_TAG, params=n_params, mean=mean, std=std), pt_path)

    rows, train_accs = [], []
    subj_dir = OUT / f"{MODEL_NAME}_subjects"
    subj_dir.mkdir(exist_ok=True)
    for i, s in enumerate(SUBJECTS):
        s_file = subj_dir / f"s{s:02d}.json"
        if s_file.is_file():
            srec = json.loads(s_file.read_text(encoding="utf-8"))
            if (srec.get("subject"), srec.get("epochs"), srec.get("batch"), srec.get("bf16"), srec.get("reg"), len(srec.get("rows", []))) == (s, epochs, batch, use_bf16, REG_TAG, 3):
                rows.extend(srec["rows"])
                train_accs.append(srec["clean_train_acc"])
                continue
        torch.manual_seed(SEED + s)
        torch.cuda.manual_seed_all(SEED + s)
        model.load_state_dict(pretrained)
        train_loop(model, x_all[i], y_one, epochs, FINETUNE_LR, batch, f"s{s:02d}", use_bf16)
        tr_pred = predict_net(model, x_all[i], batch, use_bf16).ravel() - 1
        clean_train_acc = float((tr_pred == TRAIN_Y).mean())
        xte = torch.from_numpy((tests[s] - mean) / std).cuda()
        pred = predict_net(model, xte, batch, use_bf16)
        srows = score_predictions(s, "exp1_full", MODEL_NAME, pred)
        atomic_json(s_file, dict(subject=s, epochs=epochs, batch=batch, bf16=use_bf16, reg=REG_TAG, clean_train_acc=clean_train_acc, rows=srows))
        rows.extend(srows)
        train_accs.append(clean_train_acc)
        print(f"  {MODEL_NAME} S{s:02d}: train={clean_train_acc:.4f} test={[round(r['accuracy'], 4) for r in srows]}", flush=True)

    atomic_json(OUT / f"{MODEL_NAME}_rows.json", dict(
        kind=MODEL_NAME, params=n_params, mean=mean, std=std, epochs=epochs, batch=batch,
        bf16=use_bf16, reg=REG_TAG, mean_clean_train_acc=float(np.mean(train_accs)), rows=rows,
    ))
    print(f"exp1_full  {MODEL_NAME:14s} clean_train={100*np.mean(train_accs):.2f}%  (n={len(train_accs)})", flush=True)
    for frames in (1, 40, 150):
        sub = [r for r in rows if r["frames"] == frames]
        corr, tot = sum(r["correct"] for r in sub), sum(r["total"] for r in sub)
        print(f"exp1_full  {MODEL_NAME:14s} {frames:3d}ms  acc={100*corr/tot:.2f}%  (n={len(sub)})", flush=True)
    write_summary()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "run"))
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check(batch=args.batch, use_bf16=not args.fp32)
    if args.task == "run":
        run(args.epochs, args.batch, use_bf16=not args.fp32)


if __name__ == "__main__":
    main()
