"""Task 1, final: CNN + transformer EEG encoder with subject-specific heads.

Same data pipeline and session split as the midterm baseline
(ses-01..03 train, ses-04 val, ses-05 test; per-channel z-score from train only).

Ablations via flags:
  --heads subject|shared    per-subject output heads vs one shared head
  --no-transformer          CNN feature extractor + mean pooling only

Outputs go to --out (keep it under /u/<user> on Delta).
"""
import argparse, glob, json, os, re, time

import numpy as np
import torch
import torch.nn as nn

SUBJECTS = ["sub-02", "sub-03", "sub-05", "sub-09", "sub-14", "sub-15", "sub-17",
            "sub-19", "sub-20", "sub-23", "sub-24", "sub-28", "sub-29"]
SPLIT = {"train": ["ses-01", "ses-02", "ses-03"], "val": ["ses-04"], "test": ["ses-05"]}
N_CH, N_T, N_CLS = 122, 500, 20
LS = 0.1


# ---------------------------------------------------------------- data
ALIGN = "none"


def align_session(x, mode):
    """Unsupervised per-(subject, session) alignment; uses EEG only, never labels.
    zsess: per-channel z-score with this session's own statistics.
    ea:    Euclidean alignment (He & Wu 2019): X_i <- R^{-1/2} X_i, R = mean_i X_i X_i^T / T."""
    if mode == "none":
        return x
    x = x.astype(np.float64)
    x -= x.mean(axis=2, keepdims=True)                    # remove per-trial channel offsets
    if mode == "demean":
        pass                                              # per-trial channel-offset removal only
    elif mode == "zsess":
        x -= x.mean(axis=(0, 2), keepdims=True)
        x /= x.std(axis=(0, 2), keepdims=True) + 1e-6
    elif mode == "ea":
        xc = x.transpose(1, 0, 2).reshape(x.shape[1], -1); R = (xc @ xc.T) / xc.shape[1]
        R += 1e-6 * np.trace(R) / R.shape[0] * np.eye(R.shape[0])
        w, V = np.linalg.eigh(R)
        x = np.matmul((V / np.sqrt(np.maximum(w, 1e-12))) @ V.T, x)
    return x.astype(np.float32)


def load_split(root, sessions):
    xs, ys, ss = [], [], []
    for si, sub in enumerate(SUBJECTS):
        for ses in sessions:
            files = sorted(glob.glob(os.path.join(root, sub, ses, f"{sub}_{ses}_task-lowSpeed_run-*_1000Hz.npy")))
            assert len(files) == 4, f"{sub} {ses}: {len(files)} runs"
            bx = []
            for f in files:
                x = np.load(f).astype(np.float32)                 # (100, 500, 122)
                y = json.load(open(f.replace(".npy", ".json")))
                assert x.shape == (100, N_T, N_CH) and len(y) == 100
                bx.append(x.transpose(0, 2, 1))                    # -> (100, 122, 500)
                ys.append(np.asarray(y, dtype=np.int64))
                ss.append(np.full(100, si, dtype=np.int64))
            xs.append(align_session(np.concatenate(bx), ALIGN))   # one block = one subject-session (400 trials)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)


# ---------------------------------------------------------------- model
class Encoder(nn.Module):
    """Temporal conv -> spatial conv over all electrodes -> pooled tokens -> transformer."""

    def __init__(self, d=128, layers=2, heads=4, drop=0.3, use_tf=True):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, (1, 25), padding=(0, 12), bias=False),   # temporal filters, shared across electrodes
            nn.BatchNorm2d(32),
            nn.Conv2d(32, d, (N_CH, 1), bias=False),                 # spatial filter across all 122 electrodes
            nn.BatchNorm2d(d), nn.GELU(),
            nn.AvgPool2d((1, 10), (1, 10)),                          # 500 -> 50 time tokens (10 ms each)
            nn.Dropout(drop),
        )
        self.use_tf = use_tf
        if use_tf:
            self.pos = nn.Parameter(torch.zeros(1, N_T // 10, d))
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                      # x: (B, 122, 500)
        h = self.cnn(x.unsqueeze(1))            # (B, d, 1, 50)
        h = h.squeeze(2).transpose(1, 2)        # (B, 50, d)
        if self.use_tf:
            h = self.tf(h + self.pos)
        return self.norm(h.mean(1))             # (B, d)


class Model(nn.Module):
    def __init__(self, heads_mode="subject", **kw):
        super().__init__()
        self.enc = Encoder(**kw)
        d = self.enc.norm.normalized_shape[0]
        self.heads_mode = heads_mode
        n_heads = len(SUBJECTS) if heads_mode == "subject" else 1
        self.heads = nn.ModuleList([nn.Linear(d, N_CLS) for _ in range(n_heads)])

    def forward(self, x, subj):
        z = self.enc(x)
        if self.heads_mode == "shared":
            return self.heads[0](z)
        out = torch.stack([h(z) for h in self.heads], 1)        # (B, n_subj, 20)
        return out[torch.arange(len(subj), device=z.device), subj]


class FCModel(nn.Module):
    """Midterm baseline (dataset authors' ModelFC): flatten -> Linear(61000,256) -> BN -> ReLU -> Linear(256,20)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(N_CH * N_T, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, N_CLS))

    def forward(self, x, subj):
        return self.net(x)


# ---------------------------------------------------------------- train / eval
def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def augment(x, p):
    """EEG augmentation on z-scored input (B, C, T): amplitude scale, gaussian noise, channel dropout, time shift."""
    B, C, T = x.shape
    x = x * torch.empty(B, 1, 1, device=x.device).uniform_(0.9, 1.1)
    x = x + p.noise * torch.randn_like(x)
    x = x * (torch.rand(B, C, 1, device=x.device) > p.chdrop).float()
    sh = int(torch.randint(-p.shift, p.shift + 1, (1,)))
    return torch.roll(x, sh, dims=2) if sh else x


def run_epoch(model, X, Y, S, opt, sched, bs, train, dev, rng, scaler, aug=None):
    model.train(train)
    tot, correct, preds = 0.0, 0, []
    with torch.set_grad_enabled(train):
        for b in batches(len(Y), bs, train, rng):
            x = torch.from_numpy(X[b]).to(dev, non_blocking=True)
            y = torch.from_numpy(Y[b]).to(dev)
            s = torch.from_numpy(S[b]).to(dev)
            if train and aug is not None:
                x = augment(x, aug)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(x, s)
                loss = nn.functional.cross_entropy(logits, y, label_smoothing=LS if train else 0.0)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            tot += loss.item() * len(b)
            p = logits.argmax(1)
            correct += (p == y).sum().item()
            preds.append(p.cpu().numpy())
    return tot / len(Y), correct / len(Y), np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.environ.get("EEG_DATA_ROOT", "/projects/bjor/ngandotra/11785-gp-eeg"), "ds005589"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", choices=["subject", "shared"], default="subject")
    ap.add_argument("--no-transformer", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--chdrop", type=float, default=0.1)
    ap.add_argument("--shift", type=int, default=25)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--align", choices=["none", "demean", "zsess", "ea"], default="none")
    ap.add_argument("--arch", choices=["cnn_tf", "fc"], default="cnn_tf")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    global LS, ALIGN; LS = a.smooth; ALIGN = a.align
    print(f"align={ALIGN}", flush=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    Xtr, Ytr, Str = load_split(a.data, SPLIT["train"])
    Xva, Yva, Sva = load_split(a.data, SPLIT["val"])
    Xte, Yte, Ste = load_split(a.data, SPLIT["test"])
    print(f"loaded train {Xtr.shape} val {Xva.shape} test {Xte.shape} in {time.time()-t0:.0f}s", flush=True)
    assert len(Ytr) == 15600 and len(Yva) == 5200 and len(Yte) == 5200

    mean = Xtr.mean(axis=(0, 2), keepdims=True); std = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    for X in (Xtr, Xva, Xte):                               # train statistics only, in place
        X -= mean; X /= std

    if a.arch == "fc":
        model = FCModel().to(dev)
    else:
        model = Model(heads_mode=a.heads, use_tf=not a.no_transformer, d=a.d, layers=a.layers, drop=a.drop).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params:,} | heads={a.heads} transformer={not a.no_transformer}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * int(np.ceil(len(Ytr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)

    hist, best, best_ep, bad = [], -1.0, 0, 0
    ckpt = os.path.join(a.out, "best.pt")
    for ep in range(1, a.epochs + 1):
        trl, tra, _ = run_epoch(model, Xtr, Ytr, Str, opt, sched, a.bs, True, dev, rng, None, a if a.aug else None)
        val, vaa, _ = run_epoch(model, Xva, Yva, Sva, None, None, 512, False, dev, rng, None)
        hist.append(dict(epoch=ep, train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa))
        print(f"ep {ep:3d} | train {trl:.3f}/{tra:.3f} | val {val:.3f}/{vaa:.3f} | {time.time()-t0:.0f}s", flush=True)
        if vaa > best:
            best, best_ep, bad = vaa, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True); break

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    _, te_acc, preds = run_epoch(model, Xte, Yte, Ste, None, None, 512, False, dev, rng, None)
    subj = {SUBJECTS[i]: float((preds[Ste == i] == Yte[Ste == i]).mean()) for i in range(len(SUBJECTS))}
    cm = np.zeros((N_CLS, N_CLS), dtype=int)
    np.add.at(cm, (Yte, preds), 1)
    res = dict(args=vars(a), params=n_params, best_epoch=best_ep, best_val_acc=best, test_acc=te_acc,
               test_acc_per_subject=subj, history=hist, confusion=cm.tolist(), minutes=(time.time() - t0) / 60)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(f"DONE best val {best:.4f} (ep {best_ep}) | TEST {te_acc:.4f} | chance 0.05", flush=True)


if __name__ == "__main__":
    main()
