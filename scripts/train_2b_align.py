"""Task 2B: EEG -> caption retrieval by aligning EEG embeddings with (frozen) CLIP text embeddings.

Encoder = Task 1 CNN+transformer (optionally initialised from a Task 1 checkpoint and/or frozen).
Per-subject projection heads 128 -> CLIP dim, L2-normalised.
Loss = l_cos*Lcos + l_nce*L_InfoNCE(debiased) + l_kd*KL(teacher||student) + l_ce*CE
  - InfoNCE uses in-batch captions; identical captions (same image seen by another subject) are never negatives.
  - --debias: down-weights negatives whose caption is very similar to the anchor's caption (w_ij < 1).
  - KD teacher = CLIP image embedding of the viewed image vs in-batch captions.
Eval: queries = test-session EEG trials, pool = unique test-session captions (same metrics as Task 2A).
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_task1_align as T1
from train_task1_align import SUBJECTS, SPLIT, N_CLS, Encoder, load_split
from common import load_meta, retrieval_metrics, clipscore


class AlignModel(nn.Module):
    def __init__(self, dim, mlp=False, **kw):
        super().__init__()
        self.enc = Encoder(**kw)
        d = self.enc.norm.normalized_shape[0]
        mk = (lambda: nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, dim))) if mlp else (lambda: nn.Linear(d, dim))
        self.proj = nn.ModuleList([mk() for _ in SUBJECTS])
        self.heads = nn.ModuleList([nn.Linear(d, N_CLS) for _ in SUBJECTS])   # same names as Task 1 -> loadable
        self.log_tau = nn.Parameter(torch.tensor(np.log(0.07), dtype=torch.float32))

    def forward(self, x, s):
        z = self.enc(x)
        e = torch.stack([p(z) for p in self.proj], 1)[torch.arange(len(s), device=z.device), s]
        u = torch.stack([h(z) for h in self.heads], 1)[torch.arange(len(s), device=z.device), s]
        return F.normalize(e.float(), dim=-1), u


def losses(e, t, img, cid, y, u, tau, a):
    """e: EEG emb (B,d), t: caption emb (B,d), img: image emb (B,d), cid: caption id (B,), y: labels."""
    out = {}
    logits = e @ t.T / tau
    same = cid[:, None] == cid[None, :]
    eye = torch.eye(len(e), dtype=torch.bool, device=e.device)
    w = torch.ones_like(logits)
    w[same & ~eye] = 0.0                                         # duplicates of the true caption: not negatives
    if a.debias:
        tt = (t @ t.T).detach()
        off = tt[~same]
        q = torch.quantile(off.float(), 0.9) if off.numel() else torch.tensor(0.9, device=e.device)
        w = w * torch.clamp((1 - tt) / (1 - q).clamp_min(1e-4), 0, 1)
        w[eye] = 1.0
    denom = torch.logsumexp(logits + torch.log(w.clamp_min(1e-12)), dim=1)
    out["nce"] = (denom - logits.diag()).mean()
    out["cos"] = (1 - (e * t).sum(-1)).mean()
    if a.l_kd > 0:
        q_t = F.softmax((img @ t.T) / 0.01, dim=1)               # CLIP logit scale 100
        out["kd"] = F.kl_div(F.log_softmax(logits, dim=1), q_t, reduction="batchmean")
    if a.l_ce > 0:
        out["ce"] = F.cross_entropy(u.float(), y)
    total = a.l_nce * out["nce"] + a.l_cos * out["cos"] + a.l_kd * out.get("kd", 0) + a.l_ce * out.get("ce", 0)
    return total, {k: float(v) for k, v in out.items()}


@torch.no_grad()
def embed(model, X, S, dev, bs=512):
    model.eval(); outs = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(dev); s = torch.from_numpy(S[i:i + bs]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            e, _ = model(x, s)
        outs.append(e.float().cpu())
    return torch.cat(outs)


def evaluate(model, X, S, keys, cats, cache, dev):
    idx_of = {k: i for i, k in enumerate(cache["keys"])}
    pool = sorted(set(keys))
    pid = {k: j for j, k in enumerate(pool)}
    T = torch.from_numpy(cache["text"][[idx_of[k] for k in pool]])
    pcls = np.array([cache["cats"][idx_of[k]] for k in pool])
    E = embed(model, X, S, dev)
    sim = (E @ T.T).numpy()
    res, order, rank_true = retrieval_metrics(sim, np.array([pid[k] for k in keys]), cats, pcls)
    return res, sim, order, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.environ.get("EEG_DATA_ROOT", "/projects/bjor/ngandotra/11785-gp-eeg"), "ds005589"))
    ap.add_argument("--cache", required=True, help="clip_cache.npz from clip_2a.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="", help="Task 1 best.pt to initialise encoder (+ class heads)")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--mlp", action="store_true")
    ap.add_argument("--l_nce", type=float, default=1.0)
    ap.add_argument("--l_cos", type=float, default=0.0)
    ap.add_argument("--l_kd", type=float, default=0.0)
    ap.add_argument("--l_ce", type=float, default=0.0)
    ap.add_argument("--debias", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--align", choices=["none", "demean", "zsess", "ea"], default="none")
    a = ap.parse_args()
    T1.ALIGN = a.align
    print(f"align={T1.ALIGN}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    cache = dict(np.load(a.cache, allow_pickle=False))
    idx_of = {k: i for i, k in enumerate(cache["keys"])}
    data = {}
    for sp in ("train", "val", "test"):
        X, Y, S = load_split(a.data, SPLIT[sp])
        K, C, L, S2 = load_meta(SPLIT[sp])
        assert (S == S2).all() and (Y == L).all(), "metadata order mismatch"
        ok = np.array([k in idx_of for k in K])
        print(f"{sp}: {len(K)} trials, {ok.mean():.4f} with CLIP embedding", flush=True)
        data[sp] = [X[ok], Y[ok], S[ok], K[ok], C[ok]]
    mean = data["train"][0].mean(axis=(0, 2), keepdims=True); std = data["train"][0].std(axis=(0, 2), keepdims=True) + 1e-6
    for sp in data:
        data[sp][0] -= mean; data[sp][0] /= std
    overlap = len(set(data["train"][3]) & set(data["test"][3]))
    print(f"images shared between train and test sessions: {overlap} / {len(set(data['test'][3]))}", flush=True)

    model = AlignModel(dim=cache["text"].shape[1], mlp=a.mlp).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location=dev)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"init from {a.init}; new params: {[m for m in missing if not m.startswith('proj')][:5]}...", flush=True)
    if a.freeze_encoder:
        for p in model.enc.parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    print(f"trainable params {n_train:,}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    Xtr, Ytr, Str, Ktr, _ = data["train"]
    T_all = torch.from_numpy(cache["text"]).to(dev); I_all = torch.from_numpy(cache["image"]).to(dev)
    cid_tr = np.array([idx_of[k] for k in Ktr])
    steps = a.epochs * int(np.ceil(len(Ytr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)

    hist, best, best_ep, bad = [], -1, 0, 0
    ckpt = os.path.join(a.out, "best.pt")
    for ep in range(1, a.epochs + 1):
        model.train(); agg = {}
        for b in np.array_split(rng.permutation(len(Ytr)), int(np.ceil(len(Ytr) / a.bs))):
            x = torch.from_numpy(Xtr[b]).to(dev); s = torch.from_numpy(Str[b]).to(dev)
            y = torch.from_numpy(Ytr[b]).to(dev); cid = torch.from_numpy(cid_tr[b]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                e, u = model(x, s)
            loss, parts = losses(e, T_all[cid], I_all[cid], cid, y, u, model.log_tau.exp().clamp(0.01, 1.0), a)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v * len(b) / len(Ytr)
        vres, *_ = evaluate(model, *data["val"][0:1], data["val"][2], data["val"][3], data["val"][4], cache, dev)
        score = vres["classMAP"]
        hist.append(dict(epoch=ep, **{f"train_{k}": v for k, v in agg.items()},
                         val_R1=vres["R@1"], val_R5=vres["R@5"], val_classR1=vres["classR@1"], val_MAP=vres["MAP"], val_classMAP=score))
        print(f"ep {ep:3d} | " + " ".join(f"{k} {v:.3f}" for k, v in agg.items()) +
              f" | val R@5 {vres['R@5']:.4f} classR@1 {vres['classR@1']:.4f} MAP {vres['MAP']:.4f} classMAP {score:.4f} | {time.time()-t0:.0f}s", flush=True)
        if score > best:
            best, best_ep, bad = score, ep, 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True); break

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    Xte, Yte, Ste, Kte, Cte = data["test"]
    res, sim, order, pool = evaluate(model, Xte, Ste, Kte, Cte, cache, dev)
    # semantic metrics on top-1 retrieved caption
    cap = {k: c for k, c in zip(cache["keys"], cache["captions"])}
    pred = [cap[pool[j]] for j in order[:, 0]]; ref = [cap[k] for k in Kte]
    from bert_score import BERTScorer
    raw = BERTScorer(lang="en", rescale_with_baseline=False, device=dev).score(pred, ref)[2].numpy()
    resc = BERTScorer(lang="en", rescale_with_baseline=True, device=dev).score(pred, ref)[2].numpy()
    res.update(BERTScore_F1_raw=float(raw.mean()), BERTScore_F1_rescaled=float(resc.mean()),
               **{"BERTScore_success_rate_raw>0.7": float((raw > 0.7).mean())})
    pid = {k: j for j, k in enumerate(pool)}
    true_cos = sim[np.arange(len(Kte)), [pid[k] for k in Kte]]
    rand_cos = sim[np.arange(len(Kte)), rng.integers(0, len(pool), len(Kte))]
    res.update(CLIPScore_matched_mean=float(clipscore(true_cos).mean()), CLIPScore_mismatched_mean=float(clipscore(rand_cos).mean()))
    res["per_subject_R@1"] = {SUBJECTS[i]: float((np.array([pool[j] for j in order[Ste == i, 0]]) == Kte[Ste == i]).mean())
                                   for i in range(len(SUBJECTS))}
    res.update(args=vars(a), trainable_params=n_train, best_epoch=best_ep, best_val_classMAP=best,
               tau=float(model.log_tau.exp()), minutes=(time.time() - t0) / 60, history=hist)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(f"DONE test R@1 {res['R@1']:.4f} R@5 {res['R@5']:.4f} classR@1 {res['classR@1']:.4f} "
          f"MAP {res['MAP']:.4f} classMAP {res['classMAP']:.4f} (pool {res['pool_size']}, chance R@1 {res['chance_R@1']:.4f})", flush=True)


if __name__ == "__main__":
    main()
