"""Task 2B with CLIP text-encoder fine-tuning strategies (writeup Sec. 5.5.7), trained jointly with the EEG side.

Same data, losses, model selection (val class-aware MAP) and metrics as train_2b_align.py. The only change is
that caption embeddings come from a live CLIP text encoder whose trainable part is set by --clip:
  frozen : nothing in CLIP is trained (control; reproduces the cached-embedding setup)
  last1  : last text-transformer layer + final layer norm + text projection unfrozen
  last2  : last two layers + final layer norm + text projection unfrozen
  lora   : LoRA (rank --lora_r) on the q/v projections of every text-encoder layer, everything else frozen
Trainable parameters are counted separately for the EEG side and for CLIP.
Retrieval pools are re-embedded with the current text encoder at every evaluation.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_task1_align as T1
from train_task1_align import SUBJECTS, SPLIT, load_split
from common import load_meta, retrieval_metrics, clipscore
from train_2b_align import AlignModel, losses


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype) * self.scale


class TextSide(nn.Module):
    """CLIP text tower + projection; returns L2-normalised caption embeddings."""

    def __init__(self, clip, mode, r, alpha):
        super().__init__()
        self.text_model, self.text_projection = clip.text_model, clip.text_projection
        for p in self.parameters():
            p.requires_grad = False
        layers = self.text_model.encoder.layers
        if mode in ("last1", "last2"):
            for l in layers[-(1 if mode == "last1" else 2):]:
                for p in l.parameters():
                    p.requires_grad = True
            for p in list(self.text_model.final_layer_norm.parameters()) + list(self.text_projection.parameters()):
                p.requires_grad = True
        elif mode == "lora":
            for l in layers:
                l.self_attn.q_proj = LoRALinear(l.self_attn.q_proj, r, alpha)
                l.self_attn.v_proj = LoRALinear(l.self_attn.v_proj, r, alpha)
        self.mode = mode

    def forward(self, ids, mask):
        pooled = self.text_model(input_ids=ids, attention_mask=mask).pooler_output
        return F.normalize(self.text_projection(pooled).float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.environ.get("EEG_DATA_ROOT", "/projects/bjor/ngandotra/11785-gp-eeg"), "ds005589"))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--align", choices=["none", "demean", "zsess", "ea"], default="none")
    ap.add_argument("--clip", choices=["frozen", "last1", "last2", "lora"], default="frozen")
    ap.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--clip_lr", type=float, default=1e-5)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16)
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
    ap.add_argument("--smoke", action="store_true", help="tiny random CLIP, for local testing only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T1.ALIGN = a.align
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    print(f"align={a.align} clip={a.clip}", flush=True)

    cache = dict(np.load(a.cache, allow_pickle=False))
    idx_of = {k: i for i, k in enumerate(cache["keys"])}
    captions = [str(c) for c in cache["captions"]]

    # ---- CLIP text side
    if a.smoke:
        from transformers import CLIPConfig, CLIPModel
        cfg = CLIPConfig(text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
                                          vocab_size=1000, max_position_embeddings=77, eos_token_id=2),
                         vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                                            image_size=32, patch_size=16), projection_dim=cache["text"].shape[1])
        clip = CLIPModel(cfg)
        def tokenize(texts):
            L = 16; ids = np.zeros((len(texts), L), dtype=np.int64); m = np.zeros_like(ids)
            for i, t in enumerate(texts):
                w = [3 + (hash(x) % 900) for x in t.split()][:L - 2]; seq = [1] + w + [2]
                ids[i, :len(seq)] = seq; m[i, :len(seq)] = 1
            return torch.from_numpy(ids), torch.from_numpy(m)
    else:
        from transformers import CLIPModel, CLIPTokenizer
        clip = CLIPModel.from_pretrained(a.clip_model)
        tok = CLIPTokenizer.from_pretrained(a.clip_model)
        def tokenize(texts):
            x = tok(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=77)
            return x["input_ids"], x["attention_mask"]
    text = TextSide(clip, a.clip, a.lora_r, a.lora_alpha).to(dev)
    del clip
    IDS, MASK = tokenize(captions)
    IDS, MASK = IDS.to(dev), MASK.to(dev)

    def embed_captions(rows, grad=False, bs=512):
        out = []
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            for i in range(0, len(rows), bs):
                r = rows[i:i + bs]
                out.append(text(IDS[r], MASK[r]))
        return torch.cat(out)

    text.eval()
    T0 = embed_captions(torch.arange(len(captions), device=dev)).float().cpu().numpy()
    cos0 = (T0 * cache["text"]).sum(1)
    print(f"live vs cached CLIP text embeddings: mean cos {cos0.mean():.5f}, min {cos0.min():.5f}", flush=True)

    # ---- EEG data (identical to train_2b_align.py)
    data = {}
    for sp in ("train", "val", "test"):
        X, Y, S = load_split(a.data, SPLIT[sp])
        K, C, L, S2 = load_meta(SPLIT[sp])
        assert (S == S2).all() and (Y == L).all(), "metadata order mismatch"
        ok = np.array([k in idx_of for k in K])
        data[sp] = [X[ok], Y[ok], S[ok], K[ok], C[ok]]
    mean = data["train"][0].mean(axis=(0, 2), keepdims=True); std = data["train"][0].std(axis=(0, 2), keepdims=True) + 1e-6
    for sp in data:
        data[sp][0] -= mean; data[sp][0] /= std

    model = AlignModel(dim=cache["text"].shape[1], mlp=a.mlp).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev), strict=False)
        print(f"init from {a.init}", flush=True)
    eeg_params = [p for p in model.parameters() if p.requires_grad]
    clip_params = [p for p in text.parameters() if p.requires_grad]
    n_eeg, n_clip = sum(p.numel() for p in eeg_params), sum(p.numel() for p in clip_params)
    n_clip_total = sum(p.numel() for p in text.parameters())
    print(f"trainable params: EEG side {n_eeg:,} | CLIP text side {n_clip:,} of {n_clip_total:,}", flush=True)
    groups = [dict(params=eeg_params, lr=a.lr)]
    if clip_params:
        groups.append(dict(params=clip_params, lr=a.clip_lr, weight_decay=0.0))
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
    Xtr, Ytr, Str, Ktr, _ = data["train"]
    I_all = torch.from_numpy(cache["image"]).to(dev)
    cid_tr = np.array([idx_of[k] for k in Ktr])
    steps = a.epochs * int(np.ceil(len(Ytr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    T_frozen = torch.from_numpy(T0).to(dev)

    def evaluate(X, S, keys, cats):
        pool = sorted(set(keys))
        rows = np.array([idx_of[k] for k in pool])
        text.eval()
        Tm = T_frozen[rows] if not clip_params else embed_captions(torch.from_numpy(rows).to(dev)).float()
        model.eval(); E = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                x = torch.from_numpy(X[i:i + 512]).to(dev); s = torch.from_numpy(S[i:i + 512]).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    e, _ = model(x, s)
                E.append(e.float())
        sim = (torch.cat(E) @ Tm.T).cpu().numpy()
        pid = {k: j for j, k in enumerate(pool)}
        pcls = np.array([cache["cats"][idx_of[k]] for k in pool])
        res, order, _ = retrieval_metrics(sim, np.array([pid[k] for k in keys]), cats, pcls)
        return res, sim, order, pool

    hist, best, best_ep, bad = [], -1, 0, 0
    ckpt = os.path.join(a.out, "best.pt")
    for ep in range(1, a.epochs + 1):
        model.train(); text.train(); agg = {}
        for b in np.array_split(rng.permutation(len(Ytr)), int(np.ceil(len(Ytr) / a.bs))):
            x = torch.from_numpy(Xtr[b]).to(dev); s = torch.from_numpy(Str[b]).to(dev)
            y = torch.from_numpy(Ytr[b]).to(dev); cid = torch.from_numpy(cid_tr[b]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                e, u = model(x, s)
            if clip_params:
                uniq, inv = torch.unique(cid, return_inverse=True)
                t = embed_captions(uniq, grad=True)[inv]
            else:
                t = T_frozen[cid]
            loss, parts = losses(e, t, I_all[cid], cid, y, u, model.log_tau.exp().clamp(0.01, 1.0), a)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(eeg_params + clip_params, 1.0); opt.step(); sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v * len(b) / len(Ytr)
        vres, *_ = evaluate(data["val"][0], data["val"][2], data["val"][3], data["val"][4])
        score = vres["classMAP"]
        hist.append(dict(epoch=ep, **{f"train_{k}": v for k, v in agg.items()}, val_R1=vres["R@1"], val_R5=vres["R@5"],
                         val_classR1=vres["classR@1"], val_MAP=vres["MAP"], val_classMAP=score))
        print(f"ep {ep:3d} | " + " ".join(f"{k} {v:.3f}" for k, v in agg.items()) +
              f" | val R@5 {vres['R@5']:.4f} classR@1 {vres['classR@1']:.4f} MAP {vres['MAP']:.4f} classMAP {score:.4f} | {time.time()-t0:.0f}s", flush=True)
        if score > best:
            best, best_ep, bad = score, ep, 0
            torch.save({"eeg": model.state_dict(), "text": text.state_dict()}, ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True); break

    sd = torch.load(ckpt, map_location=dev)
    model.load_state_dict(sd["eeg"]); text.load_state_dict(sd["text"])
    Xte, Yte, Ste, Kte, Cte = data["test"]
    res, sim, order, pool = evaluate(Xte, Ste, Kte, Cte)
    cap = {k: c for k, c in zip(cache["keys"], captions)}
    pred = [cap[pool[j]] for j in order[:, 0]]; ref = [cap[k] for k in Kte]
    if not a.smoke:
        from bert_score import BERTScorer
        raw = BERTScorer(lang="en", rescale_with_baseline=False, device=dev).score(pred, ref)[2].numpy()
        resc = BERTScorer(lang="en", rescale_with_baseline=True, device=dev).score(pred, ref)[2].numpy()
        res.update(BERTScore_F1_raw=float(raw.mean()), BERTScore_F1_rescaled=float(resc.mean()),
                   **{"BERTScore_success_rate_raw>0.7": float((raw > 0.7).mean())})
    pid = {k: j for j, k in enumerate(pool)}
    true_cos = sim[np.arange(len(Kte)), [pid[k] for k in Kte]]
    rand_cos = sim[np.arange(len(Kte)), rng.integers(0, len(pool), len(Kte))]
    res.update(CLIPScore_matched_mean=float(clipscore(true_cos).mean()), CLIPScore_mismatched_mean=float(clipscore(rand_cos).mean()))
    # how much did fine-tuning move the caption space? (mean cosine of each test caption to its original CLIP embedding)
    rows = np.array([idx_of[k] for k in pool])
    text.eval()
    Tn = embed_captions(torch.from_numpy(rows).to(dev)).float().cpu().numpy()
    res["text_drift_mean_cos_to_original"] = float((Tn * T0[rows]).sum(1).mean())
    res["text_pool_mean_pairwise_cos"] = float(((Tn @ Tn.T).sum() - len(Tn)) / (len(Tn) * (len(Tn) - 1)))
    res["text_pool_mean_pairwise_cos_original"] = float(((T0[rows] @ T0[rows].T).sum() - len(rows)) / (len(rows) * (len(rows) - 1)))
    res["per_subject_R@1"] = {SUBJECTS[i]: float((np.array([pool[j] for j in order[Ste == i, 0]]) == Kte[Ste == i]).mean())
                              for i in range(len(SUBJECTS))}
    res.update(args=vars(a), trainable_params=n_eeg + n_clip, trainable_params_eeg=n_eeg, trainable_params_clip=n_clip,
               clip_text_params_total=n_clip_total, best_epoch=best_ep, best_val_classMAP=best,
               tau=float(model.log_tau.exp()), minutes=(time.time() - t0) / 60, history=hist,
               examples=[dict(true=ref[i], retrieved=pred[i]) for i in range(0, len(ref), max(1, len(ref) // 12))][:12])
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(f"DONE test R@1 {res['R@1']:.4f} R@5 {res['R@5']:.4f} classR@1 {res['classR@1']:.4f} "
          f"MAP {res['MAP']:.4f} classMAP {res['classMAP']:.4f} | clip trainable {n_clip:,}", flush=True)


if __name__ == "__main__":
    main()
