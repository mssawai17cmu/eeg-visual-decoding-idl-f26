"""Shared helpers for Task 2: trial -> image/caption metadata, and retrieval metrics."""
import glob, json, os
import numpy as np
import pandas as pd

from train_task1 import SUBJECTS

ROOT = os.environ.get("EEG_DATA_ROOT", "/projects/bjor/ngandotra/11785-gp-eeg")  # course copy on NCSA Delta; override with EEG_DATA_ROOT


def image_key(win_path):
    """'C:\\...\\pic_10000_resized\\cow\\n02410509_3128_resized.jpg' -> ('n02410509_3128', 'cow')."""
    parts = win_path.replace("\\", "/").split("/")
    stem = os.path.splitext(parts[-1])[0]
    if stem.endswith("_resized"):
        stem = stem[: -len("_resized")]
    return stem, parts[-2]


def load_meta(sessions, root=ROOT):
    """Per-trial image key, category name, label and subject index, in the SAME order as train_task1.load_split."""
    keys, cats, labels, subj = [], [], [], []
    for si, sub in enumerate(SUBJECTS):
        for ses in sessions:
            files = sorted(glob.glob(os.path.join(root, "ds005589", sub, ses, f"{sub}_{ses}_task-lowSpeed_run-*_1000Hz.npy")))
            for f in files:
                csv = pd.read_csv(f.replace("_1000Hz.npy", "_image.csv"))
                y = json.load(open(f.replace(".npy", ".json")))
                assert len(csv) == len(y) == 100
                for p, lab in zip(csv["FilePath"], y):
                    k, c = image_key(p)
                    keys.append(k); cats.append(c); labels.append(int(lab)); subj.append(si)
    return np.array(keys), np.array(cats), np.array(labels), np.array(subj)


def load_captions(root=ROOT):
    df = pd.read_csv(os.path.join(root, "captions.txt"), sep="\t")
    df["image_name"] = df["image_name"].astype(str)
    return dict(zip(df["image_name"], df["abstracted"])), dict(zip(df["image_name"], df["category"]))


def find_image(key, root=ROOT):
    for ext in (".jpg", ".JPEG", ".jpeg", ".JPG", ".png"):
        p = os.path.join(root, "images", key + ext)
        if os.path.exists(p):
            return p
    return None


# ------------------------------------------------------------------ metrics
def retrieval_metrics(sim, true_idx, query_cls, cand_cls, ks=(1, 3, 5)):
    """sim: (Q, M) similarity, true_idx: (Q,) index of ground-truth caption in the pool,
    query_cls: (Q,) class of each query, cand_cls: (M,) class of each candidate caption.
    Returns instance/class-aware Recall@K, caption-level MAP, class-aware MAP, per-class MAP."""
    import torch
    sim = torch.as_tensor(sim, dtype=torch.float32)
    Q, M = sim.shape
    order = sim.argsort(dim=1, descending=True).cpu().numpy()          # (Q, M) candidate ids by rank
    true_idx = np.asarray(true_idx); query_cls = np.asarray(query_cls); cand_cls = np.asarray(cand_cls)

    rank_of_true = np.argmax(order == true_idx[:, None], axis=1)         # 0-based rank of the exact caption
    rel = cand_cls[order] == query_cls[:, None]                          # (Q, M) class-relevant by rank
    out = {"num_queries": int(Q), "pool_size": int(M)}
    for k in ks:
        out[f"R@{k}"] = float((rank_of_true < k).mean())
        out[f"classR@{k}"] = float(rel[:, :k].any(1).mean())
    ap_inst = 1.0 / (rank_of_true + 1)                                   # single relevant item
    cum = np.cumsum(rel, axis=1)
    prec = cum / np.arange(1, M + 1)[None, :]
    ap_cls = (prec * rel).sum(1) / np.maximum(rel.sum(1), 1)
    out["MAP"] = float(ap_inst.mean())
    out["classMAP"] = float(ap_cls.mean())
    out["perclassMAP"] = {str(c): float(ap_cls[query_cls == c].mean()) for c in np.unique(query_cls)}
    out["median_rank"] = float(np.median(rank_of_true + 1))
    # chance levels for the same pool, for the baseline comparison
    out["chance_R@1"] = 1.0 / M
    return out, order, rank_of_true


def clipscore(cos):
    """CLIPScore (Hessel et al., 2021): 2.5 * max(cos, 0)."""
    return 2.5 * np.clip(np.asarray(cos), 0, None)
