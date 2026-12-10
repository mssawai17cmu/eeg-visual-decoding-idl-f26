"""Seed ensembles for Task 1: average the softmax outputs of already-trained checkpoints.

For every run directory, rebuild the model from results.json args, load best.pt, and
recompute val/test probabilities with exactly the preprocessing used in training.
Single-model test accuracy is printed next to the stored value as a sanity check.
No training, no test-set selection: groups are fixed in advance (GROUPS below).
"""
import argparse, json, os, sys

import numpy as np
import torch

import train_task1_align as T

GROUPS = {
    "cnn_none":        ["r2_shared", "r2_shared_s7", "r2_shared_s123"],
    "cnn_demean":      ["demean_s42", "demean_s7", "demean_s123"],
    "cnn_zsess":       ["zsess_s42", "zsess_s7", "zsess_s123"],
    "fc_none":         ["fc_none_s42", "fc_none_s7", "fc_none_s123"],
    "fc_zsess":        ["fc_zsess_s42", "fc_zsess_s7", "fc_zsess_s123"],
    "cnn+fc_zsess":    ["zsess_s42", "zsess_s7", "zsess_s123", "fc_zsess_s42", "fc_zsess_s7", "fc_zsess_s123"],
}


def predict(model, X, S, dev):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            x = torch.from_numpy(X[i:i + 512]).to(dev); s = torch.from_numpy(S[i:i + 512]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                out.append(torch.softmax(model(x, s).float(), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/ensemble")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    names = sorted({n for g in GROUPS.values() for n in g})
    names = [n for n in names if os.path.exists(os.path.join(a.runs, n, "best.pt"))]
    cfg = {n: json.load(open(os.path.join(a.runs, n, "results.json"))) for n in names}
    keyof = lambda n: (cfg[n]["args"].get("align", "none"), bool(cfg[n]["args"].get("trainval", False)))

    probs, Yva, Yte, Ste = {}, None, None, None
    for key in sorted({keyof(n) for n in names}):
        align, tv = key
        T.ALIGN = align
        data = cfg[names[0]]["args"]["data"]
        Xtr, _, _ = T.load_split(data, T.SPLIT["train"] + (T.SPLIT["val"] if tv else []))
        mean = Xtr.mean(axis=(0, 2), keepdims=True); std = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
        del Xtr
        Xva, Yva, Sva = T.load_split(data, T.SPLIT["val"])
        Xte, Yte, Ste = T.load_split(data, T.SPLIT["test"])
        for X in (Xva, Xte):
            X -= mean; X /= std
        for n in [n for n in names if keyof(n) == key]:
            ar = cfg[n]["args"]
            if ar.get("arch", "cnn_tf") == "fc":
                model = T.FCModel()
            else:
                model = T.Model(heads_mode=ar["heads"], use_tf=not ar.get("no_transformer", False),
                                d=ar.get("d", 128), layers=ar.get("layers", 2), drop=ar.get("drop", 0.3))
            try:
                model.load_state_dict(torch.load(os.path.join(a.runs, n, "best.pt"), map_location=dev))
            except Exception as e:                       # e.g. a checkpoint from an older script version
                print(f"{n}: cannot load checkpoint ({e}); skipped", flush=True); continue
            model.to(dev)
            pv, pt = predict(model, Xva, Sva, dev), predict(model, Xte, Ste, dev)
            probs[n] = (pv, pt)
            print(f"{n:18s} align={align:6s} tv={tv!s:5s} test {(pt.argmax(1) == Yte).mean():.4f} "
                  f"(stored {cfg[n]['test_acc']:.4f})", flush=True)
        del Xva, Xte

    res = {"single": {}, "ensembles": {}}
    for n, (pv, pt) in probs.items():
        res["single"][n] = dict(val=float((pv.argmax(1) == Yva).mean()), test=float((pt.argmax(1) == Yte).mean()))
    for g, members in GROUPS.items():
        if not all(m in probs for m in members):
            print(f"skip {g}: missing {[m for m in members if m not in probs]}"); continue
        pv = np.mean([probs[m][0] for m in members], 0); pt = np.mean([probs[m][1] for m in members], 0)
        te = (pt.argmax(1) == Yte)
        subj = {T.SUBJECTS[i]: float(te[Ste == i].mean()) for i in range(len(T.SUBJECTS))}
        res["ensembles"][g] = dict(members=members, val=float((pv.argmax(1) == Yva).mean()),
                                   test=float(te.mean()), test_per_subject=subj,
                                   mean_member_test=float(np.mean([res["single"][m]["test"] for m in members])))
        print(f"ENSEMBLE {g:14s} val {res['ensembles'][g]['val']:.4f} test {te.mean():.4f} "
              f"(members avg {res['ensembles'][g]['mean_member_test']:.4f})", flush=True)
    np.savez_compressed(os.path.join(a.out, "probs.npz"),
                        y_val=Yva, y_test=Yte, s_test=Ste,
                        **{f"{n}__val": p[0] for n, p in probs.items()}, **{f"{n}__test": p[1] for n, p in probs.items()})
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
