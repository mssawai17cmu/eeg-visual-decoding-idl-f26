"""Task 2A: zero-shot image -> caption retrieval with CLIP on the held-out test session (ses-05).

Fixes vs. the starter script: no os.chdir; candidate pool = all unique test-session images (not a 10% sample);
K = 1/3/5; instance + class-aware Recall@K; caption-level, class-aware and per-class MAP; BERTScore with
baseline rescaling (raw F1 also kept for the 0.7 threshold); CLIPScore = 2.5*max(cos,0) for matched vs
mismatched pairs; fixed seeds. Also caches CLIP text/image embeddings for ALL sessions for Task 2B.
"""
import argparse, json, os, random, time
import numpy as np
import torch
from PIL import Image

from common import load_meta, load_captions, find_image, retrieval_metrics, clipscore
from train_task1 import SPLIT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.model).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(a.model)
    cap_of, cat_of = load_captions()
    t0 = time.time()

    # ---- embed every image/caption used in ANY session once (cache for 2B)
    meta = {s: load_meta(SPLIT[s]) for s in ("train", "val", "test")}
    all_keys = sorted(set(np.concatenate([meta[s][0] for s in meta])))
    missing_cap = [k for k in all_keys if k not in cap_of]
    print(f"{len(all_keys)} unique images across sessions; {len(missing_cap)} without caption: {missing_cap[:5]}", flush=True)
    keys = [k for k in all_keys if k in cap_of and find_image(k)]
    print(f"{len(keys)} images with caption + file", flush=True)
    assert len(keys) > 0.95 * len(all_keys), "image/caption join failed - check key format"

    @torch.no_grad()
    def emb_text(texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            x = proc(text=texts[i:i + bs], return_tensors="pt", padding=True, truncation=True).to(dev)
            e = model.get_text_features(**x); out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def emb_img(ks, bs=128):
        out = []
        for i in range(0, len(ks), bs):
            ims = [Image.open(find_image(k)).convert("RGB") for k in ks[i:i + bs]]
            x = proc(images=ims, return_tensors="pt").to(dev)
            e = model.get_image_features(**x); out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        return torch.cat(out)

    caps = [cap_of[k] for k in keys]
    T = emb_text(caps); I = emb_img(keys)
    np.savez(os.path.join(a.out, "clip_cache.npz"), keys=np.array(keys), captions=np.array(caps),
             cats=np.array([cat_of[k] for k in keys]), text=T.numpy(), image=I.numpy())
    print(f"embedded {len(keys)} pairs in {time.time()-t0:.0f}s", flush=True)

    # ---- evaluation on the test session: queries = unique test images, pool = their captions
    idx_of = {k: i for i, k in enumerate(keys)}
    test_keys = sorted({k for k in meta["test"][0] if k in idx_of})
    ti = np.array([idx_of[k] for k in test_keys])
    cls = np.array([cat_of[k] for k in test_keys])
    sim = (I[ti] @ T[ti].T).numpy()                                   # (Q, M) image x caption
    res, order, rank_true = retrieval_metrics(sim, np.arange(len(ti)), cls, cls)

    # semantic metrics on the top-1 retrieved caption
    from bert_score import BERTScorer
    top1 = order[:, 0]
    pred = [caps[ti[j]] for j in top1]; ref = [caps[i] for i in ti]
    raw = BERTScorer(lang="en", rescale_with_baseline=False, device=dev).score(pred, ref)[2].numpy()
    resc = BERTScorer(lang="en", rescale_with_baseline=True, device=dev).score(pred, ref)[2].numpy()
    res["BERTScore_F1_raw"] = float(raw.mean()); res["BERTScore_F1_rescaled"] = float(resc.mean())
    res["BERTScore_success_rate_raw>0.7"] = float((raw > 0.7).mean())
    res["BERTScore_success_rate_rescaled>0.7"] = float((resc > 0.7).mean())
    exact = top1 == np.arange(len(ti))
    res["BERTScore_F1_raw_excluding_exact_hits"] = float(raw[~exact].mean()) if (~exact).any() else None

    # CLIPScore: matched pairs vs random mismatched pairs (same images)
    matched = np.diag(sim)
    perm = np.random.permutation(len(ti)); perm[perm == np.arange(len(ti))] = (perm[perm == np.arange(len(ti))] + 1) % len(ti)
    mism = sim[np.arange(len(ti)), perm]
    res["CLIPScore_matched_mean"] = float(clipscore(matched).mean())
    res["CLIPScore_mismatched_mean"] = float(clipscore(mism).mean())
    res["CLIPScore_retrieved_mean"] = float(clipscore(sim[np.arange(len(ti)), top1]).mean())
    res.update(model=a.model, seed=a.seed, minutes=(time.time() - t0) / 60)
    np.savez(os.path.join(a.out, "clipscore_dists.npz"), matched=clipscore(matched), mismatched=clipscore(mism))
    examples = [dict(image=test_keys[i], true=ref[i], retrieved=pred[i], rank_of_true=int(rank_true[i]) + 1)
                for i in range(min(15, len(ti)))]
    json.dump(dict(results=res, examples=examples), open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "perclassMAP"}, indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
