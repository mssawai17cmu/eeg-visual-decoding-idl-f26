"""Print the Task 1 data needed for the report figures as one compact JSON line."""
import json
out = {}
for n in ["zsess_s42", "zsess_s7", "zsess_s123", "fc_none_s42", "fc_none_s7", "fc_none_s123"]:
    d = json.load(open(f"runs/{n}/results.json"))
    out[n] = dict(ps=[round(v, 4) for v in d["test_acc_per_subject"].values()], best_epoch=d["best_epoch"])
    if n in ("zsess_s7", "fc_none_s42"):
        out[n]["tr"] = [round(h["train_acc"], 4) for h in d["history"]]
        out[n]["va"] = [round(h["val_acc"], 4) for h in d["history"]]
    if n == "zsess_s7":
        out[n]["cm"] = d["confusion"]
out["subjects"] = list(json.load(open("runs/zsess_s7/results.json"))["test_acc_per_subject"].keys())
print("FIGDATA" + json.dumps(out, separators=(",", ":")))
