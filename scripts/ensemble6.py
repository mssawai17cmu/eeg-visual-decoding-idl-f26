"""Seed-count control for the ensembles (round 4). Groups are fixed before any new run finishes:
6-model single-architecture ensembles vs the 3+3 mixed ensemble, plus a 3+3 replication on fresh seeds."""
import ensemble as E
O = ["42", "7", "123"]; N = ["1", "2", "3"]
c = lambda ss: [("zsess_s42" if s == "42" else f"zsess_s{s}") for s in ss]
f = lambda ss, a="zsess": [f"fc_{a}_s{s}" for s in ss]
E.GROUPS = {
    "cnn_zsess_6": c(O + N),
    "fc_zsess_6": f(O + N),
    "fc_none_6": f(O + N, "none"),
    "cnn+fc_zsess_orig": c(O) + f(O),
    "cnn+fc_zsess_new": c(N) + f(N),
    "cnn_zsess_8": c(O + N + ["4", "5"]),
    "fc_zsess_8": f(O + N + ["4", "5"]),
    "cnn+fc_zsess_16": c(O + N + ["4", "5"]) + f(O + N + ["4", "5"]),
}
if __name__ == "__main__":
    E.main()
