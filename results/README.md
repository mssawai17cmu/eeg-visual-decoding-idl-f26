# results/

One file per run, `<tag>.json`, copied from `runs/<tag>/results.json` on NCSA Delta (61 runs). The per-epoch
training history is left out to keep the files small; the curves plotted in the report are in
`report_figures/figdata.json`.

- Runs listed in `experiments/queue*.txt` use the same tag as the first column there.
- Earlier runs (rounds 1–2 of Task 1, the Task 2B objective comparison, `clip2a`) were submitted one at a time;
  their exact command-line arguments are stored under `args` in each file (a few early runs record the absolute
  Delta output folder in `args.out`; it only says where the run was saved).
- `ensemble.json` and `ens6.json` hold the seed ensembles (`scripts/ensemble.py`, `scripts/ensemble6.py`).
- `python scripts/stats.py` recomputes the p-values and confidence intervals in the report from `runs/`.

Main tags: `zsess_s*` CNN–Transformer + session z-score, `fc_none_s*` FC baseline, `fc_zsess_s*` FC + session
z-score, `demean_s*` / `ea_s*` other normalizations, `r2_shared*` CNN–Transformer without normalization,
`ft_<clip config>_s*` CLIP fine-tuning, `b_*` Task 2B objectives, `clip2a` Task 2A.
