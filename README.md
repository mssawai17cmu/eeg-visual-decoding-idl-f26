# Exploring EEG-Image Classification and EEG-Based Caption Retrieval

IDL 11-685, Fall 2026, guided project (Group 9). Kohav Dey, Mihir Sawai, Jiayi Xue. Mentor: Prof. Ahmed Safwat Abouhashem. TA: Nayesha Gandotra.

Task 1 classifies which of 20 object categories a person was looking at from one 500 ms EEG trial. Task 2 ranks 4,046 image captions for each trial (2A: from the image with CLIP, as a reference; 2B: from EEG).

## Data

We use the preprocessed copy of Xue et al. (2025), *Scientific Data* 12:663, that the course provides on NCSA Delta at `/projects/bjor/ngandotra/11785-gp-eeg`. The raw recordings are on OpenNeuro (ds005589), but the code reads the course's preprocessed files, not the raw BIDS data. To use another copy, set `EEG_DATA_ROOT` to its folder.

The code expects this layout under `EEG_DATA_ROOT`:

```
ds005589/sub-XX/ses-0N/sub-XX_ses-0N_task-lowSpeed_run-0R_1000Hz.npy   # 100 trials × 500 samples × 122 channels
ds005589/sub-XX/ses-0N/sub-XX_ses-0N_task-lowSpeed_run-0R_1000Hz.json  # 100 class labels
ds005589/sub-XX/ses-0N/sub-XX_ses-0N_task-lowSpeed_run-0R_image.csv    # FilePath of each trial's image
captions.txt                                                            # tab-separated: image_name, abstracted (caption), category
images/<image_key>.jpg                                                  # stimulus images (Task 2A)
```

13 subjects, 5 sessions, 26,000 low-speed trials. Split by session: ses-01 to ses-03 train (15,600 trials), ses-04 validation (5,200), ses-05 test (5,200). Chance is 5% (20 classes).

## Files

All final runs used the scripts below as Slurm jobs, not notebooks. The only notebook is the midterm baseline.

| Path | What it is |
|---|---|
| `notebooks/midterm_baseline_ModelFC.ipynb` | Midterm baseline: the dataset authors' ModelFC (61,000 → 256 → 20). |
| `scripts/train_task1.py` | Task 1, rounds 1–2: CNN–Transformer encoder. Flags: `--heads subject/shared`, `--no-transformer`, `--aug`, `--drop`, `--d`. |
| `scripts/train_task1_align.py` | Task 1, round 3: adds `--align {none,demean,zsess,ea}` (per-session normalization) and `--arch {cnn_tf,fc}` (the FC baseline in the same pipeline). |
| `scripts/ensemble.py` | Seed ensembles: averages the softmax outputs of saved checkpoints, after checking each one reproduces its stored test accuracy. |
| `scripts/ensemble6.py` | Seed-count control: 6- and 8-model single-architecture ensembles vs the mixed CNN–Transformer + FC ensemble, plus a replication on new seeds. |
| `scripts/clip_2a.py` | Task 2A: zero-shot CLIP (ViT-B/32) image → caption retrieval; also writes the CLIP embedding cache used by Task 2B. |
| `scripts/train_2b.py` | Task 2B with frozen CLIP: InfoNCE, debiased InfoNCE, cosine, distillation and class cross-entropy losses; `--init` from a Task 1 checkpoint. |
| `scripts/train_2b_align.py` | Task 2B with per-session normalization (`--align`). |
| `scripts/train_2b_ft.py` | Task 2B with the CLIP text encoder trained jointly: `--clip {frozen,last1,last2,lora}`. |
| `scripts/stats.py` | Recomputes every p-value and confidence interval quoted in the report (Welch's t-test over seeds, McNemar's test on ensemble predictions, 95% CI). |
| `scripts/common.py` | Trial → image/caption join and the retrieval metrics (R@k, class-aware R@k, MAP, class-aware and per-class MAP, CLIPScore). |
| `scripts/run_chain.sh` | Slurm job for Delta: runs every unfinished line of a queue file in one job. |
| `scripts/run_task1.sbatch`, `scripts/run_py.sbatch` | Slurm jobs for single runs. |
| `scripts/collect_results.sh` | Copies each `runs/<tag>/results.json` into `results/<tag>.json`. |
| `scripts/dump_figdata.py` | Extracts the values plotted in the report figures from `runs/`. |
| `experiments/queue*.txt` | The exact runs, one per line as `tag|script|arguments`. |
| `results/` | One results file per run (`<tag>.json`, 61 runs), copied from `runs/<tag>/results.json` on Delta. |
| `report_figures/` | Figure scripts, their input data and the figure PNGs used in the report. |

### Queue files

| File | Runs | In the report |
|---|---|---|
| `queue1.txt` | Round 3: Euclidean alignment and session z-score (3 seeds each), no-normalization seeds; Task 2B initialized from Task 1 | Tables 1–3 |
| `queue2.txt` | FC baseline with and without session z-score (3 seeds), per-trial demeaning; Task 2B initialized from the z-scored model | Tables 1–3 |
| `queue3.txt` | Seed ensembles; CLIP fine-tuning (frozen / last-1 / last-2 / LoRA) × 3 seeds | Tables 1–3, Figure 4 |
| `queue4.txt` | Five more seeds (1–5) of the z-scored CNN–Transformer, FC and z-scored FC; seed-count control ensembles | Table 1, Ensembles paragraph |

## Setup (NCSA Delta)

Run everything from the repo root.

1. Task 1 environment: create `env.sh` in the repo root that activates the course environment `IDLF26` (PyTorch 2.5.1), or point `EEG_TASK1_ENV` at your own activation script.
2. Task 2 environment: `python -m venv venv && source venv/bin/activate && pip install -r requirements.txt`, or point `EEG_TASK2_ENV` elsewhere.
3. Task 2 runs offline on compute nodes. Download `openai/clip-vit-base-patch32` and `roberta-large` (for BERTScore) into a Hugging Face cache on a login node, then set `HF_HOME` to it (default `./hf_cache`).
4. The Slurm account in the job files is `bjor-delta-gpu`; change `-A` for another allocation.

## Reproduce

Earlier rounds and Task 2A (the cache from `clip_2a.py` is needed by every Task 2B run):

```bash
sbatch --export=ALL,TAG=r2_shared,ARGS="--heads shared --aug --drop 0.5 --wd 0.1 --lr 5e-4 --epochs 80 --patience 20" scripts/run_task1.sbatch
sbatch -J eeg_2a --export=ALL,SCRIPT=clip_2a.py,ARGS="--out runs/clip2a" scripts/run_py.sbatch
sbatch -J eeg_b  --export=ALL,SCRIPT=train_2b.py,ARGS="--cache runs/clip2a/clip_cache.npz --out runs/b_nce_debias --l_nce 1 --debias" scripts/run_py.sbatch
```

The other round 1–2 and Task 2B objective runs were submitted the same way; the exact arguments of each are stored under `args` in `results/<tag>.json`.

Final experiments, in order (later queues load checkpoints from earlier ones):

```bash
sbatch scripts/run_chain.sh experiments/queue1.txt
sbatch scripts/run_chain.sh experiments/queue2.txt
sbatch scripts/run_chain.sh experiments/queue3.txt
sbatch scripts/run_chain.sh experiments/queue4.txt
bash scripts/collect_results.sh        # copy runs/*/results.json into results/
python scripts/stats.py                # p-values and confidence intervals quoted in the report
```

Each run writes `runs/<tag>/results.json` (and `best.pt`); the chain skips tags that already have results.

## Report figures

`report_figures/figures/` holds the four PNGs in the report. To redraw them: run `python scripts/dump_figdata.py` on Delta and save its `FIGDATA` line as `report_figures/figdata.json`, then `cd report_figures && python make_figs.py && python make_fig_perclass.py`.

- `figdata.json`: per-subject accuracy, training curves and confusion matrix (Figures 1–3).
- `task2_metrics.txt`: Task 2 metrics per run (`M` lines) and per-class class-aware MAP (`P` lines) (Figure 4, Tables 2–3).
- `ft_results.csv`: test metrics of the 12 CLIP fine-tuning runs (4 configurations × 3 seeds), one row per run with named columns.

## Final results (test session)

**Task 1** (3 seeds, mean ± SD):

| Model | Test accuracy |
|---|---|
| FC baseline | 9.51 ± 0.31% |
| FC baseline + session z-score | 9.87 ± 0.45% |
| CNN–Transformer, no normalization | 8.39 ± 0.52% |
| CNN–Transformer + session z-score | 9.91 ± 0.61% |
| Ensemble of all 6 session-z-scored models (CNN–Transformer + FC) | 11.73% (FC-only ensemble: 9.71%; McNemar p < 0.001) |

**Seed-count control** (`queue4.txt`, `results/ens6.json`):

| Ensemble | Test accuracy |
|---|---|
| 6 CNN–Transformers + z-score | 11.17% |
| 6 FC baselines (no normalization) | 9.73% (vs 6 CNN–Transformers: McNemar p = 0.009) |
| 3 CNN–Transformers + 3 FC, z-scored, new seeds 1–3 | 11.60% |
| 8 CNN–Transformers + z-score | 10.87% |

At equal size, mixing the two architectures adds 0.6 points over six CNN–Transformers (p = 0.20), so most of the ensemble gain comes from averaging more models. With 8 seeds each, single-model means are 9.70% (CNN–Transformer + z-score) and 9.42% (FC baseline), Welch p = 0.14.

**Task 2A:** R@1/3/5 = 27.7 / 44.8 / 53.5%; class-aware MAP 0.83.

**Task 2B:** EEG → caption, initialized from Task 1, with session z-score; class-aware MAP is the mean of 3 seeds.

| CLIP text encoder | Class-aware MAP | Trainable CLIP params |
|---|---|---|
| Frozen | 0.124 | 0 |
| Last layer unfrozen | 0.129 | 3.42M |
| Last 2 layers unfrozen | 0.130 | 6.57M |
| LoRA (rank 8) | 0.137 | 0.20M |

Exact-caption Recall@1 stays below 0.1%.

## License

MIT (see `LICENSE`).
