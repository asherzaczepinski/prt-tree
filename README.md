# PRT Tree: Point-Relation Transformers for Clustering Without Knowing K

Code, data, trained models and per-set results for the paper (`paper/prt_tree.pdf`).

PRT Tree is a 1.8M-parameter point transformer. It takes a 2-D point set and returns a partition together with its number of groups, with no per-dataset tuning. It is trained only on randomly generated point sets.

## What is here

| Path | Contents |
|---|---|
| `prt2d.py` | Model, practice-data generator, training, evaluation and the classic baselines (everything in Sections 3–5). The final model is `--model C --abl none,wide --data v1`. |
| `prt_tree2.py`, `tasks.py` | Helpers imported by `prt2d.py` (feature scaling, data utilities). |
| `rivals2.py` | TabClustPFN, Cluster-PFN, self-tuning spectral, HDBSCAN with min size by DBCV (Section 5.1). |
| `rivals3.py` | Extra K-free rivals: eigengap spectral (4 variants), Genie with 7 validity indices, density peaks, mean shift, affinity propagation, OPTICS. |
| `make_lockbox.py`, `make_sealed2.py`, `make_sealed3.py` | How each held-out batch was built. |
| `score_*.py` | Pure-Python scoring with paired-bootstrap 95% CIs (no numpy needed). |
| `data/` | Development sets (`bench2d.json`, 143), the first held-out shape batch (`sealed2d.json`, 30), the earlier variant's held-out batch (`lockbox2d.json`, 32) and the UMAP batch (`sealed32d.json`, 11). |
| `models/` | The four trained PRT Tree checkpoints (same recipe as the paper, seeds 0–3, trained on an RTX 4090 for the second held-out test). |
| `out_*/` | Per-set results behind every table: `out_sealed2` (Table 1, development numbers), `out_rivals` and `out_rivals3` (Table 2), `out_sealed3b` (Table 3), `out_final` (earlier variant), `out_sealed3` (training logs of the released models). |
| `DECISIONS.md` | The dated decisions file: every test's rules, written before the test ran, followed by its result. |
| `job_*.sh`, `cloud/run_on_vast.sh` | The exact jobs that produced the results (rented GPU boxes). |

## Reproduce

```bash
pip install -r requirements.txt

# score the four released models on the held-out shape batch (260 points per set)
for s in 0 1 2 3; do
  mkdir -p out_repro && cp models/model_C_sealc_s$s.pt out_repro/
  FINAL=1 SEED=$s python prt2d.py --model C --evalonly --abl none,wide --data v1 --tag sealc_s$s \
      --bench data/sealed2d.json --out out_repro
done

# train one model from scratch (100 minutes on one GPU)
SEED=0 python prt2d.py --model C --minutes 100 --abl none,wide --data v1 --tag sealc_s0 --out out_train

# classic baselines on a batch
python prt2d.py --baselines --bench data/sealed2d.json --out out_repro

# re-print the paper's comparison tables from the saved per-set results (pure Python)
python score_rivals.py; python score_rivals3.py; python score_sealed3.py
```

`rivals2.py` needs the published TabClustPFN and Cluster-PFN code and checkpoints, which are not included. Get them from their authors and point `RIVALS` at a folder holding `TabClustPFN/` and `Cluster-PFN/`.

## Data sources

The benchmark sets are subsampled copies of public data. Credit and licences belong to the original authors:
- Development sets: M. Gagolewski's clustering benchmarks (`clustering-benchmarks.gagolewski.com`), plus generated sets.
- First held-out batch: T. Barton's `clustering-benchmark` (`artificial` folder), SIPU sets (P. Fränti et al.: asymmetric, overlap, skewed, unbalance2), and ELKI's `mouse`.
- UMAP batch: labelled OpenML datasets (ids listed in `data/sealed32d.json`).

## Pre-registration

Each test's rules were committed before the test ran, in the authors' working repository. Commit dates (US Central):
- First held-out shape batch: rules `784bcad` (Dec 26, 22:16), scored `7cfbaec` (Dec 27, 00:18)
- UMAP batch: rules `98a4acb` (Dec 27, 07:56), first build (loader bug, 2 sets) `44bcf20` (09:56), scored `740be2b` (10:51)
- Earlier variant's batch: rules `e254e27` (Dec 26, 09:21), scored `076e387` (11:29)
- Extra rivals: the rules were written before the run, but committed in the same commit as the results (`f8fd7b8`).

The full working history is available on request.

## Citation

```
@misc{zaczepinski2026prttree,
  title  = {PRT Tree: Point-Relation Transformers for Clustering Without Knowing K},
  author = {Zaczepinski, Asher},
  year   = {2026}
}
```

Implementation and experiments were carried out with the help of Claude (Anthropic).
