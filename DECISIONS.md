# PRT 2-D: rules fixed in advance (written Dec 26, 2026, 15:20 UTC, before the tool-test results came back)

## Test sets
- **The 143 two-D sets are now the dev sets.** We have looked at B's mistakes on them and changed the practice
  generator to match, so a score there can't count as a clean result. They're fine for choosing between versions.
- **Lockbox: 32 two-D sets nobody has looked at yet** (`data/lockbox2d.json`, built by `make_lockbox.py`, sha256
  `90ac2a49708df4b1`). These are every two-D set in gagolews/clustering-data-v1 not among the 143: fcps/target, all 9
  graves sets, 4 chameleon, square, birch1/2, jain, pathbased, spiral, worms_2, and 12 wut sets.
  Each set comes in two sizes: 260 points (same as the 143) and up to 5,000 points.
- `prt2d.py` refuses to score the lockbox unless `FINAL=1` is set. Neither rivals nor B get run on it before then.
- **The lockbox gets scored once, for one final version.** After that it is spent. Any later version is a dev result.

## Choosing the final version (on the 143 dev sets)
- **Noise level** = how far apart two training runs of the same base model land (base vs base2), or 0.01 if that's smaller.
- **A part stays only if switching it off lowers the dev mean by more than the noise level.** Otherwise it goes,
  because when two versions tie, the simpler one wins. This covers the direction test, density, the boundary tools,
  the situation signal, and the extra leaves/new tools ("plus").
- **Loose points get added only if they beat base by more than the noise level.**
- **The final version gets trained 3 times** (seeds 0, 1, 2). Each set's score is the average of the 3, and the spread
  between them is reported too.

## What counts as a win (on the lockbox, scored once)
- **Rivals, fixed now:**
  - k-means + silhouette (K 2-60 and K 2-10)
  - HDBSCAN (min size 5)
  - Gaussian mixture with K by BIC
  - Ward + silhouette
  - Genie + silhouette (K 2-60)
  - Genie told the true K, shown as a ceiling, not as a rival
- **Win** = B's seed-averaged mean beats both k-means + silhouette (K 2-60) and Genie + silhouette, with the 95%
  bootstrap interval of the difference above 0. Anything else gets reported as "not a win", whatever the dev sets said.
- **Also reported:**
  - the "reachable" sets only (under 10% of points have a 5-neighbour majority from another group)
  - the 5,000-point version (B sees 260 points; every other point takes the group of its nearest seen point)
  - seconds per set for every method

## When the lockbox gets opened (added before any results, same day)
- The lockbox is only worth opening once the final version beats **both** rivals on the dev sets (seed-averaged).
  If it doesn't, the lockbox stays sealed for a later version, because opening it would teach us nothing new.
- `job_final.sh` applies that check by itself, so there's no judgment call after seeing the dev numbers.

## Tool test result and what the rule says (added Dec 26, 15:45 UTC, after the tool test, BEFORE the final run)
- Noise level: base 0.696 vs base2 0.679, so **0.017**.
- Change in the dev mean from switching each part off (positive = better without it):

  | Part switched off | Change | Below the noise level? |
  |---|---|---|
  | situation signal | +0.013 | yes |
  | density | +0.008 | yes |
  | plus tools | +0.001 | yes |
  | boundary features | −0.005 | yes |
  | direction | −0.010 | yes |
  | loose points (added, not removed) | +0.010 | yes |

- **The rule therefore removes all five parts and doesn't add loose points.** Stripped = `nosit,nodens,nodir,noedge` with no plus tools.
- **Amendment, because the parts were only ever removed one at a time:** taking all five out together was never tested, and
  they may stand in for each other (crowding and border numbers overlap). So the final run trains **both stripped and
  base, 3 seeds each.**
- **The final version** is whichever has the higher 3-seed dev mean. If the two are within 0.017 of each other, the simpler
  one (stripped) wins. The lockbox gate stays as written, and applies to that one version only.

## Final run result (Dec 26, 17:26 UTC)
- **Dev (143):** stripped 0.698 (3 seeds, spread 0.011) vs base 0.696 → the final version is stripped (the simpler one, within the noise level).
  Rivals: k-means + silhouette 0.668, Genie + silhouette 0.622. **The gate opened.**
- **Lockbox (32 sets, 260 points):** B **0.520**.

  | Rival | Score | B minus rival (95% bar) | B won–lost |
  |---|---|---|---|
  | k-means + silhouette (K 2-60) | 0.314 | +0.206 [+0.089, +0.323] | 23–8 |
  | Genie + silhouette | 0.315 | +0.205 [+0.088, +0.320] | 23–8 |
  | HDBSCAN (min size 5) | 0.415 | +0.104 [+0.043, +0.170] | 22–5 |

  **WIN under the rule.**
- **Lockbox at up to 5,000 points:** B 0.488.
  - vs k-means + silhouette: +0.173 [+0.072, +0.280]
  - vs Genie + silhouette: +0.100 [−0.018, +0.219]
  - vs HDBSCAN (0.502): −0.014 [−0.149, +0.118], so a tie
- **The lockbox is spent.** From here on, C, D and E are judged on the dev sets until a new sealed batch exists.

## Sealed batch 2, for Model C (written Dec 27, 2026, 04:35 UTC, before building it or scoring anything on it)
- **Sources:** every labelled two-D set in Barton's clustering-benchmark `artificial` folder, plus Fränti's (SIPU)
  asymmetric, overlap, skewed and unbalance2, plus ELKI's mouse. Built by `make_sealed2.py` into `data/sealed2d.json`.
- **Excluded automatically, nothing else:**
  - anything that is one of the 143 dev or 32 lockbox sets, by name or by fingerprint (30%+ of that set's 260 points found in the candidate after the same scaling)
  - anything that is not two-D, has no labels, or has fewer than 2 groups
  - No set is dropped after any score is seen.
- **Same recipe as before:** noise labels become −1, there are 260 random points (seeded by the name), and each axis is scaled to .05–.95. There is also a version with up to 5,000 points.
- **Caveat, stated up front:** these files sat in Learning to Cluster's raw test pool for an earlier project (the picker).
  No PRT model, read-out, generator change or rival has ever been scored on them in this project.
- **The version, frozen now:**
  - Model C trained on the old (v1) practice data for 100 minutes, with the wide merge cut-off list (`--abl none,wide`).
  - The read-out is chosen on synthetic val.
  - 4 seeds (0–3), trained fresh, because the earlier models weren't kept.
- **Gate:** C's 4-seed dev mean must beat k-means + silhouette and Genie + silhouette on the 143 dev sets, checked by the job itself.
- **Win:** C's seed-averaged mean on the sealed batch beats both k-means + silhouette (K 2–60) and Genie + silhouette, with the 95%
  paired bootstrap interval above 0. Anything else is reported as "not a win".
- **Also reported:**
  - HDBSCAN, GMM + BIC, Ward + silhouette, k-means + silhouette (K 2–10), and Genie told the true K (as a ceiling)
  - B stripped (3 seeds, trained alongside) as a secondary comparison
  - reachable sets, the 5,000-point version, and sets with 10+ groups
- **Scored once.**
- **Amendment to the copy check (Dec 27, before anything was scored on the batch; only names, sizes and group counts were printed):**
  - What went wrong with the check as first written: the dev sets were rescaled from their own 260-point samples, so the fixed-scale point match found 0% for copies with the same name. Meanwhile unrelated dense sets matched 30–47% by chance.
  - Point matching with a fitted scale also missed real copies, because copies differ by jitter and rounding.
  - The check is now: same name, or a known alias of a dev or lockbox set (cluto-t4/t5/t7/t8 = chameleon, s-set1–4 = S1–S4, 3-spiral = spiral), or a fitted point match of 60%+.
  - Result: **30 sets**, sha256 `452cf0a1e2f62ca4`, all with 2–9 groups. So this batch does not test C's many-group weakness, and that will be said with the result.
- **Result (scored once, Dec 27 06:13 UTC). Gate open: C dev 0.718 (4 seeds) vs k-means + silhouette 0.668, Genie + silhouette 0.622. WIN.**
  - 260 points, 30 sets, seed-averaged C = **0.709**:
    - vs k-means + silhouette 0.466: **+0.243 [+0.154, +0.333]**, W-L 26-4
    - vs Genie + silhouette 0.444: **+0.266 [+0.177, +0.357]**, W-L 26-3
  - Also at 260 points:
    - HDBSCAN 0.609 (+0.100 [+0.019, +0.183]) and GMM + BIC 0.509 (+0.200)
    - Ward + silhouette 0.466 and k-means + silhouette K 2–10 0.500
    - Genie told the true K 0.695 (+0.015 [−0.092, +0.112], a tie with the ceiling)
    - B stripped 0.673 (+0.036 [−0.018, +0.089])
    - reachable 27: C 0.728
  - Version with up to 5,000 points: C 0.710 vs k-means + silhouette 0.490 (+0.220 [+0.139, +0.299]) and Genie + silhouette 0.492 (+0.218 [+0.115, +0.322]).
  - **HDBSCAN catches up at 5,000 points:** 0.795, against C's −0.085 [−0.204, +0.033]; W-L 9-18. Genie told K: 0.825.
    - Density rivals get much better with more points; C does not.
  - Batch has no 10+ group sets, so the many-group weakness is untested here.
  - Read-out chosen on val: pairsauto for seeds 0–2, pairs@0.6 for seed 3.
  - **Batch 2 is now SPENT.**

## Head-to-head with learned and stronger rivals (written Dec 27, 2026, before running any of them on these sets)
- **Why:** the short paper's biggest stated gap. Both sealed batches are spent, so this is **not** a sealed test.
  - PRT Tree's labels are already fixed: the sealed-2 C runs (out_sealed2, 4 seeds), the dev runs of the same models, and B (out_final) on sealed 1.
  - Only the rivals are new, and none is tuned on these sets.
- **Rivals, each in its authors' default inference:**
  - TabClustPFN (step-10000 checkpoint, auto K, z-norm)
  - Cluster-PFN (2-D "hard" and "easy" checkpoints, auto K)
  - self-tuning spectral clustering (Zelnik-Manor & Perona local scaling, 7th neighbour; K by the largest eigengap over 2–20)
  - HDBSCAN with min size picked per set by DBCV over {5, 10, 15, 20, 25, 30, 40, 50}
- **Shown as ceilings, not rivals:** TabClustPFN and Cluster-PFN told the true K (capped at 10, their limit), and HDBSCAN with its best min size per set (chosen with the labels).
- **Sets:** the same 260-point versions of sealed 2 (main, 30 sets), the 143 dev sets, and sealed 1 (32 sets, against B).
- **Reported:** mean ARI, paired bootstrap 95% CI, W-L, and the family bootstrap for sealed 2.
- **Rule:** "PRT Tree beats X" only if the 95% CI is above 0. A Cluster-PFN checkpoint counts as one rival per checkpoint, with no picking the better one after the fact. Every result goes in the paper, whichever way it falls.

## Sealed batch 3: a different kind of data (written Dec 27, 2026, before building it or running anything on it)
- **Why:** batch 2 looked like the practice data (hand-drawn shapes) and had no sets with 10+ groups.
- **Part A, UMAP maps of labelled real datasets** (`make_sealed3.py`, built on Vast):
  - **Source:** OpenML active datasets with 3–30 classes, 500–200,000 rows, at least 4 numeric features, the class as the only non-numeric column, and no missing values.
  - **Excluded:**
    - every OpenML id that Learning to Cluster ever touched (`data/ltc_exclude.json`, 667 ids), plus any dataset sharing a name with one of them
    - generator-made sets (names with BNG, fri_, RandomRBF, Hyperplane, SEA, Agrawal, Stagger, LED, waveform, synthetic, TabClustPFN)
    - repeat versions of the same name (the lowest id is kept)
  - Datasets are taken in id order until 60 are kept.
  - **Recipe:** up to 3,000 random rows (seeded by name), standardised, then 2-D UMAP (15 neighbours, min_dist 0.1, random_state 0). Then the usual recipe: 260 points, axes scaled to .05–.95, and a version with all 3,000.
- **Part B, real 2-D data:** OpenML datasets with exactly 2 numeric features plus a class (2–30 classes, at least 200 rows), with the same exclusions. Names of any dev, lockbox or batch-2 set are also excluded. Taken in id order, up to 15 kept, with no UMAP.
- **Difficulty filter, applied the same way to every candidate:** c = the better ARI of k-means and Genie, both told the true K, on the 260-point version. A set is kept only if 0.3 ≤ c ≤ 0.95, meaning the groups are visible but not trivial.
  - The filter uses no PRT Tree output and no rival that has to choose K.
  - (I first floated "drop sets where k-means + silhouette scores above 0.8". I rejected it before running anything, because it would throw out exactly the sets where the main rival does well.)
  - The builder prints only names, sizes, group counts and keep/drop. It prints no scores.
- **Frozen version:** same as batch 2. Model C, `--abl none,wide --data v1`, 100 minutes, seeds 0–3, trained fresh. The read-out is picked on synthetic val.
- **Gate:** C's dev mean beats k-means + silhouette and Genie + silhouette.
- **Win:** C's seed-averaged mean on batch 3 (260 points) beats k-means + silhouette and Genie + silhouette, with both 95% paired intervals above 0.
- **Also reported, whichever way it falls:**
  - parts A and B separately, and the sets with 10+ groups
  - the 3,000/5,000-point version
  - HDBSCAN, GMM, Ward, Genie told K, TabClustPFN, Cluster-PFN, self-tuning spectral, and HDBSCAN by DBCV
- **Scored once.** The trained models are pulled home this time, so later tests don't need retraining.

### Head-to-head result (Dec 27, run once on the 260-point sets; PRT Tree labels unchanged)
- **Sealed 2, PRT Tree 0.709. PRT minus each rival [95% CI] (family CI):**
  - TabClustPFN 0.510: +0.199 [+0.122, +0.279] (+0.115, +0.282)
  - Cluster-PFN hard 0.566: +0.144 [+0.047, +0.241] (+0.029, +0.232)
  - Cluster-PFN easy 0.511: +0.198 [+0.086, +0.305]
  - self-tuning spectral 0.249: +0.460
  - HDBSCAN by DBCV 0.583: +0.126 [+0.021, +0.223] (+0.004, +0.235)
- **Ceilings on sealed 2:**
  - TabClustPFN told K 0.544
  - Cluster-PFN told K 0.607
  - HDBSCAN best min size by labels 0.702 (+0.007, a tie)
- **Dev, 143 sets:** PRT 0.718 vs TabClustPFN 0.584, Cluster-PFN hard 0.580, HDBSCAN by DBCV 0.550, all CIs above 0.
- **Sealed 1 (B, 0.520):** vs TabClustPFN 0.311, Cluster-PFN hard 0.274, HDBSCAN by DBCV 0.355, all CIs above 0.
- **Rule met against every rival on sealed 2.**
- **Caveat:** spectral is my own implementation of self-tuning plus the eigengap. The eigengap often picks a poor K, so its score is a weak reference, not a strong rival.

### Sealed batch 3: attempt 1 broke (Dec 27, written before attempt 2 ran)
- **What went wrong:** a loader bug, not a choice. sklearn 1.9's pandas ARFF reader crashes (`TypeError: expected string ... got 'int'`) on datasets whose categories are numbers, and it refuses sparse ARFF (`ValueError`). 50 of the 58 UMAP candidates failed to load, and so did the only real 2-D candidate (prnn_synth). Only 2 sets survived: isolet (26 groups) and internet_firewall (4 groups). A 2-set batch can't test anything.
- **Already seen from attempt 1 (disclosed):**
  - Gate open: C 0.718 vs k-means + sil 0.668 and Genie + sil 0.622 on dev.
  - On the 2 sets, 260 points: C 0.503, k-means + sil 0.198, Genie + sil 0.198, HDBSCAN by DBCV 0.353, TabClustPFN 0.450, Cluster-PFN hard 0.299.
  - Full version: C 0.438, k-means + sil 0.259, Genie + sil 0.510.
- **Attempt 2:**
  - Same recipe, same filter, same rule, and the same 4 trained models. No retraining and nothing tuned.
  - The only change is the loader: it falls back to the liac-arff reader on those errors. Sparse sets are row-sampled before densifying.
  - Datasets that loaded in attempt 1 go through exactly the same code path, so isolet and internet_firewall come out identical.
  - Candidates are processed in parallel and kept in id order, which gives the same result as running them one after another.
- **Reporting:** the rule is applied once, to attempt 2's full batch. I also report the result with isolet and internet_firewall removed, since their scores were seen.
- **Attempt 2, restart (10:18):** the forked parallel workers crashed (`fork() called from a process already using GNU OpenMP`) and the build hung before keeping any set. I switched the workers to "spawn" and restarted the build. Nothing else changed, and no scores existed yet.

### Sealed batch 3 result (Dec 27, attempt 2, scored once): NOT A WIN. Batch 3 is SPENT.
- **Batch:** 11 UMAP sets, 6 of them with 10+ groups, 0 load failures. Part B ended up empty: the one real 2-D candidate, prnn_synth, failed the filter. sha256 6e516d7bebe40003.
- **Rule, 260 points, 4-seed mean. PRT Tree 0.386. PRT minus rival [95% CI]:**
  - k-means + silhouette 0.366: +0.020 [−0.078, +0.148], W-L 5-6. A tie, so the rule fails.
  - Genie + silhouette 0.302: +0.084 [+0.012, +0.191], W-L 8-3. A win.
- **10+ groups (6 sets):** PRT 0.355 vs k-means + sil 0.448, **−0.093 [−0.145, −0.037]**. A clear loss, confirming the many-group weakness.
  - PRT also loses here to HDBSCAN (−0.070), GMM by BIC (−0.076) and spectral (−0.070).
- **Fewer than 10 groups (5 sets):** PRT 0.423 vs k-means + sil 0.267, +0.156 [+0.006, +0.373]. Genie + sil is +0.152 [+0.004, +0.366].
- **Without the 2 sets seen in attempt 1 (9 sets):** PRT 0.364.
  - vs k-means + sil: −0.039 [−0.103, +0.034]
  - vs Genie + sil: +0.039 [−0.001, +0.088]
  - Both are ties.
- **Full version (3,000 points):**
  - PRT 0.347 vs k-means + sil 0.406: −0.059 [−0.183, +0.088]
  - vs Genie + sil 0.354: −0.007
  - vs HDBSCAN 0.196: +0.151 [+0.035, +0.278]
- **Learned rivals, 260 points:**
  - TabClustPFN 0.421: −0.035 [−0.111, +0.034]. A tie, and its first-ever edge over PRT Tree.
  - Cluster-PFN hard 0.320: +0.066 [−0.014, +0.146]
  - HDBSCAN by DBCV 0.336: +0.050
  - HDBSCAN best by labels 0.397: −0.011
  - spectral 0.353
- **Ceiling:** Genie told K scores 0.543, and every method is far below it. UMAP maps of real data are hard for everyone.
- **Reading:** PRT Tree's lead holds on maps with a few groups, but it is gone on maps with 10+ groups, the case its practice data barely covers. It's the next thing to fix: train with more groups and more points. It is not something to tune on this batch.
- Full numbers are in `out_sealed3b/scored.json` (from `score_sealed3.py`).

## Extra rivals: the K-free classics not yet tested properly (written Dec 27, before running)
- **Why:** a Dec 2026 benchmark (arXiv 2612.30845) names eigengap spectral clustering and HDBSCAN the best K-free choices for non-convex data. My earlier spectral run was a single home-made variant (0.249 on sealed 2). Genie had only been run with silhouette.
- **Methods** (`rivals3.py`), all CPU:
  - Spectral with eigengap K over 2–20, in 4 variants: k-NN graph with k = 10 or 15, and self-tuning local scaling at neighbour 7 or 14.
  - Genie (gini 0.3) with K over 2–20, chosen by one of 7 validity indices from `genieclust`: silhouette, weighted silhouette, WCNN, DuNN-OWA, generalised Dunn (4,2), Calinski–Harabasz, Davies–Bouldin.
  - Density peaks (Rodriguez & Laio) with automatic centres, in 2 variants: the largest gap in γ, or γ more than 3 SD above its mean.
  - Mean shift (bandwidth estimated), affinity propagation (median preference), OPTICS (min_samples 5).
- **Choosing variants:** each family with variants (spectral, Genie + index, density peaks) is represented by the ONE variant with the best mean ARI on the 143 dev sets. All variants are also reported.
- **Comparison:** PRT Tree's existing, fixed per-set scores against each chosen rival, using paired bootstrap 95% CIs, on:
  - sealed 2 (30 sets, family CI too)
  - sealed 3 (11 maps)
  - sealed 1 (32 sets, model B)
  - dev
- **Status:** the batches are already open, so this is a post-hoc comparison like the head-to-head, not a sealed test. PRT Tree is not changed or re-run.
- **Claim it decides:** if no chosen rival beats PRT Tree on sealed 2 with its CI above 0, the paper may say "beats every K-free method we tested". If one does, the paper says so.

### Extra rivals result (Dec 27, run once): the claim HOLDS
- **Chosen on dev:** spectral = local scaling at neighbour 14 (0.507), Genie + silhouette with K up to 20 (0.622), density peaks = 3 SD (0.462). Mean shift 0.581, affinity propagation 0.404, OPTICS 0.120.
- **Sealed 2, PRT Tree 0.709.** Every rival is below it with the CI above 0, under the family bootstrap too:
  - Genie + sil 0.496: +0.213 [+0.105, +0.319]
  - mean shift 0.491: +0.218
  - spectral 0.384: +0.326
  - affinity propagation 0.376: +0.333
  - density peaks 0.342: +0.367
  - OPTICS 0.087: +0.622
  - Even the best variant picked in hindsight is Genie + sil at 0.496.
- **Sealed 1 and dev:** every CI is above 0.
- **Sealed 3 (UMAP, 11 maps):** spectral 0.427 (−0.041), affinity propagation 0.416 (−0.030) and Genie + sil 0.413 (−0.027) all tie PRT Tree at 0.386. PRT beats density peaks, mean shift and OPTICS.
- **Allowed claim:** "beats every K-free method we tested on the shape benchmarks". On real-data maps it does not.
