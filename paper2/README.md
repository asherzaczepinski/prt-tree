# PRT-ND: preliminary technical report

**PRT-ND: Clustering Multi-Dimensional Data Without Knowing K, and a Rotary-Position Pitfall in Low Dimensions**
Asher Zaczepinski · December 2026 · preliminary (development results; the pre-registered sealed test has not been run)

- PDF: [`prt_nd_preliminary.pdf`](prt_nd_preliminary.pdf) · source: [`prt_nd_preliminary.tex`](prt_nd_preliminary.tex)
- Extends PRT Tree (this repository) from 2-D to any number of features.
- Main finding: multi-axis rotary positions with one frequency per axis alias in low intrinsic dimension, and many informative axes
  mask the problem; giving each axis a short and a long wavelength fixes it.
- Development result (16 real multi-dimensional sets, 4 trainings): 0.474 ARI vs 0.363 for k-means + silhouette
  (+0.110, 95% CI [+0.045, +0.181]) and 0.300 for UMAP + HDBSCAN (+0.174, 95% CI [+0.052, +0.313]).
- Code and models for PRT-ND will be released with the final version.
