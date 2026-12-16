# DeCo: Training-Free Basis Maps for Depth Correction

Ludvig Dillén, Sebastian Cavada, Mårten Wadenbäck, Anders Heyden,
Michael Felsberg, Magnus Oskarsson, and Viktor Larsson

[![arXiv](https://img.shields.io/badge/arXiv-2612.24222-b31b1b)](https://arxiv.org/abs/2612.24222)
[![Project page](https://img.shields.io/badge/Project%20page-DeCo-2563eb)](https://ludvigdillen.com/DeCo/)

## Overview

Depth prediction errors can vary across an image and make alignment across
views difficult. DeCo extracts a compact basis from the features entering
the last layer of a frozen depth network. A few coefficients per image
then correct the predicted log depth. In our experiments, DeCo improves
depth accuracy in sparse depth completion and in 3D reconstruction with
EPO, MP-SfM, and BLASt3R.

![DeCo method overview showing how depth-head features become basis maps for joint depth and camera refinement](assets/method-overview.png)

*Method overview. DeCo whitens the depth-head features and keeps the
leading principal components as basis maps. For multi-view refinement,
a Levenberg–Marquardt solver fits their weights and a log-depth offset
jointly with the cameras.*

## Quick start

[Install DeCo](docs/development-setup.md#depth-refinement-and-epo) and
[run it on your own images](docs/development-setup.md#quick-start).

## Reproduction

| Experiment | Reproduction guide |
| --- | --- |
| Multi-view reconstruction | [Table 1](docs/reproduce-table1.md) |
| Depth refinement in MP-SfM | [Table 2](docs/reproduce-table2.md) |
| BLASt3R and VGGT-Omega experiments | [Table 3](docs/reproduce-table3.md) |
| Sparse depth completion | [Table 4](docs/reproduce-table4.md) |
| ETH3D ablation | [Table 5](docs/reproduce-table5.md) |

## Citation

```bibtex
@article{dillen2026deco,
  title = {DeCo: Training-Free Basis Maps for Depth Correction},
  author = {Dill{\'e}n, Ludvig and Cavada, Sebastian and Wadenb{\"a}ck, M{\aa}rten and Heyden, Anders and Felsberg, Michael and Oskarsson, Magnus and Larsson, Viktor},
  journal = {arXiv preprint arXiv:2612.24222},
  year = {2026},
}
```

## License

Original DeCo code is licensed under MIT. [License text](LICENSE)

Third-party components retain their own licenses.
