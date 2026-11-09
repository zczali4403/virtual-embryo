# Virtual Embryo — Task 1

Experiments for [Virtual Embryo Challenge](https://virtualembryo.ai/challenge) Task 1: predicting E12.5 single-cell gene expression from earlier developmental stages.

## Current Strategy

1. Train a Hurdle VAE on official and external datasets.
2. Build BBKNN neighbors in HVG–PCA space. Use connectivity-weighted contrastive learning and ordinal stage supervision to shape the latent representation.
3. Train a randomly initialized OT flow between adjacent observed stages within each dataset. Compare a frozen VAE baseline with joint optimization from the same pretrained VAE, retaining its objectives and anchoring posterior means to its original embeddings.

## Datasets

Cell counts after preprocessing:

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 53,618 | E8.5, E9.5, E10.5 |
| E-MTAB-6967 | 24,741 | E6.75, E7.0, E7.25, E7.5, E7.75, E8.0, E8.25, E8.5 |
| Figshare 29088062 | 57,923 | E10.5, E11.5, E12.5, E13.5 |
| GSE150817 | 67,330 | E14.5, E16.5, E18.5, P0, P4, P7 |
| GSE193346 | 16,773 | E14.5, E15.5, E16.5, E17.5, E18.5, P1, P2, P3, P4, P5, P7, P8, P9 |
| **Total** | **220,385** | **27 distinct stages** |

## Submission Score

Frozen VAE baseline:

| Overall | de_score | de_direction | mmd_u | variogram |
| ---: | ---: | ---: | ---: | ---: |
| **71.07** | 67.5 | 80.0 | 64.7 | 74.0 |

## TODO

- [ ] Combine official E8.5, E9.5, and E10.5 observations for E12.5 inference.
- [ ] Evaluate joint optimization against the frozen VAE baseline.
- [ ] Explore the Gene Embedding Hub on Hugging Face for gene representations that could improve the model.
