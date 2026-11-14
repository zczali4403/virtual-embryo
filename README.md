# Virtual Embryo — Task 1

Experiments for [Virtual Embryo Challenge](https://virtualembryo.ai/challenge) Task 1: predicting E12.5 single-cell gene expression from earlier developmental stages.

## Current Strategy

1. Pretrain a Hurdle VAE on official and external datasets.
2. Build BBKNN neighbors in HVG–PCA space. Use connectivity-weighted contrastive learning and ordinal stage supervision to shape the latent representation.
3. Jointly optimize the pretrained VAE and a randomly initialized OT flow between adjacent observed stages within each dataset. Retain the VAE objectives and anchor posterior means to the pretrained embeddings.
4. Filter likely non-cardiac populations from E12.5 predictions using marker-based annotation, reflecting the [official sampling protocol](https://virtualembryo.ai/challenge/data-protocol): hearts were dissected with most surrounding tissue removed.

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

Latest E12.5 submission: exclude foregut-like epithelial (C11) and hepatic/hepatoblast-like (C15) clusters, retain neural crest/peripheral neural-like cells (C5), and keep 4,836 of 5,118 generated cells.

| Submission | Overall | de_score | de_direction | mmd_u | variogram |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous joint VAE–flow | 74.91 | 72.5 | 81.9 | 69.5 | 77.3 |
| Remove C5, C11, C15 | 75.43 | 72.7 | 82.3 | 70.0 | 78.5 |
| Remove C11, C15; retain C5 | **75.59** | — | — | — | — |

## TODO

- [ ] Combine official E8.5, E9.5, and E10.5 observations for E12.5 inference.
- [ ] Explore the Gene Embedding Hub on Hugging Face for gene representations that could improve the model.
