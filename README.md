# Virtual Embryo — Task 1

Experiments for [Virtual Embryo Challenge](https://virtualembryo.ai/challenge) Task 1: predicting E12.5 single-cell gene expression from earlier developmental stages.

## Current Strategy

1. Pretrain a Hurdle VAE on official and external single-cell datasets.
2. Build BBKNN neighbors in HVG–PCA space. Use connectivity-weighted contrastive learning and ordinal stage supervision to shape the latent representation.
3. Jointly optimize the pretrained VAE and a randomly initialized OT flow between adjacent observed stages within each dataset. Retain the VAE objectives and anchor posterior means to the pretrained embeddings.
4. Filter likely non-cardiac populations from E12.5 predictions using marker-based annotation, reflecting the [official sampling protocol](https://virtualembryo.ai/challenge/data-protocol): hearts were dissected with most surrounding tissue removed.

## Datasets

Training cells after preprocessing:

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 53,618 | E8.5, E9.5, E10.5 |
| E-MTAB-6967 | 24,741 | E6.75, E7.0, E7.25, E7.5, E7.75, E8.0, E8.25, E8.5 |
| GSE150817 | 67,330 | E14.5, E16.5, E18.5, P0, P4, P7 |
| GSE193346 | 16,773 | E14.5, E15.5, E16.5, E17.5, E18.5, P1, P2, P3, P4, P5, P7, P8, P9 |
| **Total** | **162,462** | **24 distinct stages** |

## Submission Score

Latest E12.5 submission: keep **4,731 of 5,118 cells**, removing foregut-like epithelial (C9) and hepatic/hepatoblast-like (C17) clusters while retaining neural crest/peripheral neural-like cells (C3). Cluster IDs are specific to this prediction.

| Submission | Overall | de_score | de_direction | mmd_u | variogram |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint VAE–flow + cardiac filtering | **75.85** | 74.4 | 82.6 | 70.6 | 77.2 |

Submission file: `predicted_E12.5_otfm_4731_filtered_C9_C17.h5ad`.

## TODO

- [ ] Combine official E8.5, E9.5, and E10.5 observations for E12.5 inference.
- [ ] Explore the Gene Embedding Hub on Hugging Face for gene representations that could improve the model.
