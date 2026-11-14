# Virtual Embryo — Task 1

Experiments for [Virtual Embryo Challenge](https://virtualembryo.ai/challenge) Task 1: predicting E12.5 single-cell gene expression from earlier developmental stages.

## Current Strategy

1. Pretrain a Hurdle VAE on official and external single-cell datasets.
2. Build BBKNN neighbors in HVG–PCA space. Use connectivity-weighted contrastive learning and ordinal stage supervision to shape the latent representation.
3. Jointly optimize the pretrained VAE and a randomly initialized OT flow between adjacent observed stages within each dataset. Retain the VAE objectives and anchor posterior means to the pretrained embeddings.
4. Filter likely non-cardiac populations from E12.5 predictions using marker-based annotation, reflecting the [official sampling protocol](https://virtualembryo.ai/challenge/data-protocol): hearts were dissected with most surrounding tissue removed. Downsample selected mesenchymal clusters.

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

Latest E12.5 submission retains **4,231 of 5,118 cells**: remove foregut-like epithelial (C9) and hepatic/hepatoblast-like (C17) clusters, then randomly remove 500 cells from the pooled C1/C5 mesenchymal clusters (seed 2026). Neural crest/peripheral neural-like cells (C3) are retained. Cluster IDs are specific to this prediction.

| Submission | Overall | de_score | de_direction | mmd_u | variogram |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint VAE–flow + filtering and resampling | **76.62** | 74.0 | 82.7 | 72.4 | 78.6 |

Submission file: `predicted_E12.5_otfm_4231_filtered_C9_C17_C1_C5_minus500.h5ad`.

## Predicted E12.5

The same expression UMAP for the 4,231 submitted cells, colored by provisional marker annotations and E10.5 source cell types. Source labels describe the input cells, not the predicted identities.

<img src="docs/figures/task1_e12p5_annotation.png" alt="E12.5 annotation" width="600" height="350">

<img src="docs/figures/task1_e12p5_source_celltype.png" alt="E12.5 colored by E10.5 source cell type" width="600" height="350">
