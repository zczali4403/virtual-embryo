# Virtual Embryo Challenge — Tasks 1 and 3

This project predicts E12.5 single-cell gene expression from earlier developmental stages (Task 1) and simulates the effect of β-catenin knockout on the E8.75 heart sample (Task 3). [Virtual Embryo Challenge](https://virtualembryo.ai/challenge)

## Task 1 — E12.5 expression prediction

### Current Strategy

1. Pretrain a Hurdle VAE on official and external single-cell datasets.
2. Build BBKNN neighbors in HVG–PCA space. Use connectivity-weighted contrastive learning and ordinal stage supervision to shape the latent representation.
3. Jointly optimize the pretrained VAE and a randomly initialized OT flow between adjacent observed stages within each dataset. Retain the VAE objectives and anchor posterior means to the pretrained embeddings.
4. Filter likely non-cardiac populations from E12.5 predictions using marker-based annotation, reflecting the [official sampling protocol](https://virtualembryo.ai/challenge/data-protocol): hearts were dissected with most surrounding tissue removed. Downsample selected mesenchymal clusters.

### Datasets

Training cells after preprocessing:

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 53,618 | E8.5, E9.5, E10.5 |
| E-MTAB-6967 | 24,741 | E6.75, E7.0, E7.25, E7.5, E7.75, E8.0, E8.25, E8.5 |
| GSE150817 | 67,330 | E14.5, E16.5, E18.5, P0, P4, P7 |
| GSE193346 | 16,773 | E14.5, E15.5, E16.5, E17.5, E18.5, P1, P2, P3, P4, P5, P7, P8, P9 |
| **Total** | **162,462** | **24 distinct stages** |

### Submission Score

Latest E12.5 submission retains **4,231 of 5,118 cells**: remove foregut-like epithelial (C9) and hepatic/hepatoblast-like (C17) clusters, then randomly remove 500 cells from the pooled C1/C5 mesenchymal clusters (seed 2026). Neural crest/peripheral neural-like cells (C3) are retained. Cluster IDs are specific to this prediction.

| Submission | Overall | de_score | de_direction | mmd_u | variogram |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint VAE–flow + filtering and resampling | **76.62** | 74.0 | 82.7 | 72.4 | 78.6 |

### Predicted E12.5

The same expression UMAP for the 4,231 submitted cells, colored by provisional marker annotations and E10.5 source cell types. Source labels describe the input cells, not the predicted identities.

<img src="docs/figures/task1_e12p5_umap.png" alt="E12.5 UMAP: annotation on the left and E10.5 source cell type on the right" width="900">

## Task 3 — β-catenin knockout at E8.75

The current prediction models the knockout by changing cell proportions. Each selected cell contributes its observed E8.5 wild-type (WT) expression values across the 500 Task 3 genes and its original 3D coordinates.

1. **Identify the starting cells (6,000).** Match the baseline cells to the official E8.5 WT heart atlas by unique 3D coordinates. Confirm each match across all 500 genes and transfer the most detailed available cell-type annotation.
2. **Adjust for developmental stage (6,000 → 5,032).** Use E8.75 WT proportions to reduce four populations that are rarer at that stage. Retain 3 of 222 LPM cells, 6 of 363 SOM cells, 10 of 279 caudal epiblast cells and 4 of 66 hindgut cells. Remove the 61 cells labeled `Unknown`.

   <img src="docs/figures/task3_wt_stage_proportions.png" alt="LPM, SOM, caudal epiblast and hindgut each account for less than 0.2% of the E8.75 WT sample, down from 1.09–6.00% at E8.5." width="900">

3. **Model the knockout phenotype (5,032 → 4,978).** MesP1-Cre β-catenin mutants show reduced Isl1 expression in the anterior and posterior second heart field (SHF) and a shortened outflow tract. To model these findings, remove 39 anterior and 6 posterior SHF cells with detectable *Isl1*. This leaves 8 of 47 and 1 of 7 *Isl1*-positive cells, respectively. Remove 9 of 78 outflow tract/right ventricular cardiomyocytes using a spatial proxy for the outflow tract side. These counts are modeling choices. [Klaus et al., PNAS (2007)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2141811/)

The **4,978 selected cells span 40 detailed cell types**. The UMAP below shows the simulated cells in an embedding fitted jointly with E8.75 WT and two E8.75 Gata4 knockout replicates. Label 11 marks the 195 cells whose detailed annotation is extraembryonic endoderm. One additional cell has that source annotation and appears under anterior SHF (label 6).

<img src="docs/figures/task3_beta_catenin_ko_umap.png" alt="Expression UMAP of 4,978 simulated β-catenin knockout cells, colored and numbered by detailed cell type. The legend gives cell counts for all 40 types." width="900">
