# Virtual Embryo Challenge — Tasks 1 and 3

This project predicts E12.5 single-cell gene expression from earlier developmental stages (Task 1) and simulates the effect of β-catenin knockout on the E8.75 heart sample (Task 3). [Virtual Embryo Challenge](https://virtualembryo.ai/challenge)

## Task 1 — E12.5 expression prediction

### Current Strategy

1. Pretrain a Hurdle VAE on official and external single-cell datasets.
2. Build BBKNN neighbors in HVG–PCA space. Use connectivity-weighted contrastive learning and ordinal stage supervision to shape the latent representation.
3. Jointly optimize the pretrained VAE and a randomly initialized OT flow between adjacent observed stages within each dataset. Retain the VAE objectives and anchor posterior means to the pretrained embeddings.
4. Use marker-based annotations to remove the foregut-like epithelial (C9) and hepatic/hepatoblast-like (C17) clusters, consistent with the heart dissection protocol. Retain the neural crest/peripheral neural-like cluster (C3) and randomly remove 500 cells from the pooled C1/C5 mesenchymal clusters (seed 2026). Cluster IDs refer to this prediction. [Official sampling protocol](https://virtualembryo.ai/challenge/data-protocol)
5. Apply post-processing to the predicted expression.
6. Multiply the post-processed log-normalized expression values by 1.05.
7. Randomly remove 200 of the 975 cells annotated as endocardial/endothelial, sampling across the three subtypes together (seed 2026).
8. Adjust the predicted expression values.
9. Shuffle the cell rows using random seed 2026.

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

The E12.5 prediction retains **4,031 of 5,118 predicted cells**, including 775 endocardial/endothelial cells (19.23%).

| Submission | Overall | de_score | de_direction | mmd_u | variogram |
| --- | ---: | ---: | ---: | ---: | ---: |
| E12.5 prediction | **79.65** | 73.3 | 84.0 | 81.9 | 78.7 |

### Predicted E12.5

Both panels show the expression UMAP for the 4,231 cells before expression post-processing and endocardial/endothelial downsampling. The left panel shows provisional marker annotations and the right panel shows the cell types of the E10.5 input cells.

<img src="docs/figures/task1_e12p5_umap.png" alt="E12.5 UMAP: annotation on the left and E10.5 source cell type on the right" width="900">

## Task 3 — β-catenin knockout at E8.75

### Current Strategy

We use E8.5 wild-type (WT) cells as the expression baseline for the E8.75 prediction because we hypothesize that delayed cardiac development after β-catenin knockout leaves some cells in earlier expression states.

1. Match the 6,000 baseline cells to the E8.5 WT heart atlas by 3D coordinates. Verify each match across all 500 genes and transfer the most detailed available cell-type annotation.
2. Adjust cell proportions using E8.75 WT as the reference. Retain 3 of 222 LPM cells, 6 of 363 SOM cells, 10 of 279 caudal epiblast cells and 4 of 66 hindgut cells. Removing the 61 cells labeled `Unknown` leaves 5,032 cells.
3. Model the reduction in *Isl1* expression reported in the anterior and posterior second heart field of MesP1-Cre β-catenin mutants. In the simulation, retain 8 of 47 anterior and 1 of 7 posterior *Isl1*-positive cells. [Klaus et al., PNAS (2007), Fig. 3B–C](https://pmc.ncbi.nlm.nih.gov/articles/PMC2141811/)
4. Model the shortened outflow tract observed in the mutants. Use 3D coordinates to select and remove 9 of 78 outflow tract/right ventricular cardiomyocytes on the presumed outflow tract side. Each retained cell contributes its original WT expression profile and coordinates. [Klaus et al., PNAS (2007), Fig. 3D–E](https://pmc.ncbi.nlm.nih.gov/articles/PMC2141811/)
5. Among the 4,368 E8.5 cells whose types are also represented at E8.25 late, replace half with E8.25 late WT cells. Pair cells by type across all 33 matched types and by *Isl1* detection status within the anterior and posterior second heart fields.

### Datasets

| Heart sample | Cells | Use |
| --- | ---: | --- |
| E8.25 late WT | 58,716 | Donor cells for within-type replacement |
| E8.5 WT | 23,710 | Source of the 6,000 baseline cells |
| E8.75 WT | 24,826 | Reference for stage-specific proportions and joint UMAP |
| E8.75 Gata4 knockout, replicate 1 | 42,257 | Joint UMAP comparison |
| E8.75 Gata4 knockout, replicate 2 | 46,396 | Joint UMAP comparison |

LPM, SOM, caudal epiblast and hindgut each account for less than 0.2% of the E8.75 WT sample. The percentages below use all cells in each WT sample.

<img src="docs/figures/task3_wt_stage_proportions.png" alt="Proportions of LPM, SOM, caudal epiblast and hindgut cells in the full E8.5 and E8.75 WT samples." width="900">

### Submission Score

The final prediction contains **4,978 cells** across 40 detailed types, with 2,794 from E8.5 WT and 2,184 from E8.25 late WT.

| Submission | Overall | de_score | de_direction | severity_slope | mmd_u | variogram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E8.75 β-catenin knockout | **72.38** | 63.2 | 70.8 | 94.2 | 61.0 | 60.4 |

### Predicted E8.75

The expression UMAP shows the 4,978 selected E8.5 WT cells before donor replacement, colored by their 40 detailed cell types. The embedding was fitted jointly with E8.75 WT and both E8.75 Gata4 knockout replicates.

<img src="docs/figures/task3_beta_catenin_ko_umap.png" alt="Expression UMAP of 4,978 simulated β-catenin knockout cells, colored and numbered by detailed cell type. The legend gives cell counts for all 40 types." width="900">
