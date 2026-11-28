# Virtual Embryo Challenge

🎉 **Congratulations, Team Mechano!**

On the provisional P3 test leaderboard, our team from **Fudan University** ranks **second overall in the Human Team track** (246.7 points) and **first on Task 1 across both tracks** (89.0 points). [Official leaderboard](https://virtualembryo.ai/challenge/leaderboard)

## Task 1 — E12.5 heart expression prediction

### Initial Strategy

Before we identified the sequencing protocol for the E12.5 target, we trained a hurdle VAE and an optimal transport flow on gene expression data from multiple developmental stages. We used the model to predict E12.5 heart expression from the official E10.5 cells. Using marker genes, we excluded foregut-like and hepatic-like cells, then randomly removed 500 cells across two mesenchymal clusters. [Official heart dissection protocol](https://virtualembryo.ai/challenge/data-protocol)

#### Datasets

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 53,618 | E8.5, E9.5, E10.5 |
| E-MTAB-6967 | 24,741 | E6.75, E7.0, E7.25, E7.5, E7.75, E8.0, E8.25, E8.5 |
| GSE150817 | 67,330 | E14.5, E16.5, E18.5, P0, P4, P7 |
| GSE193346 | 16,773 | E14.5, E15.5, E16.5, E17.5, E18.5, P1, P2, P3, P4, P5, P7, P8, P9 |
| **Total** | **162,462** | **24 distinct stages** |

> [!IMPORTANT]
> **We learned that the official E10.5 and E12.5 heart samples were profiled by single-nucleus multiomics.** The organizers used 10x Chromium Multiome to measure RNA expression and chromatin accessibility in the same nucleus. Task 1 uses the RNA measurements, so we chose embryonic heart references collected with the same type of assay. [Official sequencing protocol](https://virtualembryo.ai/challenge/data-protocol#multiome) · [Sampling by stage](https://virtualembryo.ai/challenge/data-protocol#sampling)

### Current Strategy

We pretrained a hurdle variational autoencoder (VAE) with a 192-dimensional latent space. Its decoder uses a Bernoulli model for whether a gene is detected in a nucleus and a Gamma distribution for its log-normalized expression level given detection. We then jointly trained the VAE and a flow model using optimal transport to align cell populations across adjacent stages. We used the official E10.5 RNA profiles to predict gene expression at E12.5.

[Hurdle VAE and latent flow](code/task1/model.py) · [Minibatch optimal transport](code/task1/transport.py) · [Joint training objective](code/task1/objectives.py)

#### Datasets

Measured RNA cohorts used for training.

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 4,031 | E10.5 |
| GSE244783 | 13,726 | E8.5, E16.5 |
| GSE272154 (wild type) | 5,340 | E14.5 |
| **Total** | **23,097** | **4 distinct stages** |

## Task 2 — Spatial expression prediction

### E7.75 embryo interpolation

We generated 4,000 predicted E7.75 cell profiles on a 497-gene MERFISH panel and assigned each profile a 3D position.

**Expression interpolation.** We sampled 2,048 cells from each of four embryonic stages to train a graph autoencoder. The encoder learned a 32-dimensional representation of each cell from its expression, its aligned coordinates and information from its 15 nearest spatial neighbors. We combined distances in this representation with distances in physical space to compute a Sinkhorn optimal transport plan between E7.5 and E8.0, with uniform cell weights within each stage. To represent the temporal midpoint, we sampled cell pairs with replacement and, for each pair, copied the complete measured expression profile of one cell, choosing either stage with equal probability.

**Spatial reconstruction.** We aligned the E7.5 and E8.0 embryos using the expression-weighted centroids of shared genes. We then matched spatial positions one-to-one across the two stages and chose one position from each pair with equal probability to form an E7.75 template.

We kept each expression profile fixed and matched its position in our earlier E7.25-based layout to a position in the template. To guide the deformation, we compared the spatial distributions of 128 genes using optimal transport and grouped them into 12 programs. We smoothed cell displacements more strongly between neighbors with similar program activity, then restored the root-mean-square radius of the starting layout. The comparison of gene distributions was inspired by [GeneSPOT](https://github.com/YSTLab/GeneSPOT).

[Expression interpolation](code/task2/interpolate_expression.py) · [Spatial reconstruction](code/task2/interpolate_space.py)

#### Datasets

Cell counts refer to the official embryo MERFISH data before sampling.

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 63,724 | E6.75, E7.25, E7.5, E8.0 |
| **Total** | **63,724** | **4 distinct stages** |

### E12.5 heart extrapolation

We translated the Task 1 E12.5 heart RNA forecast into MERFISH expression profiles on the 500-gene heart panel. We then assigned each expression profile a 3D position.

**RNA-to-MERFISH translation.** We learned the mapping from two unpaired E10.5 assays. We first trained a 32-dimensional variational autoencoder on MERFISH counts to model each cell’s gene proportions and total molecule count. We then froze the MERFISH model and trained an RNA encoder to match each RNA nucleus to the latent distribution of its 24 nearest MERFISH cells on the shared panel, using compatible cell-type annotations where available. At inference, we passed the Task 1 E12.5 profiles through the RNA encoder and MERFISH decoder to sample molecule counts.

We adjusted cell-type proportions and downsampled the predicted MERFISH counts to reduce the number of molecules per cell.

**Spatial reconstruction.** We kept the resulting expression matrix and its row order fixed. We used the official E10.5 MERFISH data to learn 32 expression states in a 30-dimensional PCA space and selected distinct E10.5 positions as anchors for the predicted cells. For each anchor, we averaged the PCA coordinates of its 32 nearest neighbors in physical space. Within each expression state, we matched predicted cells one-to-one to the anchors whose neighborhood averages best fit their expression. Finally, we estimated the change in root-mean-square radius of cardiomyocytes between E9.5 and E10.5 and used that trend to scale the centered anchor coordinates.

[RNA-to-MERFISH translation](code/task2/translate_expression.py) · [Cross-assay neighbors](code/task2/expression_anchors.py) · [Cell-type proportions and count downsampling](code/task2/adjust_composition.py) · [Spatial extrapolation](code/task2/extrapolate_space.py)

#### Datasets

Cell counts cover the measured datasets only. We trained the translator on the E10.5 assays and applied it to the Task 1 E12.5 RNA prediction. The E9.5 MERFISH data provided the earlier reference for heart size.

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official heart nuclear RNA | 24,979 | E10.5 |
| Official MERFISH (heart task) | 221,606 | E9.5, E10.5 |
| Task 1 heart RNA prediction | — | E12.5 |
| **Total** | **246,585 measured** | **3 distinct stages** |

## Task 3 — E8.75 β-catenin knockout prediction

### Current Strategy

1. **Wild-type template.** Loss of β-catenin in early mouse mesoderm impairs cardiac looping and right ventricular development. We hypothesized that some cells in the E8.75 knockout heart would retain earlier developmental states, so we started with 6,000 E8.5 wild-type (WT) cells. We retained fewer cells from tissues that were rare in the E8.75 WT heart. [Klaus et al., 2007](https://pubmed.ncbi.nlm.nih.gov/18000065/)
2. **Expression in the *Mesp1* lineage.** In mouse cardiac progenitors, Wnt/β-catenin signaling influences *Gata4* expression through BMP4. This link motivated us to use *Gata4* knockout expression as a proxy for the response to β-catenin loss. For cells annotated as likely *Mesp1* descendants, we replaced the WT expression profiles with measured profiles from two E8.75 *Gata4* knockout samples. Each sample supplied 50% of the replacement profiles. We retained the WT profiles at the other positions, then scaled all expression values by the same factor. [Klaus et al., 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3390862/)

#### Datasets

Cell counts refer to the official MERFISH samples before selection.

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official WT heart | 23,710 | E8.5 |
| Official WT heart | 24,826 | E8.75 |
| Official *Gata4* knockout, replicate 1 | 42,257 | E8.75 |
| Official *Gata4* knockout, replicate 2 | 46,396 | E8.75 |
| **Total** | **137,189** | **2 distinct stages** |

## License

Our original code is distributed under the [MIT License](LICENSE). External datasets retain their respective terms of use. The official datasets are governed by the [Virtual Embryo Challenge Terms of Use](https://virtualembryo.ai/challenge/terms).

## Acknowledgments

We thank the Virtual Embryo Challenge organizers for running the competition and Dr. Qingquan Zhang, Dr. Neil Chi, and the Chi lab at UC San Diego for generating the challenge datasets. We also thank the researchers who shared the external datasets listed above.
