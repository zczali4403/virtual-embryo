# Virtual Embryo Challenge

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

### Revised Strategy for Single-Nucleus RNA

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
