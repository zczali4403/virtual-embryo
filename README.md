# Virtual Embryo Challenge

## Task 1 — E12.5 heart expression prediction

### Initial Strategy

Before we identified the sequencing protocol for the E12.5 target, we trained a hurdle VAE and an optimal transport flow on gene expression data from multiple developmental stages. We used the model to predict E12.5 heart expression from the official E10.5 cells. Using marker genes, we excluded foregut-like and hepatic-like cells, then randomly removed 500 cells across two mesenchymal clusters. [Official heart dissection protocol](https://virtualembryo.ai/challenge/data-protocol)

### Datasets

Cell counts are from the training data after preprocessing.

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 53,618 | E8.5, E9.5, E10.5 |
| E-MTAB-6967 | 24,741 | E6.75, E7.0, E7.25, E7.5, E7.75, E8.0, E8.25, E8.5 |
| GSE150817 | 67,330 | E14.5, E16.5, E18.5, P0, P4, P7 |
| GSE193346 | 16,773 | E14.5, E15.5, E16.5, E17.5, E18.5, P1, P2, P3, P4, P5, P7, P8, P9 |
| **Total** | **162,462** | **24 distinct stages** |
