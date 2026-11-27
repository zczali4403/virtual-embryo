# Virtual Embryo Challenge

## Task 1 — E12.5 heart expression prediction

### Initial Strategy

We developed this approach before we identified the sequencing protocol used for the E12.5 target data.

1. Pretrain a hurdle variational autoencoder (VAE) on 162,462 cells from the official data, E-MTAB-6967, GSE150817, and GSE193346. Build a batch-balanced nearest-neighbor graph (BBKNN) in PCA space using highly variable genes. Train the VAE with connectivity-weighted contrastive learning and ordinal stage supervision.
2. Jointly train the pretrained VAE and an optimal transport (OT) flow between adjacent observed stages within each dataset. Retain the VAE training objectives and anchor the latent posterior means to their pretrained values.
3. Encode the official E10.5 source cells, advance their latent states to E12.5 with the flow, and decode the predicted expression profiles.
4. Use marker genes to identify and remove 353 foregut-like epithelial cells (C9) and 34 hepatic/hepatoblast-like cells (C17). Retain the neural crest/peripheral neural-like cluster (C3). Pool the two mesenchymal clusters (C1 and C5) and randomly remove 500 cells in total without replacement (seed 2026). [Official heart dissection protocol](https://virtualembryo.ai/challenge/data-protocol)

### Datasets

Cell counts are from the training data after preprocessing.

| Dataset | Cells | Stages |
| --- | ---: | --- |
| Official | 53,618 | E8.5, E9.5, E10.5 |
| E-MTAB-6967 | 24,741 | E6.75, E7.0, E7.25, E7.5, E7.75, E8.0, E8.25, E8.5 |
| GSE150817 | 67,330 | E14.5, E16.5, E18.5, P0, P4, P7 |
| GSE193346 | 16,773 | E14.5, E15.5, E16.5, E17.5, E18.5, P1, P2, P3, P4, P5, P7, P8, P9 |
| **Total** | **162,462** | **24 distinct stages** |
