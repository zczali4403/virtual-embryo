# Virtual Embryo Challenge

## Task 1 — E12.5 heart expression prediction

### Current Strategy

1. Pretrain a hurdle variational autoencoder (VAE) on 162,462 cells from the official data, E-MTAB-6967, GSE150817, and GSE193346. Build a batch-balanced nearest-neighbor graph (BBKNN) in PCA space using highly variable genes. Train the VAE with connectivity-weighted contrastive learning and ordinal stage supervision.
2. Jointly train the pretrained VAE and an optimal transport (OT) flow between adjacent observed stages within each dataset. Retain the VAE training objectives and anchor the latent posterior means to their pretrained values.
3. Encode the official E10.5 source cells, advance their latent states to E12.5 with the flow, and decode the predicted expression profiles.
4. Use marker genes to identify and remove 353 foregut-like epithelial cells (C9) and 34 hepatic/hepatoblast-like cells (C17). Retain the neural crest/peripheral neural-like cluster (C3). Pool the two mesenchymal clusters (C1 and C5) and randomly remove 500 cells in total without replacement (seed 2026). [Official heart dissection protocol](https://virtualembryo.ai/challenge/data-protocol)

### Submission Score

The final prediction contains **4,231 of the 5,118 predicted cells** across **32,285 genes**.

| Submission | Overall | de_score | de_direction | mmd_u | variogram |
| --- | ---: | ---: | ---: | ---: | ---: |
| E12.5 heart prediction | **76.62** | 74.0 | 82.7 | 72.4 | 78.6 |
