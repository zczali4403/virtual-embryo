# Data

Place prepared `.h5ad` files under `data/`. Paths can be overridden through the training CLI. Data downloads and upstream conversion scripts are not included.

## Inputs

Paths below are relative to `data/`; annotation columns belong to `obs`.

| Dataset | File | Stage column | Cell type column |
| --- | --- | --- | --- |
| Official | `official_data/task1/cleaned/{E8.5,E9.5}_RNA.h5ad` | From filename | `celltype` |
| E-MTAB-6967 | `E-MTAB-6967/E-MTAB-6967.h5ad` | `stage` | `celltype` |
| GSE150817 | `GSE150817/GSE150817.h5ad` | `stage` | `cell_type` |
| GSE193346 | `GSE193346/GSE193346.h5ad` | `stage` | `cell_type_spec` |

- Official `X`: `log1p(CP10K)`, CSR or CSC, with the same 32,285 genes in the same order across stages.
- External `X`: raw integer counts in CSR format. Gene symbols come from `var['gene_symbol']`, falling back to `var_names`.
- Cell IDs must be unique within each file. E-MTAB input contains preselected heart-associated singlets.
- `--p3-validation` additionally reads official `E10.5_RNA.h5ad`; use it only after obtaining the official P3 opt-in release, for P3 preparation.

## Training preparation

[vae/data.py](../code/task1/vae/data.py) handles:

- **Stages:** external datasets retain E ≤ 9.5, E > 13.5, and P stages. Mixed/unknown stages are removed. Figshare 29088062 is excluded entirely because all its cells fall in the protected E10.5–E13.5 window. See [official rules, section 10](https://virtualembryo.ai/challenge/rules).
- **Expression:** normalize external counts using full-panel totals, align to official genes, sum duplicate symbols before `log1p`, and mask unmeasured genes.
- **Metadata:** preserve annotations as `source`, `stage`, and `celltype_original`; cell types are not harmonized across datasets.

Outputs use `output/task1/01.hurdle_vae/` for pretraining and `output/task1/02.joint_training/` for joint training. Caches and pretrained weights must satisfy the permitted-stage policy; disclose all external sources with the submission.

The current P3 run uses `--p3-validation` and 162,462 cells from four datasets. Its E12.5 submission is `output/task1/02.joint_training/predict_E10.5_to_E12.5/predicted_E12.5_otfm_4231_filtered_C9_C17_C1_C5_minus500.h5ad`; annotation removes C9/C17 and retains C3, followed by random removal of 500 cells from pooled C1/C5 (seed 2026). Re-annotate new predictions before filtering, since cluster IDs can change.
