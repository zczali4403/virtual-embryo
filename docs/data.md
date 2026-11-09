# Data

Place prepared `.h5ad` files under `data/`. Paths can be overridden through the training CLI. Data downloads and upstream conversion scripts are not included.

## Inputs

Paths below are relative to `data/`; annotation columns belong to `obs`.

| Dataset | File | Stage column | Cell type column |
| --- | --- | --- | --- |
| Official | `official_data/task1/cleaned/{E8.5,E9.5,E10.5}_RNA.h5ad` | From filename | `celltype` |
| E-MTAB-6967 | `E-MTAB-6967/E-MTAB-6967.h5ad` | `stage` | `celltype` |
| Figshare | `figshare_29088062/figshare_29088062.h5ad` | `time` | `celltype` |
| GSE150817 | `GSE150817/GSE150817.h5ad` | `stage` | `cell_type` |
| GSE193346 | `GSE193346/GSE193346.h5ad` | `stage` | `cell_type_spec` |

- Official `X`: `log1p(CP10K)`, CSR or CSC, with the same 32,285 genes in the same order across stages.
- External `X`: raw integer counts in CSR format. Gene symbols come from `var['gene_symbol']`, falling back to `var_names`.
- Cell IDs must be unique within each file. E-MTAB input contains preselected heart-associated singlets; Figshare input contains WT cells.

## Training preparation

[vae/data.py](../code/task1/vae/data.py) handles:

- **Stages:** all explicit Figshare stages; other external datasets retain E ≤ 9.5, E > 13.5, and P stages. Mixed stages are removed.
- **Expression:** normalize external counts using full-panel totals, align to official genes, sum duplicate symbols before `log1p`, and mask unmeasured genes.
- **Metadata:** preserve annotations as `source`, `stage`, and `celltype_original`; cell types are not harmonized across datasets.

Existing expression caches are reused. Use a new cache directory when changing inputs or selection rules.
