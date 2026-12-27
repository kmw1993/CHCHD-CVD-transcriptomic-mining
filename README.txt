# Code and data availability package

Manuscript: Pan-CHCHD family transcriptomic landscape across cardiovascular diseases reveals bidirectional dysregulation of mitochondrial cristae genes

## Contents

- `fig1_*.py` to `fig9_*.py`: analysis scripts, numbered by the manuscript figure they support.
  - fig1: pan-CVD bulk-expression survey (GTEx medians; five GEO bulk cohorts).
  - fig2 scripts (`fig3_full_cohort.py`, co-expression / consensus feature selection outputs live under results/fig2 in the project tree): CHCHD co-expression modules and seven-method consensus feature selection.
  - fig3 / fig3b: single-nucleus (GSE183852) pseudobulk DE and plaque cell-level DE (GSE159677).
  - fig4: Kuppe myocardial-infarction Visium spatial zonation.
  - fig5: pre-ranked GSEA and over-representation analysis of the CHCHD3/CHCHD10 modules.
  - fig6: machine-learning diagnostic panel (L2 logistic, random forest, GBM, SVM-RFE; 5-fold CV).
  - fig7: external validation in GSE161472.
  - fig8: cis-Mendelian randomisation pipeline (GTEx eQTL instruments, PLINK LD clumping on 1000 Genomes EUR, Wald/IVW, Cochran Q, leave-one-out).
  - fig9: LINCS L1000 reversal ranking and glucocorticoid-receptor shape alignment (RDKit).
- `stream_g38_genotypes.py`, `extract_windows.py`, `fig8_ld_clump*.py`, `fig8_prepare_iv.py`, `fig8_mr_pipeline.py`: MR supporting utilities (streamed 1000 Genomes genotype handling).
- `references_final.json`: the 28 manuscript references in structured form.

## Environment

Python 3.10+. Core dependencies: numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, seaborn, gseapy, pydeseq2, scanpy, anndata, rdkit, pyarrow.

LD clumping uses PLINK 1.9 (`plink.zip` in the project tree) with the 1000 Genomes phase 3 EUR panel.

## Data

All input datasets are public: GEO accessions GSE116250, GSE161472, GSE59867, GSE79768, GSE100927, GSE159677, GSE183852; the Kuppe MI Visium atlas (single-cell census portal); GTEx v8; HERMES heart-failure GWAS; CARDIoGRAMplusC4D GCST005195; 1000 Genomes phase 3.

## Reproducibility

Scripts are self-contained per figure: each script downloads or reads its inputs, runs the analysis, and writes results as CSV. Running the scripts in numeric order reproduces every number and figure in the manuscript.
