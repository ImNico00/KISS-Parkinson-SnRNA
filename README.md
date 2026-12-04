# Investigation of Kisspeptins & KISS1R Causal Signaling Pipeline

Repository containing the implementation of an end-to-end Bioinformatics and Systems Biology pipeline for single-nucleus transcriptomic (`snRNA-seq`) analysis of the **ASAP** (*Aligning Science Across Parkinson's*) cohort and causal reconstruction of **KISS1R**-mediated signaling networks in midbrain dopaminergic neurons.

The pipeline automates the entire computational workflow across 6 modular, reproducible steps: out-of-core ingestion of high-dimensional `.h5ad` datasets, taxonomic annotation via **Allen Institute MapMyCells (HMBA Basal Ganglia)**, demographic and transcriptional profiling, pseudobulk differential expression analysis (**EdgeR**), pre-specified Transcription Factor consensus estimation and stability auditing (**DoRothEA / Decoupler**), parallel causal network reconstruction (**OmniPath + Corneto / CARNIVAL**), and multi-level network validation combining Two-Step pathway enrichment, topological randomization, and **PROGENy** footprint scoring.

---

## 🚀 System Architecture

The project implements a modular architecture driven by YAML configuration files (`pipeline/config/step01.yml` – `step06.yml`), CLI overrides, and bash wrapper scripts with automatic execution logging (`script/` -> `pipeline/run_logs/`), ensuring scalability on large cellular cohorts and full traceability through structured JSON reports:

- **Out-of-Core Data Engineering & HMBA Mapping (Step 01):**
  - **Metadata Harmonization:** Merges and deduplicates clinical and experimental registries (`SAMPLE.csv`, `SUBJECT.csv`, `CLINPATH.csv`, `ASSAY.csv`) using composite keys and regex-based normalization of sample identifiers (`ASAP_sample_id`).
  - **Streaming & Regional Filtering:** Reads raw `.h5ad` files directly via `h5py` without loading the full expression matrix into RAM, filters target brain regions (*Midbrain / Substantia nigra* and *Striatum / Putamen*) and conditions (`Control`, `PD`), and streams the filtered CSR sparse matrix in `float32` chunks to disk.
  - **HMBA Basal Ganglia Taxonomy:** Integrates Allen Institute `cell_type_mapper` (MapMyCells, taxonomy `CCN20250428`) executed in disk-checkpointed batches (`hmba_shards/`) with automatic temporary directory cleanup to prevent Out-Of-Memory crashes, followed by isolation of midbrain dopaminergic subpopulations (`SN SOX6 Dopa`, `SN-VTR CALB1 Dopa`, `SN-VTR GAD2 Dopa` within subclass `M Dopa`) and UMAP embedding computation.
- **Cohort & Target Receptor Profiling (Step 02):**
  - Deduplicates data at the subject level (`ASAP_subject_id`) for demographic characterization (age, sex, diagnosis, age brackets) and quantifies the percentage of cells expressing the **KISS1R** receptor across clinical subgroups and dopaminergic clusters.
- **Pseudobulk Differential Expression & GSEA Export (Step 03):**
  - Aggregates raw counts into subject-by-cell-type pseudobulk profiles via `decoupler`, applies QC filtering (`min_cells`, `min_counts`), and runs statistical differential expression modeling in **R (`edgeR` via `rpy2`)** through `pertpy`.
  - Dynamically constructs the design formula from non-constant covariates (`~ age [+ sex] + condition_id`) for the **PD vs Control** contrast, generates Volcano plots, and exports pre-ranked `.rnk` files scored by $\text{sign}(\log_2\text{FC}) \times -\log_{10}(p\text{-value})$ ready for **GSEA / WebGestalt**.
- **Pre-Specified TF Consensus & Stability Audit (Step 04):**
  - Stratifies subjects into `High` vs `Low` groups using two selectable modes (`proxy` to mitigate snRNA-seq sparsity/dropout by combining `KISS1R > 0` with `GNAQ > 0` and at least 3 active proxy markers among `CALB2`, `TH`, `S100B`, `GNRH1`; or `kiss1r` alone), while also recording alternative stratification thresholds (`STRAT_kiss1r_pure`, `STRAT_proxy_min*`) for sensitivity analysis.
  - Estimates Transcription Factor activities on **DoRothEA** regulons (confidence levels `A`, `B`, `C`) and evaluates differential activity (Welch's t-test + Benjamini-Hochberg FDR correction) on a **pre-specified primary consensus** (default: `viper + gsea + mlm`, configurable via `step04.yml`) to eliminate post-selection bias, exporting the primary TF measurements for Step 05 (CARNIVAL).
  - Performs a comprehensive **stability audit** across individual `decoupler` methods, all method combinations (size $\ge$ `min_combo_size`), and alternative stratification configurations, exporting a detailed `TF_Stability_*.csv` table for downstream evaluation in Step 06.
- **Causal Signaling Network Reconstruction (Step 05):**
  - Builds a signed, directed human Prior Knowledge Network (PKN) from **OmniPath** (`ARN`, `SIGNOR`, `SignaLink3`, `KEGG`, `ACSN`, `Reactome_SignaLink3`, `Reactome_ProtMapper`; `post_translational` and `transcriptional` interactions filtered by `consensus_direction`) and exports the PKN node universe and degree table (`OmniPath_PKN_Nodes.csv`) for downstream validation in Step 06.
  - Automatically discovers Step 04 TF outputs (`TF_Measurements_*.csv` and `TF_Stability_*.csv`), maps TFs to the OmniPath PKN, and applies a controlled fallback strategy (`primary_nominal`, `top_continuous`, or `none`, with optional stability weighting) when strict FDR yields fewer than `min_tfs_for_carnival` (default: `5`), selecting up to `top_tfs` (default: `50`) by `|Measurement|`.
  - Solves MILP/LP optimization problems in parallel (`ThreadPoolExecutor`) via **Corneto (`CarnivalFlow`)** with L1 regularization (`lambda_reg`), simulating activation (`KISS1R = +1`) and inhibition (`KISS1R = -1`) perturbations, stripping synthetic Corneto boundary edges (`Unknown`, `_*`), and exporting role-annotated active nodes (`Input`, `TF`, `Inferred_Mediator`).
- **Multi-Level CARNIVAL Network & Pathway Validation (Step 06):**
  - **Two-Step Pathway Inference (Liu et al., 2019):** Performs hypergeometric Over-Representation Analysis (ORA, Benjamini-Hochberg FDR) on active CARNIVAL `Up` and `Down` nodes against the exact Step 05 OmniPath PKN universe across configurable multi-database collections (`kegg`, `reactome`, `hallmark`, `wikipathways`, `biocarta`, `pid`, `go_bp`, `go_mf`, `go_cc`, `progeny`), followed by permutation-calibrated Pathway-Set Enrichment Analysis (10,000 permutations over `stouffer`, `tailStrength`, `wilcoxon`, and `reporter`) on canonical stimulus-attributed pathways and keywords to assess directionality.
  - **Topological Randomization & Opposite-State Comparison:** Evaluates activity-weighted centrality metrics (`in_degree`, `out_degree`, `all_degree`, `betweenness`, HITS `hub_score` and `authority_score`) against `n_random_networks` (default: `100`) sign-preserving directed edge-swapped randomized networks, benchmarks node degrees against the global PKN distribution to isolate context-specific non-hub mediators, and compares `+1` vs `-1` states via node/edge Jaccard similarity, sign-inversion rate, parsimony, and canonical `KISS1R -> GNAQ` activation.
  - **PROGENy Footprints & Step 04 TF Stability Integration:** Scores the 14 **PROGENy** signaling pathways on Step 04-inherited stratified pseudobulk profiles (`High` vs `Low`) via `decoupler` (`ulm`, Welch's t-test + BH FDR, and 10,000 gene permutations), and cross-references active CARNIVAL TFs with `TF_Stability_*.csv` to verify sign concordance and cross-configuration robustness.

---

## 🔬 Scientific Methodology & Statistical Rigor

Transcriptomic analysis of low-abundance GPCRs such as `KISS1R` in post-mortem human brain tissue poses major challenges related to zero-inflation, post-selection bias, and prior-knowledge hub bias. The pipeline enforces four explicit methodological safeguards:

1. **Consistent Stratification & Controlled TF Fallback:** Step 06 directly inherits subject stratification parameters (`min_cells_pseudobulk`, `stratification_mode`, `kiss1r_gene`, `gnaq_gene`, `proxy_genes`, `min_active_proxies`) from `step04.yml` without re-optimizing grouping thresholds. In Step 05, if strict primary-consensus FDR yields fewer than `min_tfs_for_carnival` PKN-mapped TFs, a transparent, pre-configured fallback (`primary_nominal`, `top_continuous`, or `none`) draws exclusively from the pre-specified primary consensus in `TF_Stability_*.csv`, while stripping Corneto boundary artifacts (`Unknown`, `_*`) and tagging biological roles (`Input`, `TF`, `Inferred_Mediator`).
2. **PKN-Bounded Two-Step Pathway Inference (Liu et al., 2019):** Rather than testing against an inflated genome-wide background, Step 06 restricts Step 1 hypergeometric ORA strictly to the exact OmniPath PKN node universe exported by Step 05 (`OmniPath_PKN_Nodes.csv`), evaluating `Up` and `Down` CARNIVAL nodes separately across user-selected databases (`ora_databases`). Step 2 calibrates enrichment of stimulus-attributed pathways across 4 complementary statistics (`stouffer`, `tailStrength`, `wilcoxon`, `reporter`) using 10,000 permutations (and can be disabled via `--only-databases` for unbiased exploratory ORA).
3. **Topological Null Modeling & Hub-Bias Control:** To distinguish biologically specific signaling mediators from generic high-degree hubs in OmniPath, Step 06 compares activity-weighted centrality metrics against 100 sign-preserving directed edge-swapped randomized networks and flags context-specific non-hub mediators falling below the 90th percentile of global PKN degree.
4. **Multi-Granularity Transcriptional Footprints & Stability Auditing:** Rather than relying on mRNA abundance of post-translationally regulated intermediate kinases, Step 06 validates downstream signaling activity through **PROGENy** transcriptional footprints (`ulm` + Welch's t-test/FDR + 10,000 gene permutations) and integrates Step 04 `TF_Stability_*.csv` metrics (single-method concordance, combinatorial selection frequency, cross-threshold stability, and pure `KISS1R` significance) alongside `+1` vs `-1` Jaccard and parsimony comparisons.

---

## 📁 Repository Structure

```text
├── figures/                     # Final publication/presentation figures and visual assets
├── pipeline/
│   ├── config/                  # YAML configuration files for each step (step01.yml .. step06.yml)
│   ├── data/
│   │   ├── raw/                 # Raw .h5ad dataset, ASAP metadata (*.csv), and HMBA MapMyCells lookup files
│   │   └── processed/           # Filtered .h5ad datasets and step output folders (step03_edger .. step06_validation)
│   ├── plots/                   # High-resolution QC and analysis plots (300 DPI)
│   ├── reports/                 # Structured JSON reports with metrics, parameters, and artifact paths (step01_report.json .. step06_report.json)
│   ├── run_logs/                # Execution logs generated by bash wrapper scripts
│   └── src/
│       ├── schemas.py           # Canonical dataset and artifact filenames shared across steps
│       └── utils.py             # I/O utilities, HDF5/AnnData sanitization helpers, and logging setup
├── script/                      # Executable bash scripts to run each pipeline step with automatic logging
├── .env                         # Environment variables / credentials (e.g., ASAP data access)
├── environment.yml              # Conda environment specification (system and R dependencies)
├── poetry.lock                  # Locked Python dependency versions
├── pyproject.toml               # Project configuration and Python dependencies managed via Poetry
└── README.md
```

---

## ⚙️ Environment Setup

The project uses **Poetry** (`package-mode = false`) for strict Python dependency management and requires a working **R** installation to run the `edgeR` statistical model via `rpy2` (also supported via `environment.yml`).

### Prerequisites
- **Python 3.13** (`>=3.13,<3.14`) and **Poetry**
- **R ($\ge 4.2$)** with the Bioconductor `edgeR` package installed (`BiocManager::install("edgeR")`)
- **Allen Institute HMBA Basal Ganglia Taxonomy** reference files (`human_precomputed_stats.h5` and `query_markers.json`) placed inside `pipeline/data/raw/` (required when running MapMyCells locally with `--run-mapmycells`)
- MILP solver for Corneto (`scipy`/HiGHS included by default; optional `gurobi` or `cbc`)

### Installation

1. **Clone the repository.**
2. **Install all Python dependencies (including Allen Institute's `cell-type-mapper`) via Poetry:**
```bash
poetry install
```
*(Optional) If using Conda to manage the Python 3.13 interpreter and R environment with `edgeR`, create the environment from `environment.yml` first:*
```bash
conda env create -f environment.yml
```

---

## 🖥 Running the Pipeline

All steps are designed to be executed via dedicated bash wrapper scripts in `script/`, which forward CLI flags to the Python modules while saving full execution logs in `pipeline/run_logs/`. Default arguments are synchronized with the corresponding YAML configuration files in `pipeline/config/`.

### 1. Out-of-Core Preprocessing and HMBA Mapping (Step 01)
Filters target brain regions, harmonizes ASAP metadata, runs HMBA cell-type classification in disk-checkpointed batches, and exports the isolated dopaminergic dataset:
```bash
./script/run_step01_with_logs.sh --run-mapmycells --chunk-size 50000 --mapmycells-batch-size 200000
```
*Key flags:*
- `--run-mapmycells` / `--hmba-mapping-csv <path>`: Run MapMyCells locally or import a precomputed CSV annotation file.
- `--use-all-regions` / `--regions-level-2`: Retain all brain regions or override target regional filtering (default: *Substantia nigra* and *Putamen* using UBERON ontology).
- `--restrict-dopa-to-sn`: Restrict dopaminergic neuron extraction strictly to *Substantia nigra* nuclei.
- `--overwrite-full-dataset`: Force re-streaming of `full_dataset.h5ad` even if it already exists on disk.

### 2. Demographic Profiling and Baseline KISS1R Expression (Step 02)
Generates cohort demographic summaries and exploratory plots (UMAP of dopaminergic subclusters, global and sex/group-stratified `KISS1R` dotplots, age and sex distribution barplots):
```bash
./script/run_step02_with_logs.sh
```

### 3. Pseudobulk Differential Expression Analysis with EdgeR (Step 03)
Aggregates single-nucleus counts by subject and neuronal subtype and tests **PD vs Control** while adjusting for age and sex covariates:
```bash
./script/run_step03_with_logs.sh --sex-group both --min-cells 20 --min-counts 1000 --min-subjects-group 5
```
*Key flags:*
- `--sex-group {male,female,both}`: Select target sex cohorts for differential expression analysis.
- `--combined`: When combined with `--sex-group both`, pools male and female subjects into a single pseudobulk (`ALL`) rather than analyzing them separately.

### 4. Transcription Factor Consensus & Stability Audit (Step 04)
Stratifies subjects into `High` vs `Low` groups, evaluates differential TF activity on a pre-specified `decoupler` consensus over **DoRothEA** regulons to export TF measurement vectors for CARNIVAL, and runs a multi-level stability audit (`TF_Stability_*.csv`) across individual methods, method combinations, and alternative stratification thresholds:
```bash
./script/run_step04_with_logs.sh --cohorts pd_male pd_female --stratification proxy --min-cells 20
```
*Key flags:*
- `--cohorts {control_male,control_female,pd_male,pd_female,male,female,all}`: Select one or more target cohorts.
- `--stratification {proxy,kiss1r}`: Stratification strategy for `High` vs `Low` (proxy uses `KISS1R` or `GNAQ` + proxy markers; `kiss1r` uses `KISS1R > 0` only).

### 5. Causal Signaling Network Reconstruction (Step 05)
Automatically discovers Step 04 TF measurement and stability CSVs, retrieves the signed human PKN from **OmniPath** (exporting `OmniPath_PKN_Nodes.csv`), and solves **CARNIVAL** optimizations in parallel across target perturbation states:
```bash
./script/run_step05_with_logs.sh --perturbation-node KISS1R --target-states 1 -1 --top-tfs 50 --solver scipy --threads 3
```
*Key flags:*
- `--cohorts / --input-csvs`: Filter auto-discovered Step 04 cohorts (e.g., `PD_MALES`) or pass explicit `LABEL=path/to/file.csv` inputs.
- `--perturbation-node`: Input perturbation gene symbol (default: `KISS1R`).
- `--target-states`: Perturbation states to simulate (default: `1 -1`).
- `--top-tfs`: Maximum number of top differential TFs included as outputs (default: `50`).
- `--lambda-reg`: L1 regularization penalty for `CarnivalFlow` (default: `0.001`).
- `--solver {scipy,gurobi,highs,cbc}` and `--threads`: Optimization solver backend and parallel worker thread count.

### 6. Multi-Level CARNIVAL Network & Pathway Validation (Step 06)
Automatically discovers Step 05 CARNIVAL networks from `step05_report.json` and runs multi-database Two-Step ORA/EA, topological randomization against 100 null networks, opposite-state (`+1` vs `-1`) comparison, pseudobulk **PROGENy** footprint scoring, and Step 04 TF stability integration:
```bash
./script/run_step06_with_logs.sh --cohorts PD_MALES_PROXY --ora-databases kegg reactome
```
*Key flags:*
- `--cohorts`: Optional cohort filter matching Step 05 keys (e.g., `PD_MALES` or `PD_MALES_PROXY`).
- `--ora-databases`: Pathway databases for Step 1 ORA (e.g., `kegg`, `reactome`, `hallmark`, `wikipathways`, `biocarta`, `pid`, `go_bp`, `go_mf`, `go_cc`, `progeny`).
- `--attributed-pathways / --no-attributed-keywords`: Override explicit stimulus-attributed pathway names or disable automatic keyword-based attribution for Step 2 EA.
- `--only-databases`: Run Step 1 ORA exclusively on the selected databases without attributed pathway names or keywords (skips Step 2 EA).
- `--step04-config`: Path to `step04.yml` used to inherit pseudobulk stratification settings.

---

## 📊 Outputs and Generated Artifacts

Upon completion, the pipeline produces:

1. **Processed Datasets (`pipeline/data/processed/`):**
   - `full_dataset.h5ad` and `dataset_dopaminergic.h5ad` annotated with HMBA taxonomy and harmonized clinical metadata.
   - `step03_edger/`: Full EdgeR differential expression tables (`edgeR_<COHORT>_PDvsControl_<CELLTYPE>.csv`) and pre-ranked GSEA files (`webgestalt_data_<COHORT>_<CELLTYPE>.rnk`).
   - `step04_carnival/`: Primary consensus TF measurement tables (`TF_Measurements_CARNIVAL_<COHORT>_<MODE>.csv`) and multi-level stability audit tables (`TF_Stability_<COHORT>_<MODE>.csv`).
   - `step05_networks/`: OmniPath PKN node universe and degree table (`OmniPath_PKN_Nodes.csv`), plus cleaned active causal subnetworks (`Carnival_Edges_*.csv` and role-annotated `Carnival_Nodes_*.csv`) ready for direct import into **Cytoscape**.
   - `step06_validation/`: Per-cohort pseudobulk **PROGENy** footprint tables (`PROGENy_Footprints_<COHORT>.csv`), per-state Two-Step ORA tables (`CARNIVAL_ORA_TwoStep_<COHORT>_state_<STATE>.csv`), and topological/randomization centrality tables (`CARNIVAL_Topology_<COHORT>_state_<STATE>.csv`).
2. **Visualizations (`pipeline/plots/`):**
   - Regional cohort QC barplots, dopaminergic UMAPs, `KISS1R` expression dotplots, age/sex distribution barplots, pseudobulk QC plots, Volcano plots, and DEG summary barplots.
3. **Traceability Reports & Logs (`pipeline/reports/` & `pipeline/run_logs/`):**
   - `step01_report.json` – `step06_report.json` recording resolved parameters, filtering counts, statistical test outcomes (including Step 06 Two-Step EA, topological null comparisons, `+1` vs `-1` Jaccard/parsimony metrics, and Step 04 TF stability integration), and output artifact paths alongside complete execution logs.