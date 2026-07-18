# Multisystem Vis–NIR Soft Sensing for Fermentation Processes

The workflow was reorganized into thematic notebooks covering data harmonization, spectral preprocessing, baseline modeling, WGAN-GP augmentation, a system-aware Transformer, stacking, ablation, LOSO transfer, few-shot calibration, uncertainty quantification, and wavelength interpretation.

## Repository structure

```text
multisystem-visnir-soft-sensing/
├── data/
│   └── README.md
├── notebooks/
│   ├── 00_project_setup.ipynb
│   ├── 01_data_ingestion_and_spectral_characterization.ipynb
│   ├── 02_spectral_preprocessing_and_baseline_models.ipynb
│   ├── 03_conditional_wgan_gp_augmentation.ipynb
│   ├── 04_system_aware_transformer_and_stacking.ipynb
│   ├── 05_external_validation_and_ablation.ipynb
│   ├── 06_loso_few_shot_transfer_and_uncertainty.ipynb
│   ├── 07_system_stratified_performance_and_wavelength_interpretation.ipynb
├── outputs/
├── reference/
│   └── original_analysis.html
├── src/
│   └── visnir_soft_sensing/
├── .gitignore
├── environment.yml
├── requirements.txt
└── README.md
```

## Installation

Using `venv`:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate         # Windows PowerShell
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name multisystem-visnir
jupyter lab
```

Using Conda:

```bash
conda env create -f environment.yml
conda activate multisystem-visnir
jupyter lab
```

## Data placement

Place the workbook at:

```text
data/xxxx.xlsx
```

Alternatively, define an absolute path:

```bash
export VISNIR_DATA_PATH=/absolute/path/to/xxxx.xlsx
```

On Windows PowerShell:

```powershell
$env:VISNIR_DATA_PATH="C:\path\to\xxxx.xlsx"
```

The workbook must contain four sheets named `Lin`, `GM`, `SLs`, and `CAT`. Numeric column names are interpreted as wavelengths. See `data/README.md` for the reference-column conventions.

## Recommended execution order

Run notebooks `00` through `08` in numerical order. Each notebook can also import its prerequisite analysis module from `src/visnir_soft_sensing`.

The default setting is a smoke-test mode:

```bash
export VISNIR_FAST_RUN=true
```

For final model training:

```bash
export VISNIR_FAST_RUN=false
```

Final training can be computationally intensive because the workflow includes WGAN-GP generation, deep baselines, multiple Transformer seeds, ablation experiments, LOSO, and optional few-shot Transformer transfer.

## Output policy

Generated figures, tables, model checkpoints, and compressed result packages are written to `outputs/`. These artifacts are ignored by Git by default, except for the placeholder file.

## Scientific safeguards

- Spectral preprocessing and target scaling are fitted only on the relevant training split.
- WGAN-GP is trained exclusively on calibration spectra.
- Holdout and LOSO target-system samples are excluded from generator training and model selection.
- LOSO stacking is disabled by default to avoid target-system validation leakage.
- Few-shot target samples enter model fitting only; the remaining target-system samples are retained for evaluation.
- Ensemble standard deviation is treated as an approximation of epistemic uncertainty and should be calibrated on validation data.
- The 20% stratified holdout analysis should not be described as a truly prospective external production batch.

## Uploading to GitHub

```bash
git init
git add .
git commit -m "Add multisystem Vis-NIR soft-sensing notebooks"
git branch -M main
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

## Citation

A manuscript-specific citation can be added after publication. Until then, cite the associated study and archive a versioned repository release.
