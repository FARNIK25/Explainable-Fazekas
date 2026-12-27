# Explainable-Fazekas

**Explainable, Scanner-Invariant Automated Fazekas Grading of White Matter Hyperintensities via Biologically Constrained Geometric Ordinal Regression: A Five-Cohort Study**

**Authors:** Farzan Niknejad Mazandarani¹, Kai La Jennifer Tsang¹, Nicholas Simard¹, Mumu Aktar¹, and April Khademi¹,²,³,⁴,⁵\*  
¹ *Image Analysis in Medicine Lab (IAMLAB), Department of Electrical, Computer, and Biomedical Engineering, Toronto Metropolitan University, Toronto, ON, Canada*  
² *Institute for Biomedical Engineering, Science and Technology (iBEST), Toronto, ON, Canada*  
³ *Vector Institute for Artificial Intelligence, Toronto, ON, Canada*  
⁴ *Institute of Medical Science, University of Toronto, Toronto, ON, Canada*  
⁵ *Department of Medical Imaging, University of Toronto, Toronto, ON, Canada*  
\*Corresponding author: `akhademi@torontomu.ca`

---

## Overview

`Explainable-Fazekas` is an intrinsically interpretable ("glass-box"), intensity-free, and atrophy-free three-dimensional (3D) geometric ordinal regression framework for automated **Fazekas grading** of periventricular white matter hyperintensities (**PVWMH**) and deep white matter lesions (**DWML**) on brain T2-FLAIR MRI.

### Key Clinical & Technical Properties
- **100% Intensity-Free & Atrophy-Free Physical Geometry:** Extracts 43 PVWMH and 43 DWML physical descriptors (in mm, cm², mL, and dimensionless ratios) from binary anatomical masks (`brain`, `lateral ventricles`, `WMH`) resampled onto a standardized `3.0 × 0.9375 × 0.9375 mm` RAS physical grid—discarding all raw FLAIR signal intensities and standalone ventricular size variables to prevent scanner-contrast drift and age/dementia brain-atrophy shortcuts.
- **Biologically Sign-Constrained Convex Ordinal Regression:** Models each compartment with a 175-parameter Hierarchical Partial Proportional Odds regression solved to its unique global optimum via `L-BFGS-B` under biological monotonicity box bounds (`+1` severity drivers, `-1` bilateral/cortical/infratentorial stroke-mimic guards, `+2` non-monotonic deep fragmentation counts, `0` stage-context descriptors).
- **Exact Closed-Form Patient-Level LinearSHAP Audits:** Because each ordinal hurdle is strictly linear in standardized physical features, every predicted grade boundary decomposes analytically into exact log-odds feature contributions (`LinearSHAP`) with zero post-hoc surrogate error.
- **Parameter-Free 10-Scan Leave-One-Out (LOO) Site Calibration:** Aligns institutional reader-threshold offsets at unseen external hospitals using a single scalar proportional logit shift `δ` selected automatically via exact 10-fold LOO cross-validation within `k = 10` locally rated scans while keeping all feature weights frozen.

---

## Repository Structure

```text
Explainable-Fazekas/
├── explainable_fazekas/
│   ├── __init__.py
│   ├── feature_extraction.py   # All 43 PVWMH + 43 DWML intensity-free, atrophy-free geometric descriptors
│   ├── ordinal_model.py        # Sign-constrained Hierarchical PPO solver, nested CV / 1-SE selector, exact LinearSHAP
│   ├── calibration.py          # CCNA temperature scaling, 10-scan LOO site calibration, paired bootstrap & DeLong stats
│   └── benchmarks.py           # Canonical volumetric, clinical rule-tree, IBSI 3D radiomics, and 3D DL benchmarks
├── scripts/
│   ├── extract_geometric_features.py   # Extract 86 geometric descriptors from standardized mask volumes (.npz / NIfTI)
│   ├── train_and_evaluate.py           # Reproduce 5-fold CCNA CV, 4-cohort external validation, and LinearSHAP audits
│   └── make_manuscript_figures.py      # Generate publication vector PDF figures (Figures 2, 3, and 4)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Geometric Feature Extraction from Anatomical Masks

Given standardized `3.0 × 0.9375 × 0.9375 mm` RAS volumes containing binary `brain`, `wml`, and Euclidean ventricular distance `vdist` (or binary `vent`) arrays:

```bash
python scripts/extract_geometric_features.py \
    --input_dir /path/to/standardized_npz \
    --output_csv outputs/geometric_features.csv \
    --workers 8
```

### 3. Five-Fold Cross-Validation, External Multi-Cohort Evaluation & Patient LinearSHAP Audits

```bash
python scripts/train_and_evaluate.py \
    --dev_csv /path/to/ccna_features.csv \
    --ext_csv /path/to/external_features.csv \
    --draws_csv /path/to/strict10_draws.csv \
    --output_dir outputs/evaluation
```

---

## License & Data Availability

Source code is released for academic research use by the **Image Analysis in Medicine Lab (IAMLAB)** at Toronto Metropolitan University (`https://github.com/IAMLAB-TMU/Explainable-Fazekas`). Neuroimaging data from CCNA, ADNI, ONDRI, UK Biobank, and CONP are available directly from the respective consortium repositories under their standard institutional data-use agreements.
