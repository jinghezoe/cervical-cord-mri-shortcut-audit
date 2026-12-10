# Code for the shortcut audit of a public cervical cord MRI dataset

This folder contains the scripts, protocol files and reader labels needed to reproduce the analyses in the manuscript. Image data are not included.

## Data

1. **Primary dataset** (CC BY 4.0). Sharafi A, Koch K. Dataset of instrumented spinal cord T1/T2-weighted MRI scans. Mendeley Data, v1, 2024. doi:10.17632/sjpx7md7cf.1. Download the archive from https://data.mendeley.com/datasets/sjpx7md7cf/1 (about 2.9 GB; SHA-256 of the v1 zip: `dcede4d444d5e532233b7a3a3ad7ae3df238e39ce7e19304f7925a533f86839c`). Unzip it and place the three group folders so that the layout is `data/mri_mendeley/Controls/`, `data/mri_mendeley/CSM/` and `data/mri_mendeley/SCI/`.
2. **External dataset.** Duke Cervical Spine MRI Segmentation Dataset (CSpineSeg), doi:10.1038/s41597-025-05975-w. Access requires registration with MIDRC and acceptance of its data use agreement. Place the metadata and annotation files under `data/external/cspineseg/` and the extracted NIfTI images under `data/external/cspineseg_nifti/` (paths are set at the top of `src/cspine_review.py`). The frozen hardware labels for CSpineSeg (`results/mri_cspineseg/hardware_labels.csv`) and the readers' returned files are patient-level derived data under that agreement and are not included here. Their SHA-256 hash is listed in `results/mri_dl/prereg_sha256.txt`.

## Protocol registration history

The main protocol and amendments 1 to 8 were written and hashed with SHA-256 locally before the corresponding computation, between November 2026 and the analyses reported in the manuscript. They were first deposited in this public repository on 10 December 2026, after those analyses, so the deposit date does not show when they were written; the hashes only show that the files have not changed since they were fixed. Amendment 9 (`results/mri_dl_prereg_amendment9.json`, group-averaged Grad-CAM maps for display) was committed to this repository before any model for it was trained, so its commit date precedes its computation.

## Included files

- `src/`: analysis scripts and the offline reading forms used for the blinded reviews. All paths are relative to this folder (`ROOT = Path(__file__).resolve().parents[1]`).
- `results/mri_dl_prereg.json` and `results/mri_dl_prereg_amendment1.json` to `amendment9.json`: the main protocol and amendments 1 to 9. `results/mri_radiomics/radiomics_params.yaml` and `results/mri_cspineseg/amendment6_*.md` are protocol files as well. `results/mri_dl/prereg_sha256.txt` lists the hash of each file and when it was fixed. Check them with `awk '{print $1"  "$2}' results/mri_dl/prereg_sha256.txt | shasum -a 256 -c` (all files except the CSpineSeg label file should report OK).
- Reader labels for the primary dataset: `results/mri_hardware_visual_reads.csv` (blinded hardware read), `data/mri_qc/returned/qc_*_results_*.csv` (blinded mask quality scores) and `results/mri_dl/qc_key.csv` (key from review codes to subjects).

## Environment

Install Python 3.13 and the packages in `requirements.txt`. PyRadiomics and Spinal Cord Toolbox 7.3 are installed as described there. Network training uses PyTorch on Apple MPS when available and otherwise falls back to CPU. Seeds are fixed, but MPS results are not bitwise reproducible. Run every command from this folder.

## Order of analysis

Each step writes its outputs under `results/` and later steps read them. Model weights, image caches and intermediate feature files are not included; the steps below regenerate them.

| Step | Command | Main output |
|---|---|---|
| 1. Level-wise cord descriptors | `python src/mri_phenotype.py` | `results/mri_level_features.csv`, `mri_global_features.csv` |
| 2. Hardware per subject and level | `python src/mri_hardware_auto_score.py results/mri_hardware_auto_scores.csv`, then `python src/mri_hardware.py` | `results/mri_hardware_levels.csv`, `mri_hardware_summary.json` |
| 3. Tabular features, nested CV | `python src/mri_cv_v2.py` | `results/mri_ml_v2.json`, `mri_hardware_sensitivity_v2.json` |
| 4. Network inputs | `python src/mri_dl_data.py` | `results/mri_dl/cache/inputs.npz` |
| 5. Network training and occlusion | `python src/mri_dl_train.py` (main protocol conditions); then `--conditions hardware_masked_const cord_removed_const cord_only_const mask_only cord_only_hwmasked_const` (amendments 1 and 2) | `results/mri_dl/oof_predictions.csv`, `occlusion.csv`, `gradcam.csv` |
| 6. Network summaries | `python src/mri_dl_analyse.py`, then `python src/mri_dl_diagnostics.py` | `results/mri_dl/mri_dl_results.json`, `post_hoc_diagnostics.json` |
| 7. Uniform re-segmentation (amendment 3) | `python src/mri_dl_reseg.py all`, then `python src/mri_dl_train.py --conditions mask_only_sct cord_only_const_sct cord_only_hwmasked_const_sct` and step 6 again | `results/mri_dl/reseg_diagnostics.json` |
| 8. Tabular features in re-segmentation masks (amendment 7) | `python src/mri_tabular_reseg.py all` | `results/mri_tabular_reseg.json` |
| 9. Radiomics audit (amendment 4) | `python src/mri_radiomics.py all` | `results/mri_radiomics/radiomics_results.json` |
| 10. Hardware readability in CSM and evaluation design (amendment 5) | `python src/mri_radiomics_a5.py all` | `results/mri_radiomics/amendment5_results.json` |
| 11. CSpineSeg screen, review set and labels (amendment 6) | `python src/cspine_review.py all`, `python src/cspine_review.py package`, reader review, then `python src/cspine_labels.py` | `results/mri_cspineseg/hardware_labels.csv`, `reader_agreement.json` |
| 12. CSpineSeg cord masks | `python src/cspine_cord.py time3`, `run`, `qc` | `results/mri_cspineseg/cord_masks.csv` |
| 13. CSpineSeg matched cohort and analyses | `python src/cspine_analysis_c.py`, then `python src/cspine_analysis_ab.py <step>` for `precision rows extract rad inputs net analyse` | `results/mri_cspineseg/analysis_c.json`, `analysis_ab.json` |
| 14. Amendment 8 | `python src/mri_amend8.py cv_meta`, `cv_rad`, `analyse_a`, `qc_analyse` | `results/mri_cspineseg/amendment8_partA.json`, `results/mri_dl/amendment8_partB.json` |
| 15. Figures | `python src/mri_flow_figure.py`, `mri_dl_figures.py`, `mri_reseg_radiomics_figures.py`, `cspine_figure.py` | `results/mri_dl/fig_*.pdf/png`, `results/mri_cspineseg/fig_cspineseg_hardware.*` |
| 16. Group-averaged Grad-CAM (amendment 9, display only) | `python src/mri_gradcam_group.py` | `results/mri_dl/gradcam_group_maps.npz`, `gradcam_group_fidelity.json` (included) |
| 17. Revised figures 1–5 | `python src/mri_figures_v5.py` | `results/mri_figures_v5/fig1–5.pdf/png` |

`src/evaluate_mri.py`, `src/mri_ml.py` and `src/mri_hardware_cv.py` hold functions imported by step 3 and do not need to be run on their own. `python src/mri_amend8.py qc_build` rebuilds the reading packages for the mask quality review; `qc_analyse` reads the returned scores included here.

Steps 5, 7 and 13 (`net`) train ResNet-18 models and are the slowest steps; finished cross-validation cells are cached in `results/mri_dl/cells/` and skipped when rerun. Steps 7 and 12 call Spinal Cord Toolbox for every scan.
