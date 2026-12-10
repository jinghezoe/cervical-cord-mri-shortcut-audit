# Amendment 6: implementation details fixed before any radiomics or network output (2026-11-15)

Recorded after the label freeze (hardware_labels.csv, SHA-256 7e499b2f...) and the analysis (c) outputs, and before
any cord-mask feature, radiomics model or network was run. None of these choices uses model results.

1. Level height for the hardware-row extension: median craniocaudal height of vertebral body components plus median
   disc component height, measured on the mid-sagittal slice (central montage slice) of the provided segmentation.
   Three-dimensional components span the lordotic curve across sagittal slices and gave about 36 mm per level
   (2-D: about 27 mm). Median extension 28.9 mm (hardware), 26.8 mm (pseudo).
2. Ruler conversion: reader marks are millimetres from the top edge of the montage, which displays the whole volume
   with superior up; z index = (n_z - 1) - mm / voxel size along the craniocaudal axis.
3. One definite-hardware read has no lower end; it is treated as a single row at the upper end before extension.
4. Pseudo rows: each non-definite patient (sorted by dataset case identifier) receives one hardware patient's marked
   extent expressed relative to the craniocaudal extent of the vertebral segmentation (seed 20261117), then the same
   extension by its own level height.
5. Radiomics are computed on the RAS-canonical arrays with the voxel spacing of the series (PyRadiomics 3.1.0,
   unchanged parameter file); rad_nohw removes the hardware rows from the cord mask. Failures are recorded and left to
   fold-wise median imputation.
6. Network inputs: nearest sagittal slice to each offset; in-plane bilinear resampling to 1.25 mm (cord mask nearest
   neighbour, then 2-voxel dilation in the resampled plane); crop 192 x 128 with 56 columns posterior of the cord
   centroid, rows centred on the cord's craniocaudal midpoint; 1st-99.5th percentile scaling per patient.
7. Folds: rows ordered as in src/cspine_analysis_c.py so that (a), (b) and the metadata model share folds.
   Sensitivity cohort (uncertain counted as hardware) is run for rad_all only.
