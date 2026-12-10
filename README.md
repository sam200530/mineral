# Hyperspectral Mineral Identification with Machine Learning and Uncertainty Analysis

Runnable course-project implementation. The included experiment uses **synthetic illustrative absorption spectra**, not laboratory measurements. Its scores demonstrate software behavior and must not be reported as measured mineral identification performance. No historical Oct–Nov 2026 work is implied by these files.

## Run

Use Python 3.11 or newer from this directory:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python mineral.py --out results
python mineral.py --csv your_measured_spectra.csv --out measured_results --alpha 0.1
```

## Measured spectra input

Wide CSV format: `specimen_id,mineral,400,410,420,...,2500`. Each row is one scan; each spectral column is reflectance at the wavelength in nanometers. All rows must share an increasing grid with at least three bands; reflectance must be finite and between zero and one. Specimen IDs must identify physical specimens globally, even across sessions. There must be at least eight independent specimens per class. Prefer substantially more for useful calibration.

The loader rejects missing metadata, inconsistent specimen labels, nonnumeric or unordered wavelengths, invalid reflectance, and exact duplicate spectral rows even across specimens. Near duplicates are not automatically detected. Convert percent reflectance to fractions before import. Resample differing instrument grids externally using documented interpolation and bandpass assumptions; the loader does not silently interpolate or repair measurements.

The USGS Spectral Library is a suitable source to investigate for measured references: https://www.usgs.gov/labs/spectroscopy-lab/usgs-spectral-library . Preserve the physical sample identifiers and provenance when converting library records. Multiple scans of one reference sample do not constitute independent specimens. Library spectra alone do not establish field accuracy.

## Experiment design

Six illustrative classes, 32 specimens per class, three scans per specimen and 211 bands from 400–2500 nm. Broad absorption features have randomized depth, width, shift, continuum and scan noise. These simplified shapes are not validated mineral optical models.

Nine fixed methods: spectral angle matching (SAM, cosine ranking equivalent to angle ranking), correlation matching, Euclidean matching, SVM, random forest, extra trees, KNN, logistic regression and shrinkage LDA. Matchers use training class mean spectra. ML standardization is fitted only on training data where applicable. Hyperparameters are fixed in advance; no test-driven tuning is performed.

Each class's specimens are shuffled using seed 42 and partitioned approximately 50/20/15/15 percent into training, probability calibration, conformal calibration and test groups. Every scan from a specimen stays in one partition. The split manifest records assignments. Four test conditions compare clean scans, additive noise (SD 0.02), Gaussian spectral blur (sigma 30 nm), and 0.7 multiplicative illumination. Conditions perturb the same test rows for paired comparisons. Models and calibration are fitted on clean data, so the perturbations measure distribution shift. The simulator and split seeds are fixed for reproduction; results are a single split, not repeated-trial estimates.

## Reliability and conformal sets

Logistic regression is the uncertainty model, fixed before evaluation. A positive scalar temperature is fitted by minimizing multiclass log loss on the probability calibration partition. A separate conformal partition provides scores `1 - P(true class)`. The maximum scan score per specimen produces one conformity score per independent group. The threshold is the ceil((n+1)(1-alpha))-th order statistic; when that rank exceeds n the threshold is infinite and all classes are included. Empty prediction sets are allowed.

For exchangeable specimens with a comparable scan collection procedure, this max-score construction targets marginal simultaneous coverage of all scans in a new specimen. It is not a class-conditional or per-specimen conditional guarantee. Stress conditions break exchangeability with the clean calibration distribution; coverage under those conditions is empirical only. Calibration can also worsen test scores. Temperature scaling is not an out-of-distribution detector. Unknown minerals and mixtures are not modeled.

Outputs include 36 benchmark rows (accuracy/macro F1), raw and calibrated log loss and top-label ECE, scan and specimen conformal coverage, set size, row-level prediction sets, metadata, specimen split manifest, and two figures. ECE uses ten equal-width confidence bins. Figures summarize a single deterministic experiment and omit confidence intervals. The reliability plot specifically shows the illumination stress condition.

## References

- USGS Spectral Library Version 7: https://www.usgs.gov/publications/usgs-spectral-library-version-7
- Scikit-learn probability calibration: https://scikit-learn.org/stable/modules/calibration.html
- Group-aware evaluation: https://scikit-learn.org/stable/modules/cross_validation.html
- Split conformal overview: https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/content/conformal-prediction/split-cross-conformal.md

Before making measured-performance claims, collect/import traceable measured specimens, validate physical specimen IDs, run the measured CSV command, and report the dataset, instrument, split sizes and empirical results. Spatial hyperspectral cube mapping, mixed-pixel unmixing and unknown-class rejection are future extensions.
