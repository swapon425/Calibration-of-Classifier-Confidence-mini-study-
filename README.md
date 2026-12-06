# Calibration of Classifier Confidence (mini study)

Checks whether classifier probabilities match observed accuracy (reliability
diagrams), then applies Platt scaling and isotonic regression and compares
calibration before and after.

## Structure
- `src/data_models.py`  data split (train/calibration/test) + classifiers
- `src/metrics.py`      ECE, Brier, log loss
- `src/step1_reliability.py`      reliability diagram before calibration
- `src/step2_calibrate_compare.py` Platt + isotonic, before/after comparison
- `src/step3_multiseed.py`        10-seed robustness check
- `results/`            plots and CSV tables (generated)

## Run
    pip install -r requirements.txt
    python run_all.py

Replace `load_data()` in `src/data_models.py` to use your Project 1 data.

## Notes for the write-up
- Calibration is fitted on a separate split the classifier never saw.
- ECE uses 10 equal-width bins; lower is better.
- Brier/log loss show whether calibration also improves probability quality.

data/
__pycache__/
