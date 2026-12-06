"""Step 6: repeat the study over several seeds to check results are stable.

Run from project root:  python -m src.step3_multiseed
Reports mean +- std of ECE for each model / method.
"""
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from src.data_models import train_models
from src.metrics import summarize

SEEDS = range(10)


def main():
    rows = []
    for seed in SEEDS:
        models, (X_cal, y_cal, X_test, y_test) = train_models(seed)
        for name, model in models.items():
            variants = {"Uncalibrated": model}
            for label, method in [("Platt", "sigmoid"), ("Isotonic", "isotonic")]:
                cal = CalibratedClassifierCV(FrozenEstimator(model), method=method)
                cal.fit(X_cal, y_cal)
                variants[label] = cal
            for label, clf in variants.items():
                prob = clf.predict_proba(X_test)[:, 1]
                rows.append({"Model": name, "Method": label, "Seed": seed,
                             **summarize(y_test, prob)})
    df = pd.DataFrame(rows)
    df.to_csv("results/metrics_all_seeds.csv", index=False)
    out = (df.groupby(["Model", "Method"])[["ECE", "Brier"]]
             .agg(["mean", "std"]).round(4))
    out.to_csv("results/metrics_multiseed_summary.csv")
    print(out)


if __name__ == "__main__":
    main()
