"""Step 4+5: apply Platt scaling and isotonic regression, compare before/after.

Run from project root:  python -m src.step2_calibrate_compare
FrozenEstimator keeps the already-trained classifier unchanged; only the
calibrator is fitted, on the separate calibration set.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator

from src.data_models import train_models
from src.metrics import summarize


def main():
    models, (X_cal, y_cal, X_test, y_test) = train_models()

    rows = []
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5),
                             sharey=True)
    for ax, (name, model) in zip(axes, models.items()):
        variants = {"Uncalibrated": model}
        for label, method in [("Platt (sigmoid)", "sigmoid"),
                              ("Isotonic", "isotonic")]:
            cal = CalibratedClassifierCV(FrozenEstimator(model), method=method)
            cal.fit(X_cal, y_cal)
            variants[label] = cal

        ax.plot([0, 1], [0, 1], "k--")
        for label, clf in variants.items():
            prob = clf.predict_proba(X_test)[:, 1]
            frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10)
            ax.plot(mean_pred, frac_pos, marker="o", label=label)
            rows.append({"Model": name, "Method": label,
                         **summarize(y_test, prob)})
        ax.set_title(name)
        ax.set_xlabel("Mean predicted probability")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Observed fraction of positives")
    fig.tight_layout()
    fig.savefig("results/reliability_after.png", dpi=150)

    df = pd.DataFrame(rows).round(4)
    df.to_csv("results/metrics_comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
