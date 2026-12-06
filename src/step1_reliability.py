"""Step 3: reliability diagrams BEFORE calibration.

Run from project root:  python -m src.step1_reliability
A perfectly calibrated model lies on the diagonal.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

from src.data_models import train_models
from src.metrics import summarize


def main():
    models, (X_cal, y_cal, X_test, y_test) = train_models()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10)
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
        s = summarize(y_test, prob)
        print(f"{name:22s} ECE={s['ECE']:.4f} Brier={s['Brier']:.4f}")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction of positives")
    ax.set_title("Reliability diagram (before calibration)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/reliability_before.png", dpi=150)
    print("Saved results/reliability_before.png")


if __name__ == "__main__":
    main()
