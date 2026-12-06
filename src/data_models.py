"""Step 1: data + the classifiers (stand-in for Project 1).

Swap load_data() with your Project 1 dataset if you like.
Data is split three ways:
  train (60%)       -> fit the classifier
  calibration (20%) -> fit Platt / isotonic (must be unseen by the classifier)
  test (20%)        -> final evaluation of everything
"""
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

SEED = 42


def load_data(seed=SEED):
    X, y = make_classification(
        n_samples=8000, n_features=20, n_informative=6, n_redundant=6,
        flip_y=0.08, class_sep=0.9, random_state=seed,
    )
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, random_state=seed, stratify=y)
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=seed, stratify=y_tmp)
    return X_train, y_train, X_cal, y_cal, X_test, y_test


def get_models(seed=SEED):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "Naive Bayes": GaussianNB(),
    }


def train_models(seed=SEED):
    X_train, y_train, X_cal, y_cal, X_test, y_test = load_data(seed)
    models = get_models(seed)
    for m in models.values():
        m.fit(X_train, y_train)
    return models, (X_cal, y_cal, X_test, y_test)
