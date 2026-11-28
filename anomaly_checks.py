"""
Are the people who reoffend the outliers? Scores every development-set row with each anomaly
detector and compares how often the most unusual people reoffend with everyone else (week 11).

Usage, from the project root with the venv active:
    python anomaly_checks.py              # top 5% most unusual
    python anomaly_checks.py --top 0.01   # top 1%

The scores are out-of-fold, as inside the pipeline: for each CV fold, the preprocessing and the
detector are fitted on the other folds and score the held-out one. The detector never sees the
target; it is used only afterwards, to compare reoffending rates. The test set stays locked.
"""
import argparse

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.preprocessing import (AnomalyScore, build_preprocessor, clean_dataset, drop_duplicate_rows,
                               split_dev_test, split_features_target)


def load_development_set(config: dict):
    """The same data steps as main.py: clean, de-duplicate, features/target, lock the test set away."""
    df = clean_dataset(load_data(config["data"]["path"]), config["diagnostics"])
    df = drop_duplicate_rows(df, config["diagnostics"].get("id_column"))
    X, y, extras = split_features_target(df, config["data"], config["preprocessing"]["mnar_indicator_sources"])
    X_dev, _, y_dev, _, _, _ = split_dev_test(X, y.astype(int), extras, config["test_set"]["size"],
                                              config["test_set"]["random_state"])
    return X_dev, y_dev


def out_of_fold_scores(X, y, config: dict, method: str) -> pd.Series:
    """Anomaly score of every row, from preprocessing + detector fitted on the other CV folds."""
    cv_config = config["cv"]
    cv = StratifiedKFold(cv_config["n_splits"], shuffle=True, random_state=cv_config["random_state"])
    scores = pd.Series(np.nan, index=X.index)
    for train_idx, val_idx in cv.split(X, y):
        prep = build_preprocessor(config["preprocessing"])
        Z_train = prep.fit_transform(X.iloc[train_idx], y.iloc[train_idx])
        detector = AnomalyScore(method=method, n_neighbors=config["anomaly"]["n_neighbors"],
                                random_state=config["anomaly"]["random_state"]).fit(Z_train)
        scores.iloc[val_idx] = detector.transform(prep.transform(X.iloc[val_idx]))[:, -1]
    return scores


def main():
    parser = argparse.ArgumentParser(description="Do the most unusual people reoffend more often?")
    parser.add_argument("--top", type=float, default=0.05, help="share of most unusual rows (default: 0.05)")
    parser.add_argument("--config", default="config.yaml", help="config to use (default: config.yaml)")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    X_dev, y_dev = load_development_set(config)
    numeric = config["preprocessing"]["numeric_features"]
    print(f"Development rows: {len(X_dev)}   reoffend overall: {y_dev.mean():.1%}")
    print(f"Median overall: {X_dev[numeric].median().to_dict()}\n")

    for method in ["isolation_forest", "lof"]:
        scores = out_of_fold_scores(X_dev, y_dev, config, method)
        top = scores >= scores.quantile(1 - args.top)
        print(f"{method}:")
        print(f"  top {args.top:.0%} (n={top.sum()}): reoffend {y_dev[top].mean():.1%}   |   "
              f"other {1 - args.top:.0%}: {y_dev[~top].mean():.1%}")
        print(f"  share of all reoffenders inside the top {args.top:.0%}: {y_dev[top].sum() / y_dev.sum():.1%}")
        print(f"  ROC-AUC of the score alone: {roc_auc_score(y_dev, scores):.3f}   (0.5 = no better than chance)")
        print(f"  median in the top {args.top:.0%}: {X_dev.loc[top, numeric].median().to_dict()}\n")


if __name__ == "__main__":
    main()
