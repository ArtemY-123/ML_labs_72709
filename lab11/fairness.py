import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/INRIA/scikit-learn-mooc/main/datasets/adult-census.csv"


def audit(groups, actual, predicted):
    records = []
    for attr in groups:
        for group, indices in groups.groupby(attr).indices.items():
            y, p = actual[indices], predicted[indices]
            records.append((attr, group, len(y), y.sum(), (y == p).mean(), p.mean(),
                            p[y == 1].mean(), p[y == 0].mean()))
    table = pd.DataFrame(records, columns=["attribute", "group", "n", "positives", "accuracy",
                                           "positive_rate", "tpr", "fpr"])
    by_attr = table.groupby("attribute")[["positive_rate", "tpr", "fpr"]]
    gaps = by_attr.max() - by_attr.min()
    summary = pd.DataFrame({"dp_difference": gaps.positive_rate,
                            "eo_difference": gaps[["tpr", "fpr"]].max(axis=1)})
    summary["overall_accuracy"] = (actual == predicted).mean()
    return table, summary


def main(source):
    frame = pd.read_csv(source, skipinitialspace=True, na_values="?")
    y = (frame.pop("class").str.strip() == ">50K").astype(int)
    groups = frame[["sex", "race"]]
    x = frame.drop(columns=groups.columns)
    train_val, test = train_test_split(x.index, test_size=0.30, stratify=y, random_state=42)
    train, valid = train_test_split(train_val, test_size=0.20, stratify=y[train_val], random_state=42)
    numbers = x.select_dtypes("number").columns
    categories = x.columns.difference(numbers)
    prep = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), categories)])
    x_train = prep.fit_transform(x.loc[train])
    x_valid, x_test = prep.transform(x.loc[valid]), prep.transform(x.loc[test])
    trials = []
    models = {}
    for weight in [1.0, 0.6, 0.75, 1.25, 1.5, 2.0]:
        model = LogisticRegression(max_iter=600, class_weight={0: 1.0, 1: weight})
        model.fit(x_train, y[train])
        models[weight] = model
        _, summary = audit(groups.loc[valid], y[valid].to_numpy(), model.predict(x_valid))
        trials.append((weight, summary.overall_accuracy.iloc[0],
                       summary[["dp_difference", "eo_difference"]].to_numpy().max()))
    trials = pd.DataFrame(trials, columns=["weight", "accuracy", "largest_gap"])
    eligible = trials[trials.accuracy >= trials.iloc[0].accuracy - 0.02]
    best = eligible.sort_values(["largest_gap", "accuracy"], ascending=[True, False]).iloc[0].weight
    trials.to_csv(OUT / "weight_selection.csv", index=False)
    tables, summaries = [], []
    for name, weight in [("Baseline", 1.0), ("Selected", best)]:
        table, summary = audit(groups.loc[test], y[test].to_numpy(), models[weight].predict(x_test))
        tables.append(table.assign(model=name, positive_weight=weight))
        summaries.append(summary.reset_index().assign(model=name, positive_weight=weight))
    pd.concat(tables).to_csv(OUT / "fairness_groups.csv", index=False)
    pd.concat(summaries).to_csv(OUT / "fairness_gaps.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adult", default=SOURCE)
    main(parser.parse_args().adult)
