import argparse
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent / "individual_project"


def features(rows):
    x = rows[["age_years", "valuation_age_days", "minutes_365d", "appearances_365d",
              "goals_365d", "assists_365d"]].copy()
    x["log_market_value"] = np.log(rows.previous_value_eur)
    dates = pd.to_datetime(rows.transfer_date)
    x["year"], x["month"] = dates.dt.year, dates.dt.month
    for club in ["from_club_id", "to_club_id"]:
        x[club] = rows[club].astype("Int64").astype("string").fillna("unknown").astype(str)
    return x


def estimate(pipeline, rows):
    return rows.previous_value_eur.to_numpy() * np.exp(pipeline.predict(features(rows)))


def without_valuation(rows):
    x = features(rows.assign(previous_value_eur=1))
    x["valuation_age_days"] = 0
    return x


def hardened(pipeline, fallback, rows, weight):
    values = rows.previous_value_eur.to_numpy(dtype=float)
    available = np.isfinite(values) & (values > 0)
    prediction = np.empty(len(rows))
    if available.any():
        subset = rows.loc[available]
        model = estimate(pipeline, subset)
        prior = values[available]
        correction = np.where(prior >= 10_000_000, weight, 0)
        prediction[available] = (1 - correction) * model + correction * prior
    if (~available).any():
        prediction[~available] = np.exp(fallback.predict(without_valuation(rows.loc[~available])))
    return prediction


def evaluate(rows, predictions, scenario, masks):
    records = []
    for model, pred in predictions.items():
        for label, selection in masks.items():
            covered = selection & np.isfinite(pred)
            error = pred[covered] - rows.fee_eur.to_numpy()[covered]
            records.append((scenario, label, model, selection.sum(), covered.sum(),
                            np.abs(error).mean() if len(error) else np.nan,
                            error.mean() if len(error) else np.nan))
    return records


def weight_faults(pipeline, rows):
    model = deepcopy(pipeline)
    trees = [stage[0].nodes for stage in model[-1]._predictors]
    leaves = [np.flatnonzero(tree["is_leaf"]) for tree in trees]
    weights = np.concatenate([tree["value"][idx] for tree, idx in zip(trees, leaves)])
    scale = np.max(np.abs(weights)) / 127
    quantized = np.rint(weights / scale).astype(np.int8)
    x = model[:-1].transform(features(rows))
    prior, y = rows.previous_value_eur.to_numpy(), rows.fee_eur.to_numpy()

    def score(encoded):
        start = 0
        for tree, idx in zip(trees, leaves):
            tree["value"][idx] = encoded[start:start + len(idx)].astype(float) * scale
            start += len(idx)
        prediction = prior * np.exp(model[-1].predict(x))
        return mean_absolute_error(y, prediction), (np.abs(prediction - y) <= 0.25 * y).mean()

    clean_mae, clean_hit = score(quantized)
    trials = []
    for seed in range(20):
        idx = np.random.default_rng(seed).choice(len(weights), max(1, round(0.01 * len(weights))),
                                                  replace=False)
        for bit in range(8):
            perturbed = quantized.copy()
            perturbed.view(np.uint8)[idx] ^= np.uint8(1 << bit)
            mae, hit = score(perturbed)
            trials.append((bit, seed, len(idx), clean_mae, mae, clean_hit, hit))
    pd.DataFrame(trials, columns=["bit", "seed", "flipped_leaves", "int8_mae_eur", "fault_mae_eur",
                                  "int8_within_25pct", "fault_within_25pct"]).to_csv(
        OUT / "football_bit_flips.csv", index=False)


def main(project):
    rows = pd.read_csv(project / "paid_transfers.csv.gz", parse_dates=["transfer_date"])
    train = rows[rows.transfer_date < "2022-07-01"]
    valid = rows[rows.transfer_date.between("2022-07-01", "2024-06-30")]
    dev = rows[rows.transfer_date < "2024-07-01"]
    test = rows[rows.transfer_date >= "2024-07-01"].reset_index(drop=True)
    pipeline = joblib.load(project / "results" / "fee_model.joblib")["pipeline"]
    validation_model = clone(pipeline).fit(features(train), np.log(train.fee_eur / train.previous_value_eur))
    high = valid[valid.previous_value_eur >= 10_000_000]
    base = estimate(validation_model, high)
    weights = np.linspace(0, 1, 11)
    errors = [mean_absolute_error(high.fee_eur, (1 - w) * base + w * high.previous_value_eur)
              for w in weights]
    weight = weights[np.argmin(errors)]
    pd.DataFrame({"prior_weight": weights, "validation_mae_eur": errors}).to_csv(
        OUT / "football_validation.csv", index=False)
    fallback = clone(pipeline).fit(without_valuation(dev), np.log(dev.fee_eur))
    original = estimate(pipeline, test)
    published = pd.read_csv(project / "results" / "test_predictions.csv")
    np.testing.assert_array_equal(test.player_id, published.player_id)
    np.testing.assert_allclose(original, published.predicted_fee_eur, rtol=0, atol=0.0051)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(test))
    errors = []
    for rate in [0, 0.10, 0.30]:
        selected = order[:round(len(test) * rate)]
        for fault in (["clean"] if rate == 0 else ["missing valuation", "valuation 50% low"]):
            observed = test.copy()
            observed["previous_value_eur"] = observed.previous_value_eur.astype(float)
            if fault == "missing valuation":
                observed.loc[selected, "previous_value_eur"] = np.nan
            elif fault == "valuation 50% low":
                observed.loc[selected, "previous_value_eur"] *= 0.5
            available = observed.previous_value_eur.notna().to_numpy()
            baseline = np.full(len(test), np.nan)
            baseline[available] = estimate(pipeline, observed.loc[available])
            fixed = hardened(pipeline, fallback, observed, weight)
            masks = {"All transfers": np.ones(len(test), dtype=bool),
                     "Fee <= 1m": (test.fee_eur <= 1e6).to_numpy(),
                     "Fee 1m to 10m": test.fee_eur.between(1e6, 10e6, inclusive="right").to_numpy(),
                     "Fee > 10m": (test.fee_eur > 10e6).to_numpy(),
                     "Prior >= 10m": (test.previous_value_eur >= 10e6).to_numpy()}
            if rate:
                masks["Affected transfers"] = np.isin(np.arange(len(test)), selected)
            errors.extend(evaluate(test, {"Original": baseline, "Hardened": fixed},
                                   f"{fault} {rate:.0%}", masks))
    pd.DataFrame(errors, columns=["scenario", "slice", "model", "n", "covered", "mae_eur",
                                  "mean_signed_error_eur"]).to_csv(OUT / "football_errors.csv", index=False)
    weight_faults(pipeline, test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=PROJECT)
    main(parser.parse_args().project)
