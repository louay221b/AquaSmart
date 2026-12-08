"""Reconstruct pond-wise forecast errors from existing SecFed replay logs."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np
import pandas as pd

from learning import normalize, normalizer, personalize, r
from pond_twin import FEATURE_SCALE, METHODS, ONE_HOUR, baselines, hourly_readings, replay
from settings import plan_for_seed, read_json


def analyze(dataset_dir, plan_path, results_dir):
    plan, _, fingerprint = plan_for_seed(plan_path, 0)
    ponds = tuple(sorted(plan["sites"], key=lambda name: int(re.search(r"\d+$", name)[0])))
    cutoff = pd.Timestamp(plan["cut2"])
    prepared = {}
    coverage = {}
    for pond in ponds:
        info = plan["sites"][pond]
        hourly = hourly_readings(dataset_dir / f"{pond}.csv", info)
        fit = hourly.loc[hourly.index < cutoff]
        test = hourly.loc[hourly.index > cutoff]
        train_x, train_y, _ = replay(fit)
        test_x, test_y, _ = replay(test)
        if (len(train_y), len(test_y)) != (info["train"], info["test"]):
            raise ValueError(f"Replay counts differ from the frozen plan for {pond}")
        prepared[pond] = (train_x, train_y), (test_x, test_y)
        coverage[pond] = {
            "train_windows": len(train_y), "test_windows": len(test_y), "test_observed_hours": len(test),
            "test_span_hours": int((test.index[-1] - cutoff) / ONE_HOUR),
            "last_test_hour": str(test.index[-1]),
        }

    rows = []
    for item in plan["runs"]:
        seed = item["seed"]
        _, run, _ = plan_for_seed(plan_path, seed)
        result = read_json(results_dir / f"seed{seed}_coordinator.json")
        if (result["plan_sha256"], result["seed"], tuple(result["sites"]), result["task"]) != (
            fingerprint, seed, tuple(plan["sites"]), "pond_twin"
        ):
            raise ValueError(f"Replay log mismatch at seed {seed}")
        w = np.asarray(result["rounds"][-1]["model"])
        scaler = normalizer(np.asarray(result["scaler"]), FEATURE_SCALE)
        weighted_mse = np.zeros(len(METHODS))
        rmse_total = np.zeros(len(METHODS))
        n_total = 0
        for pond in ponds:
            train, test = normalize(prepared[pond], scaler)
            x, y = test
            personal = personalize((train, test), pond, tuple(plan["sites"]), w, run)
            predictions = baselines(train, test, run["global_config"]["alpha"])
            predictions += [r.pred(w, x), r.pred(personal, x)]
            mse = np.square(np.asarray(predictions) - y).mean(axis=1)
            rmse = np.sqrt(mse)
            weighted_mse += mse * len(y)
            rmse_total += rmse
            n_total += len(y)
            rows.append({"seed": seed, "pond": pond, **coverage[pond],
                         **{method: float(value) for method, value in zip(METHODS, rmse)}})

        values = np.r_[weighted_mse / n_total, rmse_total / len(ponds)]
        np.testing.assert_allclose(values, result["aggregate_test_moments"], atol=4e-8, rtol=0)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = analyze(args.dataset_dir, args.plan, args.results_dir)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
