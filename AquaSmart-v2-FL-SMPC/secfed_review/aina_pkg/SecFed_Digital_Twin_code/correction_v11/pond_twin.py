"""Local pond state and causal hourly dissolved-oxygen replay for SecFed."""
from collections import deque
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pandas as pd

from learning import r
from protocol import parse_times
from settings import read_json, write_json

FEATURE_SCALE = np.array([100, 100, 100, 40, 40, 40])
ONE_HOUR = pd.Timedelta(hours=1)
METHODS = ("persistence", "local_snapshot", "local_history", "fedavg", "personalized")


class PondState:
    """Keep the three latest complete, consecutive hourly observations."""

    def __init__(self):
        self.observations = deque(maxlen=3)

    def observe(self, timestamp, oxygen, temperature):
        if timestamp != timestamp.floor("h") or not np.isfinite([oxygen, temperature]).all():
            raise ValueError("Expected a complete reading at an hourly boundary")
        if self.observations:
            gap = timestamp - self.observations[0][0]
            if gap <= pd.Timedelta(0):
                raise ValueError("Expected increasing hourly timestamps")
            if gap != ONE_HOUR:
                self.observations.clear()
        self.observations.appendleft((timestamp, oxygen, temperature))

    def features(self):
        if len(self.observations) < 3:
            return None
        return np.array([row[column] for column in (1, 2) for row in self.observations])

    def forecast(self, model, scaler):
        """Predict the next hourly mean, in the recorded oxygen units."""
        features = self.features()
        if features is None:
            return None
        mean, sd = scaler
        scaled = (features / FEATURE_SCALE - mean) / sd
        return float(features[0] + r.pred(model, scaled))


def hourly_readings(path, expected):
    fingerprint = sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if fingerprint != expected["csv_sha256_lf"]:
        raise ValueError("CSV fingerprint differs from the replay plan")

    headers = pd.read_csv(path, nrows=0).columns
    time_column = next((col for col in headers if col.strip().lower() == "created_at"), headers[0])

    def sensor(label):
        if label == time_column:
            return "time"
        if re.search(r"di(?:s|ss)olved[ _]oxygen", label, re.I):
            return "oxygen"
        if re.search(r"temperature|^temp\b", label, re.I):
            return "temperature"
        return None

    raw = pd.read_csv(path, usecols=lambda label: sensor(label) is not None)
    raw = raw.rename(columns=sensor)
    if sorted(raw.columns) != ["oxygen", "temperature", "time"]:
        raise ValueError("Expected one timestamp, one dissolved-oxygen and one temperature column")
    time_text = raw.pop("time").astype("string")
    timed = time_text.str.contains(r"(?:T|\s)\d{2}:\d{2}", regex=True, na=False)
    wall_time = time_text.str.replace(r"(?:Z|[+-]\d{2}:?\d{2})$", "", regex=True)
    raw["time"] = parse_times(wall_time.where(timed))
    for column in ("oxygen", "temperature"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna()
    raw = raw[raw.oxygen.between(0, 20) & raw.temperature.between(5, 40)]
    # Hour t contains measurements in (t-1h, t]. Exact-timestamp duplicates contribute one mean.
    by_timestamp = raw.groupby("time")[["oxygen", "temperature"]].mean()
    return by_timestamp.resample("h", closed="right", label="right").mean().dropna()


def replay(hourly):
    state = PondState()
    rows, labels, origins = [], [], []
    previous = None
    for row in hourly.itertuples():
        if previous is not None and row.Index - previous == ONE_HOUR:
            features = state.features()
            if features is not None:
                rows.append(features / FEATURE_SCALE)
                labels.append(row.oxygen - features[0])
                origins.append(previous)
        state.observe(row.Index, row.oxygen, row.temperature)
        previous = row.Index
    return np.array(rows).reshape(-1, len(FEATURE_SCALE)), np.array(labels), pd.DatetimeIndex(origins)


def split_site(path, expected, cut):
    hourly = hourly_readings(path, expected)
    # Split the raw hourly states first. The test must warm up independently.
    # The first test bin ends one hour after the cut, so its samples are all later than the cut.
    cutoff = pd.Timestamp(cut)
    return tuple(replay(part) for part in (hourly.loc[hourly.index < cutoff], hourly.loc[hourly.index > cutoff]))


def load_site(path, plan, name):
    expected = plan["sites"][name]
    parts = split_site(path, expected, plan["cut2"])
    if tuple(len(y) for _, y, _ in parts) != (expected["train"], expected["test"]):
        raise ValueError(f"Replay window counts differ from the plan for {name}")
    return tuple((x, y) for x, y, _ in parts)


def baselines(train, test, alpha):
    x, y = train
    x_test, _ = test
    predictions = [np.zeros(len(x_test))]
    center = x.mean(axis=0)
    spread = x.std(axis=0)
    spread[spread == 0] = 1
    x = (x - center) / spread
    x_test = (x_test - center) / spread
    for columns in ([0, 3], list(range(x.shape[1]))):
        design = np.c_[x[:, columns], np.ones(len(x))]
        penalty = np.diag([alpha * len(x)] * len(columns) + [0.0])
        weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        predictions.append(r.pred(weights, x_test[:, columns]))
    return predictions


def test_contribution(data, global_model, personal, n_sites, n_test, alpha):
    x, y = data[1]
    predictions = baselines(*data, alpha)
    predictions += [r.pred(model, x) for model in (global_model, personal)]
    errors = np.square(np.asarray(predictions) - y)
    return np.r_[errors.sum(axis=1) / n_test, np.sqrt(errors.mean(axis=1)) / n_sites]


def prepare_plan(aqua_plan, dataset_dir, output):
    plan = read_json(aqua_plan)
    sites = {}
    for name in plan["sites"]:
        path = dataset_dir / f"{name}.csv"
        canonical = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(canonical.replace(b"\n", b"\r\n")).hexdigest() != plan["sites"][name]["csv_sha256_crlf"]:
            raise ValueError(f"CSV fingerprint differs from the original cohort at {name}")
        fingerprint = sha256(canonical).hexdigest()
        info = {"csv_sha256_lf": fingerprint}
        train, test = split_site(path, info, plan["cut2"])
        sites[name] = info | {"train": len(train[1]), "test": len(test[1])}
    # One fixed linear configuration across ponds and seeds, with no metric-based tuning.
    d = {"protocol": plan["protocol"], "task": "pond_twin", "cut2": plan["cut2"], "sites": sites,
         "runs": [{"seed": s, "global_config": {"alpha": 0.001, "lr": 0.05, "epochs": 1, "rounds": 40},
                   "sgd_config": {"alpha": 0.001, "lr": 0.01, "epochs": 5}} for s in range(5)]}
    write_json(output, d)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--aqua-plan", type=Path, default=Path(__file__).with_name("aqua_plan.json"))
    cli.add_argument("--dataset-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    prepare_plan(args.aqua_plan, args.dataset_dir, args.output)
