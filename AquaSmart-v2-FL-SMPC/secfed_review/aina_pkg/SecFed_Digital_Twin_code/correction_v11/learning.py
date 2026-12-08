"""Client-local V5 preprocessing, FedAvg contributions and final adaptation."""
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from settings import BASE, FEATURE_SCALE
# V5 uses the same CSV parser, blocks and calendar cuts.
sys.path.insert(0, str(BASE / "correction_v5"))
import run_synchronized as v5
from protocol import clean

FE = v5.a.FE
TARGET = v5.a.TARGET
r = v5.r
FEATURE_SCALE = np.asarray(FEATURE_SCALE, dtype=float)


def load_site(csv, plan, name):
    raw = Path(csv).read_bytes()
    expected = plan["sites"][name]
    if sha256(raw).hexdigest() != expected["csv_sha256_crlf"]:
        lf = raw.replace(b"\r\n", b"\n")
        if sha256(lf.replace(b"\n", b"\r\n")).hexdigest() != expected["csv_sha256_crlf"]:
            raise ValueError(f"CSV fingerprint differs from the frozen V5 site {name}")
    d = clean(pd.read_csv(csv, low_memory=False))
    (fit, validation, test), _ = v5.split_one(
        d, pd.Timestamp(plan["cut1"]), pd.Timestamp(plan["cut2"])
    )
    train = pd.concat([fit, validation], ignore_index=True)
    intervals = {k: "mean" for k in FE} | {TARGET: "first"}
    train, test = [
        split.groupby("interval", sort=False).agg(intervals).reset_index(drop=True)
        for split in (train, test)
    ]
    if (len(train), len(test)) != (expected["train"], expected["test"]):
        raise ValueError(f"Interval counts differ from the V5 plan at {name}")
    nitrate = train.nitrate.median()
    if not np.isfinite(nitrate):
        raise ValueError("This cohort requires an observed training nitrate median at every site")

    def arrays(split):
        features = split[FE].assign(nitrate=split.nitrate.fillna(nitrate)).to_numpy(float)
        return features / FEATURE_SCALE, np.log1p(split[TARGET].to_numpy(float))

    return arrays(train), arrays(test)


def feature_moments(train_x, total_train):
    return np.r_[train_x.sum(axis=0), np.square(train_x).sum(axis=0)] / total_train


def normalizer(moments, feature_scale=FEATURE_SCALE):
    mean, second_moment = np.split(moments, 2)
    sigma = np.sqrt(np.maximum(second_moment - mean**2, 0)) + 1e-9 / feature_scale
    return mean, sigma


def normalize(site, scaler):
    mean, sigma = scaler
    return tuple(((x - mean) / sigma, y) for x, y in site)


def local_step(site, name, sizes, model, config, rng):
    """Advance the original V5 RNG schedule using only other sites' public counts."""
    train, _ = site
    update = None
    for peer, count in sizes.items():
        if peer == name:
            update = r.local_train(
                *train, model, config["alpha"], rng, epochs=config["epochs"], lr=config["lr"]
            )
        else:
            for _ in range(config["epochs"]):
                rng.permutation(count)
    return update * (sizes[name] / sum(sizes.values()))


def personalize(site, name, names, model, run):
    config = run["sgd_config"]
    rng = np.random.default_rng(np.random.SeedSequence([run["seed"], names.index(name), 913]))
    return r.local_train(
        *site[0], model, config["alpha"], rng, epochs=config["epochs"], lr=config["lr"]
    )


def test_contribution(site, model, personal, n_sites, total_test):
    x, y = site[1]
    global_error, personal_error = (np.square(r.pred(w, x) - y) for w in (model, personal))
    return np.array([
        global_error.sum() / total_test, personal_error.sum() / total_test,
        np.sqrt(global_error.mean()) / n_sites, np.sqrt(personal_error.mean()) / n_sites,
        y.sum() / total_test, np.square(y).sum() / total_test,
    ])


def decode_metrics(total):
    global_mse, personal_mse, global_macro, personal_macro, label_mean, label_square = total
    variance = label_square - label_mean**2
    if min(global_mse, personal_mse, global_macro, personal_macro) < 0 or variance <= 0:
        raise ValueError("Invalid aggregate test statistics")
    return {
        "global": {"micro": float(np.sqrt(global_mse)), "macro": float(global_macro),
                   "r2": float(1 - global_mse / variance)},
        "personalized": {"micro": float(np.sqrt(personal_mse)), "macro": float(personal_macro),
                         "r2": float(1 - personal_mse / variance)},
    }
