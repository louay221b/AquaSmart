"""Offline numerical oracle for public datasets. Never run inside the coordinator."""
import argparse
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from learning import (
    FEATURE_SCALE, decode_metrics, feature_moments, load_site, normalize, normalizer, personalize,
    r, test_contribution,
)
from settings import HERE, MODEL_DIM, SCALE, STATS_SCALE, plan_for_seed, read_json, write_json


def max_diff(a, b):
    return float(np.max(np.abs(np.asarray(a) - b)))


def same_step(sites, plan, run, input_model, rng):
    sizes = {name: counts["train"] for name, counts in plan["sites"].items()}
    total = sum(sizes.values())
    conf = run["global_config"]
    weighted = [
        (sizes[name] / total) * r.local_train(
            *site[0], input_model, conf["alpha"], rng, epochs=conf["epochs"], lr=conf["lr"]
        )
        for name, site in sites.items()
    ]
    return np.sum(weighted, axis=0)


def run_verification(result, plan, run, plan_hash, dataset_dir):
    names = tuple(plan["sites"])
    rounds = run["global_config"]["rounds"]
    if (result["plan_sha256"] != plan_hash or tuple(result["sites"]) != names
            or result["seed"] != run["seed"] or result["protocol"] != plan["protocol"]):
        raise ValueError("The run and the public plan differ")
    if [row["round"] for row in result["rounds"]] != list(range(1, rounds + 1)):
        raise ValueError("Missing or unordered rounds")
    if any(row["n_masked_uploads"] != len(names)
           for row in [result["scaling"], *result["rounds"], result["evaluation"]]):
        raise ValueError("Incomplete roster")

    twin_task = plan.get("task") == "pond_twin"
    site_loader, feature_scale = load_site, FEATURE_SCALE
    if twin_task:
        import pond_twin
        if result.get("task") != plan["task"]:
            raise ValueError("Expected digital-twin evidence")
        site_loader, feature_scale = pond_twin.load_site, pond_twin.FEATURE_SCALE
    raw = {name: site_loader(dataset_dir / f"{name}.csv", plan, name) for name in names}
    train_total = sum(item["train"] for item in plan["sites"].values())
    test_total = sum(item["test"] for item in plan["sites"].values())
    stats = np.sum([feature_moments(site[0][0], train_total) for site in raw.values()], axis=0)
    stats_error = max_diff(result["scaler"], stats)

    secure_sites = {name: normalize(site, normalizer(np.asarray(result["scaler"]), feature_scale))
                    for name, site in raw.items()}
    # Exact pooled standardization from the original V5 plaintext pipeline.
    x = np.vstack([site[0][0] for site in raw.values()])
    exact_scaler = x.mean(axis=0), x.std(axis=0) + 1e-9 / feature_scale
    plain_sites = {name: normalize(site, exact_scaler) for name, site in raw.items()}

    conf = run["global_config"]
    fedavg = r.fedavg(plain_sites, names, conf["alpha"], run["seed"], T=rounds,
                     lr=conf["lr"], epochs=conf["epochs"], track=True)
    secure_rng = np.random.default_rng(run["seed"])
    model = np.zeros(MODEL_DIM)
    round_comparison = []
    for record, expected_plain in zip(result["rounds"], fedavg["hist"]):
        expected_step = same_step(secure_sites, plan, run, model, secure_rng)
        model = np.asarray(record["model"])
        round_comparison.append({
            "round": record["round"],
            "same_input_error_inf": max_diff(model, expected_step),
            "trajectory_error_inf": max_diff(model, expected_plain),
        })

    def test_moments(sites, w):
        values = []
        for name, site in sites.items():
            personal = personalize(site, name, names, w, run)
            if twin_task:
                contribution = pond_twin.test_contribution(site, w, personal, len(names), test_total, conf["alpha"])
            else:
                contribution = test_contribution(site, w, personal, len(names), test_total)
            values.append(contribution)
        return np.sum(values, axis=0)

    def metrics(moments):
        if twin_task:
            micro, macro = np.split(moments, 2)
            return {method: {"micro": float(np.sqrt(micro[i])), "macro": float(macro[i])}
                    for i, method in enumerate(pond_twin.METHODS)}
        return decode_metrics(moments)

    observed_moments = np.asarray(result["aggregate_test_moments"])
    test_error = max_diff(observed_moments, test_moments(secure_sites, model))
    bound = len(names) / (2 * SCALE)
    step_error = max(row["same_input_error_inf"] for row in round_comparison)
    stats_bound = len(names) / (2 * STATS_SCALE)
    for phase, error, limit in (("preprocessing", stats_error, stats_bound),
                                ("training", step_error, bound), ("evaluation", test_error, bound)):
        if not np.isfinite(error) or error > limit + 1e-14:
            raise AssertionError(f"{phase}: {error} exceeds quantization bound {limit}")

    secure_metrics = metrics(observed_moments)
    plain_metrics = metrics(test_moments(plain_sites, fedavg["w"]))
    metric_delta = {method: {metric: val - plain_metrics[method][metric]
                             for metric, val in scores.items()}
                    for method, scores in secure_metrics.items()}
    frame_bytes = [row["frame_bytes"] for row in result["rounds"]]
    elapsed = [row["wall_sec"] for row in result["rounds"]]
    return {
        "protocol": plan["protocol"], "run_id": result["run_id"], "plan_sha256": plan_hash,
        "seed": run["seed"], "site_count": len(names), "rounds": rounds,
        **({"task": "pond_twin", "train_windows": train_total, "test_windows": test_total} if twin_task else
           {"train_intervals": train_total, "test_intervals": test_total}),
        "quantization_bound_inf": bound,
        "scaler_quantization_bound_inf": stats_bound,
        "scaler_same_input_error_inf": stats_error, "max_training_same_input_error_inf": step_error,
        "test_same_input_error_inf": test_error,
        "max_trajectory_error_inf": max(row["trajectory_error_inf"] for row in round_comparison),
        "final_trajectory_error_inf": round_comparison[-1]["trajectory_error_inf"],
        "secure_metrics": secure_metrics, "plaintext_metrics": plain_metrics,
        "secure_minus_plaintext": metric_delta, "round_comparison": round_comparison,
        "mean_training_round_application_bytes": float(np.mean(frame_bytes)),
        "mean_training_round_wall_ms": float(1000 * np.mean(elapsed)),
        "p95_training_round_wall_ms": float(1000 * np.percentile(elapsed, 95)),
        "scaler_application_bytes": result["scaling"]["frame_bytes"],
        "evaluation_application_bytes": result["evaluation"]["frame_bytes"],
        "application_bytes_total": sum(frame_bytes) + result["scaling"]["frame_bytes"]
        + result["evaluation"]["frame_bytes"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset-dir", type=Path, required=True)
    cli.add_argument("--plan", type=Path, default=HERE / "aqua_plan.json")
    cli.add_argument("--result", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = read_json(args.result)
    plan, run, plan_hash = plan_for_seed(args.plan, result["seed"])
    evidence = run_verification(result, plan, run, plan_hash, args.dataset_dir)
    write_json(args.output, evidence)
    print(f"Verified {evidence['rounds']} rounds. Saved {args.output}")
