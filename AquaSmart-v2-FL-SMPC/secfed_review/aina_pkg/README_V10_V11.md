# SecFed V10--V11 / independent-clients BDG2 extension

This add-on completes the research code already published under `correction_v1`--`correction_v9`.

## Layout

- `correction_v10/`: prospective-design/frozen-configuration **retrospective** local-data scarcity comparison on Case Study A and Building Data Genome 2, with 5 seeds and local ridge, FedAvg and personalized SGD. Contains the CLI, PowerShell runner, 6 tests, plotting scripts, and frozen V5/V6 reference JSONs.
- `correction_v11/`: isolated per-site training and cryptographic masking on the aquaculture cohort, with independently provisioned signing keys, certificate enrollment, lab launcher, replay verification, and tests.
- `correction_v11_bdg2/`: the same independent-client architecture applied to BDG2's **15 sites** (5 seeds), including per-site bundle creation from the original BDG2 CSVs, Bubblewrap/mTLS execution, frozen-V6 numerical replay checks, summaries and tests.
- `correction_v7/vendor/fl_smpc/secure_aggregation.py`: backwards-compatible SecureClient option for externally provisioned Ed25519 signing keys. Otherwise the V7 aggregation protocol is unchanged.

## Install

From `AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg`:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s correction_v10/tests -v
python -m unittest discover -s correction_v11/tests -v
python -m unittest discover -s correction_v11_bdg2/tests -v
```

V10 may be executed on Windows/Python. Independent-client V11 experiments **require Linux** with `bubblewrap`, enabled user namespaces, `openssl`, and Python dependencies from `requirements.txt`. On Windows, Ubuntu under WSL2 is supported when isolation works.

For each workflow, follow the corresponding `correction_v*/README_FR.md`.

## BDG2 independent clients (prepared data stay PRIVATE)

Prepare on a trusted machine using the original audited V6 source files:

```bash
python correction_v11_bdg2/prepare_bdg2.py --dataset-dir bdg2_dataset --out bdg2_v11_prepared
```

Then inside Linux/WSL2, with user namespaces enabled and Bubblewrap installed:

```bash
mkdir -p bdg2_v11_results
for seed in 0 1 2 3 4; do
    python correction_v11_bdg2/run_bdg2_lab.py --prepared bdg2_v11_prepared --seed "$seed" --output "bdg2_v11_results/bdg2_seed${seed}_server.json"
    python correction_v11_bdg2/verify_bdg2.py --prepared bdg2_v11_prepared --result "bdg2_v11_results/bdg2_seed${seed}_server.json" --output "bdg2_v11_results/bdg2_seed${seed}_verified.json"
done
python correction_v11_bdg2/summarize_bdg2.py --results-dir bdg2_v11_results --output-dir bdg2_v11_summary
```

The five reference-selected BDG2 runs comprise **180** training rounds (40, 40, 20, 40, 40), not 200. A local Ubuntu/WSL2 campaign completed all five verifications against frozen V6; experimental log/summary archives are maintained separately from the source tree. Never compare V11 per-round wall time directly to V8's distinct benchmark topology.

## Publication and privacy boundaries

- Do NOT commit `dataset/`, `bdg2_dataset/`, `bdg2_v11_prepared/`, `private/`, any `*.npz` site bundles, signing keys, TLS certificates, credentials, model-output files, or personal data.
- The preparation step reads all raw BDG2 CSVs and is a **trusted laboratory preparator**; it does not demonstrate privacy against that preparator or the host administrator.
- The V11 isolated runtime uses honest-but-curious coordinator and non-colluding honest participants, complete roster for BDG2, and excludes malicious-server or host-admin adversaries. Its replay validator is a trusted **offline oracle** accessing all bundles, not a server actor in the protected runtime.
- V10 on data scarcity reuses previously examined test periods and frozen hyperparameters; treat it as an exploratory retrospective analysis, not confirmatory or cryptographic evaluation.
- This directory tracks experimental *source code* and reference configurations, not raw datasets, privately prepared client bundles, or full runtime results.
