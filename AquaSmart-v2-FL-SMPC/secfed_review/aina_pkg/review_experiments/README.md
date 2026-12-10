# SecFed review experiments

Code for the experiments added during the review of the SecFed paper (`mainRihab`, `mainRihabV1`, `mainRihabV2`). Every script was generated from the analysis cells that produced the numbers in the manuscript. Re-running them reproduces the recorded outputs (see *Reproducibility check* below).

The scripts reuse the SecFed implementation already in this repository: `correction_v15c/` (secure-pipeline twin) and `correction_v15a/original/ss_twin_v2.py` (sampled benchmark). Nothing in those folders is modified.

## Layout

Place this folder inside `AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg/`, e.g. as `aina_pkg/review_experiments/`. Scripts then find the package automatically.

```
review_experiments/
  README.md
  requirements.txt
  scripts/
    00_check_sampled_benchmark.py
    01_recovery_study.py
    02_sign_tests_fullrow.py
    03_population_baselines_abrupt.py
    04_coldstart_oracle.py
    05_twin_rerun_check.py
    06_scenario_baselines.py
    07_bias_fix.py
    08_leakage.py
  notebooks/
    secfed_all_runs.ipynb   # the original cells with their recorded outputs
```

## Data

All scripts except `01` and `02` need the sampled BDG2 cache `bdg2_cache.pkl` (15 sites × 24 months, 533,825 rows). Build it from the Building Data Genome 2 files (`metadata.csv`, `electricity.csv`, `weather.csv`) with `correction_v15a/original/bdg2_load.py`, then point `SECFED_CACHE` to it. The cache is not committed (about 40 MB).

## Running

```bash
pip install -r requirements.txt
export SECFED_CACHE=/path/to/bdg2_cache.pkl
export SECFED_OUT=results            # optional, default ./results
cd scripts
for f in 0*.py; do python "$f"; done
```

`SECFED_PKG` defaults to the folder two levels above `scripts/` (i.e. `aina_pkg`). Set it if you place the folder elsewhere.

## Scripts and the manuscript statements they support

| Script | What it does | Outputs (under `SECFED_OUT`) | Used in | Time* |
|---|---|---|---|---|
| `00_check_sampled_benchmark.py` | Loads the cache and prints the paper's sampled benchmark table from `correction_v15c/reference/ss2_rmse.csv` | printed table | sanity check | 1 s |
| `01_recovery_study.py` | Synthetic recovery of Σθ, Q, s̄, ν0 (K=15, M=12, d=8, two drift levels, n ∈ {100, 500, 1500}, 200 replicates) and the α=0 attribution check | `recovery/recovery_summary.csv`, `recovery_replicates.csv`, `recovery_alpha0_n500.csv` | Sect. 4.2 "Estimator recovery" | 45 s |
| `02_sign_tests_fullrow.py` | Exact two-sided site sign tests with Holm correction on the full-row win counts | `tests/sign_tests_dynamic.csv`, `sign_tests_coldstart.csv` | abstract ("nine Holm-significant"), Sects. 4.3–4.4 | 1 s |
| `03_population_baselines_abrupt.py` | Offsets 0/0.3/1, 20/100 labels: DLMM-style REML prior (Q=0 and SecFed Q), target-only adaptive-Q KF, oracle-λ proximal (α=0.1 and 0) vs KF-site | `baselines/baselines_sampled.csv` | Table 2 of `mainRihab`; oracle sentence in V2 | 15 s |
| `04_coldstart_oracle.py` | Cold start on the sample: EB-diag vs oracle-λ proximal, α=0.1 and α=0 | `baselines/coldstart_oracle_sampled.csv` | `mainRihab` Sect. 4.3 | 6 s |
| `05_twin_rerun_check.py` | Re-runs the V15C twin for all 15 targets and compares with the repository's reference CSVs; prints one trajectory | `dt_check/rerun_vs_reference.csv`, `example_trajectory.csv` | twin reproduction check | 9 s |
| `06_scenario_baselines.py` | All six scenarios × 5/10/20/100 labels: KF-site vs Q=0, DLMM prior (Q=0 / SecFed Q), target-only adaptive-Q KF; whole test period, first three test months, first three months after a change | `baselines/v2_scenario_baselines.csv` | V2 Sect. 4.4 "Population-model baselines", abstract | 40 s |
| `07_bias_fix.py` | Moments from unpenalized (α=0) and weakly penalized (α=0.001) site fits, and (1+α)² inflation; RMSE and 90% coverage | `baselines/v2_alpha0_moments.csv`, `v2_bias_fix_variants.csv` | V2 Sect. 4.2 | 36 s |
| `08_leakage.py` | Site attributes recoverable from per-site summaries (exact; observation-level DP noise at ε=1 and 0.1, δ=1e-5) vs from SecFed's sums; site re-identification | `leakage/per_site_vs_sums.csv` | V2 abstract and Sect. 4.5 | 1 s |

\* On a two-core cloud machine.

Notes:
- `02` contains the site win counts transcribed from `evidence/v15/E/dynamic_paired.csv` and `cold_paired.csv` (mode=full) in the Overleaf project. Those evidence files are not in this repository.
- `06` uses the same scenario generator as `correction_v15e/model.py`: change from the sixth test month; ramp of 0.25/month to 1; Recurrent = offsets 1 and 0 alternating every two months; Residual ×1.5 around the regional predictor. Label draws match the paper's sampled benchmark where cells coincide, so KF-site reproduces the published sampled values exactly.
- The DLMM baseline is fitted in plaintext from each site's Z'Z, Z'y, y'y and count. A one-shot mixed model needs these per-site summaries; secure sums cannot provide them.
- `03` and `06` write per-month rows to `SECFED_OUT/scratch/` for later analysis.

## Reproducibility check

All nine scripts were run in fresh processes and their outputs compared with the files recorded during the analysis:

- `01`, `02`, `04`, `05`, `07`, `08`: identical (maximum absolute difference 0).
- `03` and `06`: identical except the DLMM (REML) rows. The L-BFGS-B fit of the variance components converges to slightly different optima between runs, which changes those RMSEs in the 4th–5th decimal. Five site-win counts move by ±1, all in cells far from significance. No significance decision and no number quoted in the manuscript changes.

The notebook `notebooks/secfed_all_runs.ipynb` holds the original cells with their recorded outputs, in the order they were run. It includes two cells that stopped with an error and were then fixed; the scripts contain only the fixed code.

Tested with Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 (see `requirements.txt`). The secure-protocol tests of `correction_v15c` (`python -m unittest discover -s correction_v15c/tests`) also pass.
