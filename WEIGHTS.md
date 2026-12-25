# Frozen E7 and C3 portfolio

The file contains C1, C3, C5 and the E7 affine calibration. E7 combines 70% of C1 with 30% of C5 before calibration. The script checks the artifact digest before loading the trusted Joblib file. Treat untrusted Joblib files as executable code.

## Score new rows

In a separate Python 3.12 environment at the repository root, use the scikit-learn version that serialized the estimators. The development lock targets a different version.

```bash
python -m pip install -r weights-requirements.txt
python scripts/infer_portfolio.py --smoke
python scripts/infer_portfolio.py --csv features.csv > predictions.csv
```

The first synthetic row scores approximately 0.08731752 for E7 and 0.10130174 for C3. Supply a CSV with the twelve original pre-treatment columns `f0` through `f11`. Additional columns are ignored. Each selection flag depends on the full batch at 20% capacity. Score the entire decision cohort together. These are estimated effects on visits. Observed outcomes and treatment assignments are necessary for policy evaluation.

The checkout includes the exact release artifact. Add `--weights frozen_candidate_portfolio.joblib` to score an independent download. The SHA-256 is `047dbfd1f0ae48418b0de15e6f5da299a5d6fb575ecf81790afacf7a0a5df004`.

## Replay the original evaluation

The archived contract binds the original runner, Python package, data and model. Later source changes alter the code fingerprint. Use a full clone with LF checkouts, the same Python environment as above and a fresh output path. Obtain the [official Criteo Uplift v2.1 archive](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) and set `CRITEO` to its absolute path. Keep at least 5 GB free. The runner validates the compressed archive before evaluation.

```bash
git -c core.autocrlf=false worktree add --detach ../orbit-v039 c0247e9dd4919a8e65954237877f01129d68d25d
cd ../orbit-v039
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/run_locked_holdout.py run \
  --data "$CRITEO" --config configs/criteo_v2.json \
  --package-dir src/orbit_causal --artifact artifacts/frozen_candidate_portfolio.joblib \
  --parent-contract contracts/v0.3.8-selection-contract.json \
  --contract contracts/v0.3.9-selection-contract.json \
  --expected-contract-sha256 6df2b1271058421ed3f4e3640678e421468b0de7ec1c934b967c12014cc67967 \
  --output replay
python scripts/audit_locked_replay.py --output replay --report replay-audit.json
```

Compare `replay/metrics.json` with the archived `results/metrics.json`. The 2,000,000-row sample starts at priority offset 750,000. At 20% capacity, E7 and C3 achieved policy values of 0.006041 and 0.005644 and calibration RMSEs of 0.005088 and 0.009470. The paired analysis uses 4,000 profile-cluster bootstrap draws. Timing varies by host. A replay checks the original result and supplies no new independent evidence.

The portfolio derives from the Criteo Uplift Modeling Dataset v2.1. See [third-party terms](THIRD_PARTY_NOTICES.md) for attribution and CC BY-NC-SA 4.0 conditions.
