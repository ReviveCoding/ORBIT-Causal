"""Score Criteo v2.1 features with the frozen E7 and C3 estimators."""
import argparse
import hashlib
import io
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_locked_holdout import EXPECTED_ARTIFACT_SHA256, make_policy, validate_portfolio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts/frozen_candidate_portfolio.joblib")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path)
    group.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    content = args.weights.read_bytes()
    if hashlib.sha256(content).hexdigest() != EXPECTED_ARTIFACT_SHA256:
        parser.error("Unexpected portfolio SHA-256")
    models = validate_portfolio(joblib.load(io.BytesIO(content)))
    cols = [f"f{i}" for i in range(12)]
    x = (pd.read_csv(args.csv, usecols=cols, dtype=float)[cols] if args.csv else
         pd.DataFrame(np.arange(120).reshape(10, 12) / 120, columns=cols))
    if x.empty or not np.isfinite(x.to_numpy()).all():
        parser.error("Expected finite, nonempty f0 through f11")
    e7 = models["E7"]
    blend = sum(w * models[k].predict_effect(x) for k, w in e7["weights"].items())
    scores = {"E7": e7["affine_intercept"] + e7["affine_slope"] * blend,
              "C3": models["C3"].predict_effect(x)}
    output = pd.DataFrame(scores)
    for model, effect in scores.items():
        output[model + "_selected"] = make_policy(effect).astype(int)
    output.to_csv(sys.stdout, index_label="row_id")


if __name__ == "__main__":
    main()
