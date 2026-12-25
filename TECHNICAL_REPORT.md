# Intervention targeting with one slot for every five rows

Technical report · ORBIT-Causal

ORBIT-Causal compares two frozen targeting policies on 2,000,000 disjoint observations from randomized Criteo Uplift v2.1. E7 and C3 receive the same 20% allocation budget. The relevant question is which rows change treatment when the score changes.

## Estimation

The locked evaluator uses common treated and untreated outcome predictions and a common propensity in an augmented inverse probability weighted estimate. For a binary policy $a$, its row contribution combines the predicted outcome under $a$ with the observed residual when the assigned treatment agrees, weighted by the inverse probability of agreement.

Subtract the two contributions on the same row before averaging. Rows with identical decisions cancel. The disagreement rate of 8.0304% therefore locates the value contrast in 160,608 rows. The calibration analysis compares grouped predicted effects against doubly robust scores. Its bootstrap uses an influence-function approximation.

## Locked estimates

| Measure | E7 | C3 | E7 minus C3, paired 95% interval |
| --- | ---: | ---: | ---: |
| Policy value | 0.006041 | 0.005644 | [0.000111, 0.000682] |
| Calibration RMSE | 0.005088 | 0.009470 | [−0.005921, −0.002863] |

The value difference was 0.000397. The one-sided 95% lower bound of 0.000148 clears the prespecified noninferiority margin of −0.000250. The calibration difference was −0.004382. Both comparisons used 4,000 paired bootstrap draws over 1,956,145 clusters.

## Verification

All six benchmark gates passed. Inspect the frozen metrics and bootstrap draws, then use the independent replay audit with the required row-level inputs. The public compact record excludes the raw dataset and full replay. Repeated selection on this holdout would invalidate its role. These estimates apply to the benchmark allocation and cannot determine commercial return.

## Source record

- [Project documentation at 442165d96](https://github.com/ReviveCoding/ORBIT-Causal/blob/442165d969436b91a9001c63faf2c7e92078162a/README.md)
- [results/metrics.json](https://github.com/ReviveCoding/ORBIT-Causal/blob/442165d969436b91a9001c63faf2c7e92078162a/results/metrics.json)
- [scripts/run_locked_holdout.py](https://github.com/ReviveCoding/ORBIT-Causal/blob/442165d969436b91a9001c63faf2c7e92078162a/scripts/run_locked_holdout.py)
- [src/orbit_causal/locked_evaluation.py](https://github.com/ReviveCoding/ORBIT-Causal/blob/442165d969436b91a9001c63faf2c7e92078162a/src/orbit_causal/locked_evaluation.py)
- [results/bootstrap_draws.csv](https://github.com/ReviveCoding/ORBIT-Causal/blob/442165d969436b91a9001c63faf2c7e92078162a/results/bootstrap_draws.csv)
