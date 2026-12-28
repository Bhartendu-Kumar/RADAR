# Methodology and Guarantees

## Repair

For base score `P`, label `Y`, and available information `Z`, scalar repair
serves `tau(P)`. It cannot separate answers that share `P`.

PAIC fits a bounded nondecreasing map from `P` to a bounded correctness probe
`g(Z)` on unlabeled target prompts. Each prompt receives equal total weight.
The map uses only `P` at serving. Its target quality depends on the probe's
error averaged at each score, not overall probe accuracy alone.

The standalone supervised calibrators use held-out labels. Temperature and
positive-slope Platt scaling preserve ordering; isotonic regression may create
ties.

## Adoption

For a frozen repair `h` and baseline `P`, RADAR computes each prompt's mean
squared-loss difference:

```text
D_j = mean_i [(Y_ji - h_ji)^2 - (Y_ji - P_ji)^2]
```

Negative values favor the repair. If `delta` is a whole-domain bound on
`|h(P) - P|`, then `|D_j| <= delta (2 - delta)`. The paired betting e-value is
a fixed mixture over configured stakes. With a fixed candidate family and
independent prompt clusters, adopting only after crossing the multiplicity
adjusted threshold controls false adoption at `alpha`.

The implementation verifies observed differences against the declared bound.
PAIC and isotonic maps compute an exact bound from their knots. Parametric maps
use the conservative bound one.

The guarantee does not survive selecting candidates, stakes, labels, or a
budget after inspecting outcomes. It concerns squared risk, not every review
threshold or downstream utility. The reported first-certification count follows
the first occurrence of each prompt in the adoption table; that order must be
fixed independently of outcomes for sequential interpretation.

## Diagnose after recalibration

The residual audit tests whether `(Y - score)` has a nonzero mean aligned with
the chosen feature kernel. It first averages residual features within each
prompt, then forms only cross-prompt products. Gaussian prompt multipliers
approximate the null distribution.

`linear` tests moments of the supplied features. `rbf_rff` draws a fixed
finite-dimensional random Fourier feature map for an RBF kernel. The random
map is selected from the configured seed without using labels.

To prevent accidental resource exhaustion, `random_features` is capped at
8,192, `bootstrap_draws` at 100,000, and the realized random-feature and
multiplier batches are checked against fixed memory budgets before allocation.

The multiplier result is asymptotic and requires independent prompt clusters,
a score and feature map fixed independently of audit labels, bounded outcomes,
and nondegenerate prompt-level covariance. RADAR raises an error rather than
returning a nominal p-value in the degenerate case.

## Drift

Population stability index, weighted Wasserstein distance, and mean shifts are
descriptive. They may motivate fitting a target PAIC map, but cannot decide
whether that map improves true risk. Adoption still requires target labels.
