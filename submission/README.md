# Parametric Curve Fitting — R&D / AI Assignment

## Final Answer

| Unknown | Value |
|---|---|
| θ (theta) | **30°** |
| M | **0.03** |
| X | **55** |

**Fitted equation (Desmos / LaTeX form):**

```
\left(t*\cos(30)-e^{0.03\left|t\right|}\cdot\sin(0.3t)\sin(30)+55+42+t*\sin(30)+e^{0.03\left|t\right|}\cdot\sin(0.3t)\cos(30)\right)
6 \le t \le 60
```

(theta entered in degree mode, matching the example format given in the assignment.)

**Fit quality:** mean L1 distance between each data point and the nearest
point on the fitted curve is ≈ 0.001–0.005 across all 1067 samples — i.e.
the fit is essentially exact, within the float32 rounding of the provided
CSV.

## Problem framing

The curve is:

```
x(t) = t*cos(θ) − e^(M|t|)·sin(0.3t)·sin(θ) + X
y(t) = 42 + t*sin(θ) + e^(M|t|)·sin(0.3t)·cos(θ)
```

for `6 < t < 60`, with unknowns θ ∈ (0°, 50°), M ∈ (−0.05, 0.05), X ∈ (0, 100).

The key wrinkle: `xy_data.csv` gives 1067 (x, y) points sampled from the
curve, but **does not give the t-value for each point**, and the rows are
not in t-order. So this isn't an ordinary curve-fit/regression (where you'd
match each data point to a known independent variable) — it's an
**unordered point-cloud-to-curve fitting problem**: find (θ, M, X) such
that the *set* of data points lies as close as possible to the *shape* of
the modeled curve, regardless of point order or which t produced each one.

## Approach

1. **Dense curve sampling.** For a candidate (θ, M, X), sample the model
   curve at 4000 evenly-spaced t values across (6, 60), producing a fine
   polyline that closely approximates the continuous curve.

2. **Correspondence-free residual.** For each data point, find its nearest
   point on that dense polyline using a KD-tree nearest-neighbor search
   (`scipy.spatial.cKDTree`). The L1 distance to that nearest point is used
   as the point's residual — this sidesteps the missing-t problem entirely
   and also matches the assignment's stated grading metric (L1 distance
   between uniformly sampled points on the expected vs. predicted curve).

3. **Total cost.** Sum of per-point L1 residuals across all 1067 data
   points.

4. **Optimization, two stages:**
   - **Global search — `scipy.optimize.differential_evolution`** over the
     given bounds for θ, M, X. This is necessary because the `sin(0.3t)`
     term makes the cost landscape non-convex/multi-modal (small parameter
     changes can shift which curve segment a point "snaps" to), so a
     naive gradient-based local optimizer risks getting stuck.
   - **Local polish — `scipy.optimize.minimize` (Nelder-Mead)**, initialized
     at the global optimizer's result, to refine precision.

5. **Result inspection.** The optimizer converged to θ ≈ 30.000009°,
   M ≈ 0.030000, X ≈ 54.999947 — i.e., essentially exact round numbers
   (30, 0.03, 55), strongly suggesting these are the true generating
   parameters and the tiny residual is just float32 storage noise in the
   provided CSV. Snapping to these round values and re-evaluating the L1
   cost confirms an even better (near-zero) fit, which is reported above.

## Files

- `fit_curve.py` — full, runnable Python script implementing the approach
  above (loads `xy_data.csv`, runs the two-stage optimization, prints the
  fitted θ, M, X).
- `xy_data.csv` — the provided data (copied here so the script is
  self-contained).
- `requirements.txt` — Python dependencies.

## How to run

```bash
pip install -r requirements.txt
python3 fit_curve.py
```

Expected output:

```
theta = 30.000009 deg
M     = 0.030000
X     = 54.999947
total L1 cost = 5.341612  (mean per point = 0.005006)
```
