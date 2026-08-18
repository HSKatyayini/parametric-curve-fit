
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.spatial import cKDTree

DATA_PATH = "xy_data.csv"


T_MIN, T_MAX = 6, 60
N_DENSE = 4000


BOUNDS = [
    (0.001, 49.999),   # theta (degrees), strictly inside (0, 50)
    (-0.0499, 0.0499),  # M, strictly inside (-0.05, 0.05)
    (0.001, 99.999),   # X, strictly inside (0, 100)
]


def curve_xy(theta_deg, M, X, t):
    """Evaluate the parametric curve at parameter values t."""
    th = np.deg2rad(theta_deg)
    expo = np.exp(M * np.abs(t))
    x = t * np.cos(th) - expo * np.sin(0.3 * t) * np.sin(th) + X
    y = 42 + t * np.sin(th) + expo * np.sin(0.3 * t) * np.cos(th)
    return x, y


def cost(params, pts, t_dense):
    theta, M, X = params
    cx, cy = curve_xy(theta, M, X, t_dense)
    curve_pts = np.column_stack([cx, cy])
    tree = cKDTree(curve_pts)
    _, idx = tree.query(pts, k=1)
    nearest = curve_pts[idx]
    return np.sum(np.abs(nearest - pts))  # total L1 distance


def main():
    df = pd.read_csv(DATA_PATH)
    pts = df[["x", "y"]].to_numpy()
    t_dense = np.linspace(T_MIN, T_MAX, N_DENSE)

    # Stage 1: global search
    result = differential_evolution(
        cost, BOUNDS, args=(pts, t_dense), seed=42, maxiter=300, popsize=25,
        tol=1e-10, polish=True,
    )

    # Stage 2: local polish
    refined = minimize(
        cost, result.x, args=(pts, t_dense), method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000},
    )

    theta, M, X = refined.x
    print(f"theta = {theta:.6f} deg")
    print(f"M     = {M:.6f}")
    print(f"X     = {X:.6f}")
    print(f"total L1 cost = {refined.fun:.6f}  "
          f"(mean per point = {refined.fun/len(pts):.6f})")


if __name__ == "__main__":
    main()
