"""
Comparative Numerical Modeling of Urban Population Growth and Threshold Prediction
Datasets: Consolidated Official PSA Census Data (1990–2024)
  - Luzon:    City of Manila, National Capital Region (NCR)
  - Visayas:  Cebu City, Central Visayas (Region VII)
  - Mindanao: Davao City, Davao Region (Region XI)

Features:
  1. Lagrange vs. Newton's Divided Difference (fair benchmarking with validation separated from timed loops)
  2. Narrow (0.25-yr) vs. wide ([2024, 2040]) bracket comparison for Bisection, False Position, Newton-Raphson
  3. Reused f(c) residual values in bracketing solvers; full non-truncated column headers in [3B]
  4. Automatic export of consolidated long/wide CSVs and per-year CSV files (1990–2024)
"""

import csv
import os
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 1. CONSOLIDATED OFFICIAL PSA CENSUS METADATA & DATASETS (1990–2024)

CENSUS_META = [
    (1990, "1990-05-01", "1990 Census of Population and Housing (1990 CPH)", "NSO / PSA"),
    (1995, "1995-09-01", "1995 Census of Population (1995 POPCEN)", "NSO / PSA (Proclamation No. 849)"),
    (2000, "2000-05-01", "2000 Census of Population and Housing (2000 CPH)", "NSO / PSA (Proclamation No. 28)"),
    (2007, "2007-08-01", "2007 Census of Population (2007 POPCEN)", "NSO / PSA (Proclamation No. 1489)"),
    (2010, "2010-05-01", "2010 Census of Population and Housing (2010 CPH)", "NSO / PSA (Proclamation No. 362)"),
    (2015, "2015-08-01", "2015 Census of Population (2015 POPCEN)", "PSA (Proclamation No. 1269)"),
    (2020, "2020-05-01", "2020 Census of Population and Housing (2020 CPH)", "PSA (Proclamation No. 1179)"),
    (2024, "2024-07-01", "2024 Census of Population (2024 POPCEN-CBMS)", "PSA (Proclamation No. 973)"),
]

YEARS = np.array([m[0] for m in CENSUS_META], dtype=float)
BASE_YEAR = 1990.0
T_DATA = YEARS - BASE_YEAR  # Shifted time t = Year - 1990

CITIES = {
    "City of Manila": {
        "island": "Luzon",
        "region": "National Capital Region (NCR)",
        "pops": np.array(
            [1601234, 1654761, 1581082, 1660714, 1652171, 1780148, 1846513, 1902590],
            dtype=float,
        ),
        "hist_targets": [1700000.0, 1750000.0, 1850000.0],
        "future_targets": [1950000.0, 2000000.0, 2100000.0],
        "primary_target": 2000000.0,
        "sweep_thresholds": [1850000.0, 1950000.0, 2000000.0, 2050000.0, 2100000.0],
        "robust_target": 1750000.0,
        "color": "#1f77b4",
    },
    "Cebu City": {
        "island": "Visayas",
        "region": "Central Visayas (Region VII)",
        "pops": np.array(
            [610417, 662299, 718821, 799762, 866171, 922611, 964169, 965332],
            dtype=float,
        ),
        "hist_targets": [880000.0, 920000.0, 950000.0],
        "future_targets": [980000.0, 1000000.0, 1050000.0],
        "primary_target": 1000000.0,
        "sweep_thresholds": [950000.0, 980000.0, 1000000.0, 1025000.0, 1050000.0],
        "robust_target": 920000.0,
        "color": "#ff7f0e",
    },
    "Davao City": {
        "island": "Mindanao",
        "region": "Davao Region (Region XI)",
        "pops": np.array(
            [849947, 1006840, 1147116, 1366153, 1449296, 1632991, 1776949, 1848947],
            dtype=float,
        ),
        "hist_targets": [1500000.0, 1650000.0, 1750000.0],
        "future_targets": [1900000.0, 2000000.0, 2100000.0],
        "primary_target": 2000000.0,
        "sweep_thresholds": [1750000.0, 1900000.0, 2000000.0, 2050000.0, 2100000.0],
        "robust_target": 1650000.0,
        "color": "#2ca02c",
    },
}


def export_consolidated_census():
    """Export consolidated long-format CSV, wide-format CSV, and per-year CSV files."""
    long_path = "psa_census_consolidated_1990_2024.csv"
    wide_path = "psa_census_wide_1990_2024.csv"
    per_year_dir = "census_by_year"
    os.makedirs(per_year_dir, exist_ok=True)

    #. Consolidated Long-Format CSV (all cities x all census years)
    long_fields = [
        "city",
        "island_group",
        "region",
        "year",
        "t_shifted",
        "reference_date",
        "population",
        "net_change",
        "interval_years",
        "avg_annual_change",
        "cagr_pct",
        "census_program",
        "agency_proclamation",
    ]
    rows_by_year = {m[0]: [] for m in CENSUS_META}

    with open(long_path, "w", newline="", encoding="utf-8") as f_long:
        writer = csv.DictWriter(f_long, fieldnames=long_fields)
        writer.writeheader()
        for city, cfg in CITIES.items():
            pops = cfg["pops"]
            for i, (yr, ref_date, prog, proc) in enumerate(CENSUS_META):
                if i == 0:
                    net_chg = ""
                    interval = ""
                    avg_ann = ""
                    cagr = ""
                else:
                    net_chg_val = pops[i] - pops[i - 1]
                    interval_val = YEARS[i] - YEARS[i - 1]
                    avg_ann_val = net_chg_val / interval_val
                    cagr_val = ((pops[i] / pops[i - 1]) ** (1.0 / interval_val) - 1.0) * 100.0
                    net_chg = int(net_chg_val)
                    interval = int(interval_val)
                    avg_ann = f"{avg_ann_val:.2f}"
                    cagr = f"{cagr_val:.4f}"

                row = {
                    "city": city,
                    "island_group": cfg["island"],
                    "region": cfg["region"],
                    "year": yr,
                    "t_shifted": int(yr - BASE_YEAR),
                    "reference_date": ref_date,
                    "population": int(pops[i]),
                    "net_change": net_chg,
                    "interval_years": interval,
                    "avg_annual_change": avg_ann,
                    "cagr_pct": cagr,
                    "census_program": prog,
                    "agency_proclamation": proc,
                }
                writer.writerow(row)
                rows_by_year[yr].append(row)

    #2. Consolidated Wide-Format CSV (one row per census year across all 3 cities)
    city_names = list(CITIES.keys())
    wide_fields = (
        ["year", "t_shifted", "reference_date"]
        + city_names
        + ["tri_city_total", "census_program", "agency_proclamation"]
    )
    with open(wide_path, "w", newline="", encoding="utf-8") as f_wide:
        writer = csv.DictWriter(f_wide, fieldnames=wide_fields)
        writer.writeheader()
        for i, (yr, ref_date, prog, proc) in enumerate(CENSUS_META):
            row = {
                "year": yr,
                "t_shifted": int(yr - BASE_YEAR),
                "reference_date": ref_date,
                "census_program": prog,
                "agency_proclamation": proc,
            }
            total = 0
            for c in city_names:
                val = int(CITIES[c]["pops"][i])
                row[c] = val
                total += val
            row["tri_city_total"] = total
            writer.writerow(row)

    #3. Per-Year CSV Files
    for yr, yr_rows in rows_by_year.items():
        yr_path = os.path.join(per_year_dir, f"psa_tri_city_{yr}.csv")
        with open(yr_path, "w", newline="", encoding="utf-8") as f_yr:
            writer = csv.DictWriter(f_yr, fieldnames=long_fields)
            writer.writeheader()
            writer.writerows(yr_rows)

    print(
        f"Exported consolidated census datasets: {long_path}, {wide_path}, "
        f"and {len(rows_by_year)} per-year CSVs in ./{per_year_dir}/"
    )


# 2. INTERPOLATION METHODS (LAGRANGE & NEWTON'S DIVIDED DIFFERENCE)

def _validate_nodes(x_nodes, y_nodes):
    """Validate interpolation nodes for non-emptiness, matching length, and uniqueness."""
    if len(x_nodes) == 0:
        raise ValueError("At least one interpolation node is required.")
    if len(x_nodes) != len(y_nodes):
        raise ValueError(
            f"Mismatched node lengths: len(x)={len(x_nodes)} != len(y)={len(y_nodes)}."
        )
    for i in range(len(x_nodes)):
        for j in range(i + 1, len(x_nodes)):
            if abs(float(x_nodes[i]) - float(x_nodes[j])) < 1e-12:
                raise ValueError(f"Duplicate interpolation node detected at x={x_nodes[i]}.")


def lagrange_eval(x_nodes: np.ndarray, y_nodes: np.ndarray, x, validate: bool = True):
    """Evaluate Lagrange interpolating polynomial at scalar or array x in O(n^2)."""
    if validate:
        _validate_nodes(x_nodes, y_nodes)
    x_arr = np.asarray(x, dtype=float)
    n = len(x_nodes)
    result = np.zeros_like(x_arr, dtype=float)

    for i in range(n):
        basis = np.ones_like(x_arr, dtype=float)
        for j in range(n):
            if i != j:
                basis = basis * (x_arr - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result = result + y_nodes[i] * basis

    return float(result) if np.isscalar(x) else result


class NewtonDividedDifference:
    """
    Newton's Divided-Difference interpolating polynomial supporting:
      - O(n^2) initial divided-difference table construction
      - O(n) incremental point insertion without recomputing prior coefficients
      - O(n) evaluation and exact analytical derivative via coupled Horner's method
    """

    def __init__(self, x_nodes: np.ndarray, y_nodes: np.ndarray):
        _validate_nodes(x_nodes, y_nodes)
        self.x_nodes = list(map(float, x_nodes))
        self.y_nodes = list(map(float, y_nodes))
        self.coeffs = []
        self._last_diag = []
        self._build_table()

    def _build_table(self):
        n = len(self.x_nodes)
        table = np.zeros((n, n), dtype=float)
        table[:, 0] = self.y_nodes

        for j in range(1, n):
            for i in range(n - j):
                denom = self.x_nodes[i + j] - self.x_nodes[i]
                table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / denom

        self.coeffs = [float(table[0, j]) for j in range(n)]
        self._last_diag = [float(table[n - 1 - j, j]) for j in range(n)]

    def add_point(self, x_new: float, y_new: float, validate: bool = True):
        """Append a new census observation in O(n) operations."""
        x_new = float(x_new)
        y_new = float(y_new)
        if validate:
            for xi in self.x_nodes:
                if abs(x_new - xi) < 1e-12:
                    raise ValueError(f"Duplicate node x_new={x_new} already exists.")

        m = len(self.x_nodes)
        new_diag = [y_new]
        for j in range(1, m + 1):
            val = (new_diag[j - 1] - self._last_diag[j - 1]) / (x_new - self.x_nodes[m - j])
            new_diag.append(val)

        self.x_nodes.append(x_new)
        self.y_nodes.append(y_new)
        self._last_diag = new_diag
        self.coeffs.append(new_diag[-1])

    def evaluate_with_derivative(self, x: float):
        """Compute P(x) and exact derivative P'(x) via coupled Horner's scheme."""
        n = len(self.coeffs)
        p = self.coeffs[n - 1]
        dp = 0.0
        for k in range(n - 2, -1, -1):
            dx = x - self.x_nodes[k]
            dp = dp * dx + p
            p = p * dx + self.coeffs[k]
        return p, dp

    def evaluate(self, x):
        """Evaluate P(x) at scalar or array x in O(n) per point."""
        x_arr = np.asarray(x, dtype=float)
        n = len(self.coeffs)
        p = np.full_like(x_arr, self.coeffs[n - 1], dtype=float)
        for k in range(n - 2, -1, -1):
            p = p * (x_arr - self.x_nodes[k]) + self.coeffs[k]
        return float(p) if np.isscalar(x) else p

    def derivative(self, x: float) -> float:
        """Return exact analytical derivative P'(x)."""
        _, dp = self.evaluate_with_derivative(float(x))
        return dp


# 3. ROOT-FINDING ALGORITHMS 

def _relative_error_pct(x_new: float, x_old: float) -> float:
    if abs(x_new) > 1e-12:
        return abs((x_new - x_old) / x_new) * 100.0
    return abs(x_new - x_old) * 100.0


def find_all_brackets(f, t_start: float, t_end: float, step: float = 0.25):
    """Scan [t_start, t_end] uniformly using linspace to locate all sign-change brackets."""
    if t_end <= t_start or step <= 0:
        return []
    n_steps = max(2, int(np.ceil((t_end - t_start) / step)) + 1)
    grid = np.linspace(t_start, t_end, n_steps)
    brackets = []
    f_prev = float(f(grid[0]))

    for i in range(1, len(grid)):
        f_curr = float(f(grid[i]))
        if (i == 1 and f_prev == 0.0) or f_prev * f_curr < 0.0 or f_curr == 0.0:
            brackets.append((float(grid[i - 1]), float(grid[i])))
        f_prev = f_curr
    return brackets


def find_bracket(f, t_start: float, t_end: float, step: float = 0.25):
    """Locate the first valid sign-change bracket [a, b] within [t_start, t_end]."""
    brackets = find_all_brackets(f, t_start, t_end, step=step)
    return brackets[0] if brackets else None


def bisection(f, a: float, b: float, tol: float = 1e-6, max_iter: int = 200):
    """Bracketing Method 1: Bisection reusing fc to avoid redundant function calls."""
    t0 = time.perf_counter()
    fa, fb = float(f(a)), float(f(b))
    f_tol = 1e-10

    if abs(fa) <= f_tol:
        return {
            "method": "Bisection",
            "root": float(a),
            "iterations": 0,
            "converged": True,
            "final_ea": 0.0,
            "residual": abs(fa),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "history": [],
        }
    if abs(fb) <= f_tol:
        return {
            "method": "Bisection",
            "root": float(b),
            "iterations": 0,
            "converged": True,
            "final_ea": 0.0,
            "residual": abs(fb),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "history": [],
        }
    if fa * fb > 0:
        raise ValueError(f"Invalid bracket [{a}, {b}]: f(a)={fa:.2f}, f(b)={fb:.2f}")

    history = []
    c_old = a
    converged = False
    ea = np.inf
    c = a
    fc = fa

    for it in range(1, max_iter + 1):
        c = 0.5 * (a + b)
        fc = float(f(c))
        ea = _relative_error_pct(c, c_old) if it > 1 else np.inf
        history.append((it, c, fc, ea))

        if abs(fc) < f_tol or (it > 1 and ea < tol):
            converged = True
            break

        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
        c_old = c

    return {
        "method": "Bisection",
        "root": c,
        "iterations": len(history),
        "converged": converged,
        "final_ea": ea,
        "residual": abs(fc),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "history": history,
    }


def false_position(f, a: float, b: float, tol: float = 1e-6, max_iter: int = 200):
    """Bracketing Method 2: False Position (Regula Falsi) reusing fc."""
    t0 = time.perf_counter()
    fa, fb = float(f(a)), float(f(b))
    f_tol = 1e-10

    if abs(fa) <= f_tol:
        return {
            "method": "False Position",
            "root": float(a),
            "iterations": 0,
            "converged": True,
            "final_ea": 0.0,
            "residual": abs(fa),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "history": [],
        }
    if abs(fb) <= f_tol:
        return {
            "method": "False Position",
            "root": float(b),
            "iterations": 0,
            "converged": True,
            "final_ea": 0.0,
            "residual": abs(fb),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "history": [],
        }
    if fa * fb > 0:
        raise ValueError(f"Invalid bracket [{a}, {b}]: f(a)={fa:.2f}, f(b)={fb:.2f}")

    history = []
    c_old = a
    converged = False
    ea = np.inf
    c = a
    fc = fa

    for it in range(1, max_iter + 1):
        denom = fb - fa
        if abs(denom) < 1e-14:
            c = 0.5 * (a + b)
            fc = float(f(c))
            history.append((it, c, fc, ea))
            converged = abs(fc) < f_tol
            break

        c = b - fb * (b - a) / denom
        fc = float(f(c))
        ea = _relative_error_pct(c, c_old) if it > 1 else np.inf
        history.append((it, c, fc, ea))

        if abs(fc) < f_tol or (it > 1 and ea < tol):
            converged = True
            break

        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
        c_old = c

    return {
        "method": "False Position",
        "root": c,
        "iterations": len(history),
        "converged": converged,
        "final_ea": ea,
        "residual": abs(fc),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "history": history,
    }


def newton_raphson(
    f,
    df,
    x0: float,
    tol: float = 1e-6,
    max_iter: int = 200,
    eval_with_df=None,
):
    """Open Method: Newton-Raphson using coupled Horner evaluation (f(x), df(x))."""
    t0 = time.perf_counter()
    x = float(x0)
    history = []
    converged = False
    ea = np.inf
    status = "OK"

    if eval_with_df is not None:
        fx, dfx = eval_with_df(x)
    else:
        fx = float(f(x))
        dfx = float(df(x))

    if abs(fx) < 1e-10:
        return {
            "method": "Newton-Raphson",
            "root": x,
            "iterations": 0,
            "converged": True,
            "status": "OK",
            "final_ea": 0.0,
            "residual": abs(fx),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "history": [],
        }

    for it in range(1, max_iter + 1):
        if abs(dfx) < 1e-12:
            status = "Zero derivative encountered"
            break

        x_new = x - fx / dfx
        if not np.isfinite(x_new) or abs(x_new) > 1e6:
            status = "Diverged"
            break

        ea = _relative_error_pct(x_new, x)
        if eval_with_df is not None:
            fx_new, dfx_new = eval_with_df(x_new)
        else:
            fx_new = float(f(x_new))
            dfx_new = float(df(x_new))

        history.append((it, x_new, fx_new, ea))
        x, fx, dfx = x_new, fx_new, dfx_new

        if abs(fx_new) < 1e-10 or ea < tol:
            converged = True
            break

    return {
        "method": "Newton-Raphson",
        "root": x,
        "iterations": len(history),
        "converged": converged,
        "status": status,
        "final_ea": ea,
        "residual": abs(fx) if np.isfinite(x) else np.inf,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "history": history,
    }


def benchmark_solver(solver_fn, *args, repeats: int = 100, **kwargs):
    """Average solver runtime over repeated calls for stable micro-benchmarking."""
    res = None
    t0 = time.perf_counter()
    for _ in range(repeats):
        res = solver_fn(*args, **kwargs)
    res["elapsed_ms"] = ((time.perf_counter() - t0) * 1000.0) / repeats
    return res

# 4. EXPERIMENT 1: INTERPOLATION COMPARISON (LAGRANGE VS. NEWTON)

def run_interpolation_comparison(city: str, cfg: dict):
    pops = cfg["pops"]
    print("\n" + "=" * 92)
    print(f"EXPERIMENT 1: INTERPOLATION COMPARISON — {city.upper()} ({cfg['island']}, 1990–2024)")
    print("=" * 92)

    t_grid = np.linspace(0.0, 34.0, 1000)
    y_grid_raw = t_grid + BASE_YEAR

    newton_shifted = NewtonDividedDifference(T_DATA, pops)
    p_lag_shifted = lagrange_eval(T_DATA, pops, t_grid)
    p_new_shifted = newton_shifted.evaluate(t_grid)
    max_diff_shifted = np.max(np.abs(p_lag_shifted - p_new_shifted))

    newton_raw = NewtonDividedDifference(YEARS, pops)
    p_lag_raw = lagrange_eval(YEARS, pops, y_grid_raw)
    p_new_raw = newton_raw.evaluate(y_grid_raw)
    max_diff_raw = np.max(np.abs(p_lag_raw - p_new_raw))

    print("\n[1A] Algebraic Equivalence & Floating-Point Agreement (1,000 grid points):")
    print(f"  Max |P_Lagrange - P_Newton| (Shifted t = Year - 1990): {max_diff_shifted:.3e} persons")
    print(f"  Max |P_Lagrange - P_Newton| (Unshifted Raw Years):     {max_diff_raw:.3e} persons")

    #Fair evaluation benchmark
    _validate_nodes(T_DATA, pops)
    repeats = 100
    t0 = time.perf_counter()
    for _ in range(repeats):
        lagrange_eval(T_DATA, pops, t_grid, validate=False)
    lag_eval_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        newton_shifted.evaluate(t_grid)
    new_eval_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    print("\n[1B] Fair Evaluation Runtime over 1,000 Points (avg of 100 runs, validation excluded):")
    print(f"  Lagrange Interpolation (O(n^2)):        {lag_eval_ms:.4f} ms")
    print(f"  Newton's Divided Difference (Horner):   {new_eval_ms:.4f} ms")
    print(f"  Speedup Factor (Lagrange / Newton):     {lag_eval_ms / new_eval_ms:.2f}x")

    #Fair incremental update benchmark 
    t_sub, p_sub = T_DATA[:-1], pops[:-1]
    t_new_pt, p_new_pt = T_DATA[-1], pops[-1]
    update_runs = 2000

    t0 = time.perf_counter()
    for _ in range(update_runs):
        lagrange_eval(T_DATA, pops, 32.0, validate=False)
    lag_inc_us = (time.perf_counter() - t0) * 1e6 / update_runs

    precomputed_models = [NewtonDividedDifference(t_sub, p_sub) for _ in range(update_runs)]
    t0 = time.perf_counter()
    for mdl in precomputed_models:
        mdl.add_point(t_new_pt, p_new_pt, validate=False)
        mdl.evaluate(32.0)
    new_inc_us = (time.perf_counter() - t0) * 1e6 / update_runs

    verify_diff = abs(precomputed_models[0].evaluate(32.0) - newton_shifted.evaluate(32.0))
    print("\n[1C] Fair Incremental Update Test (Appending 2024 Census to 1990–2020 Model):")
    print(f"  Lagrange (full recomputation + eval):   {lag_inc_us:.2f} us")
    print(f"  Newton (O(n) add_point + Horner eval):  {new_inc_us:.2f} us")
    print(f"  Incremental vs. Batch difference:       {verify_diff:.3e} persons")

    models = {
        "Deg-7 Full": NewtonDividedDifference(T_DATA, pops),
        "Deg-3 Recent": NewtonDividedDifference(T_DATA[4:], pops[4:]),
        "Deg-2 Recent": NewtonDividedDifference(T_DATA[5:], pops[5:]),
        "Deg-2 Long-Term": NewtonDividedDifference(T_DATA[[0, 3, 7]], pops[[0, 3, 7]]),
    }

    print("\n[1D] Inter-Censal Estimates: Full Dataset vs. Limited Subsets (Post-2010):")
    test_yrs = np.array([2012.0, 2018.0, 2022.0])
    print(
        f"{'Year':<6} | {'Deg-7 Full (8 pts)':>18} | {'Deg-3 Recent (4 pts)':>20} | "
        f"{'Deg-2 Recent (3 pts)':>20} | {'Max Spread':>14}"
    )
    print("-" * 92)
    for yr in test_yrs:
        tv = yr - BASE_YEAR
        v7 = models["Deg-7 Full"].evaluate(tv)
        v3 = models["Deg-3 Recent"].evaluate(tv)
        v2 = models["Deg-2 Recent"].evaluate(tv)
        spread = max(v7, v3, v2) - min(v7, v3, v2)
        print(f"{int(yr):<6} | {v7:>18,.0f} | {v3:>20,.0f} | {v2:>20,.0f} | {spread:>14,.0f}")

    interp_stats = {
        "max_diff_shifted": max_diff_shifted,
        "lag_eval_ms": lag_eval_ms,
        "new_eval_ms": new_eval_ms,
        "speedup": lag_eval_ms / new_eval_ms,
        "lag_inc_us": lag_inc_us,
        "new_inc_us": new_inc_us,
    }
    return models, interp_stats

# 5. EXPERIMENT 2: ROOT-FINDING COMPARISON (NARROW + WIDE BRACKETS)

def run_root_finding_comparison(city: str, cfg: dict, models: dict):
    print("\n" + "=" * 92)
    print(f"EXPERIMENT 2: ROOT-FINDING COMPARISON — {city.upper()} ({cfg['island']})")
    print("=" * 92)

    tol = 1e-6
    deg7 = models["Deg-7 Full"]
    long_quad = models["Deg-2 Long-Term"]
    convergence_records = {}

    header = (
        f"{'Target Pop':>11} | {'Method':<14} | {'Year':>9} | "
        f"{'Iters':>5} | {'Final ea (%)':>12} | {'|f(t)|':>10} | {'Time (ms)':>9}"
    )

    #2A. Historical Thresholds 
    print("\n[2A] Historical Thresholds (Interpolation inside 2010–2024 | Deg-7 Full Model):")
    print(header)
    print("-" * len(header))

    for target in cfg["hist_targets"]:
        f = lambda t, tgt=target: deg7.evaluate(t) - tgt
        df = lambda t: deg7.derivative(t)
        eval_fdf = lambda t, tgt=target: (
            lambda p_dp: (p_dp[0] - tgt, p_dp[1])
        )(deg7.evaluate_with_derivative(t))

        brackets = find_all_brackets(f, 20.0, 34.0, step=0.25)
        if not brackets:
            print(f"{target:>11,.0f} | No crossing found in [2010, 2024]")
            continue

        a, b = brackets[0]
        x0 = 0.5 * (a + b)
        res_bis = benchmark_solver(bisection, f, a, b, tol=tol)
        res_fp = benchmark_solver(false_position, f, a, b, tol=tol)
        res_nr = benchmark_solver(newton_raphson, f, df, x0, tol=tol, eval_with_df=eval_fdf)

        for r in (res_bis, res_fp, res_nr):
            print(
                f"{target:>11,.0f} | {r['method']:<14} | {BASE_YEAR + r['root']:>9.4f} | "
                f"{r['iterations']:>5d} | {r['final_ea']:>12.3e} | "
                f"{r['residual']:>10.3e} | {r['elapsed_ms']:>9.4f}"
            )
        if len(brackets) > 1:
            extra_roots = [
                f"{BASE_YEAR + bisection(f, ba, bb, tol=tol)['root']:.4f}"
                for ba, bb in brackets[1:]
            ]
            print(f"  Note: Non-monotonic Deg-7 crosses {target:,.0f} again at: {', '.join(extra_roots)}")
        print("-" * len(header))

    #2B. Projected Thresholds 
    print("\n[2B] Projected Thresholds (> 2024 | Deg-2 Long-Term Quad: Narrow 0.25-yr Bracket):")
    print(header)
    print("-" * len(header))

    for target in cfg["future_targets"]:
        f = lambda t, tgt=target: long_quad.evaluate(t) - tgt
        df = lambda t: long_quad.derivative(t)
        eval_fdf = lambda t, tgt=target: (
            lambda p_dp: (p_dp[0] - tgt, p_dp[1])
        )(long_quad.evaluate_with_derivative(t))

        bracket = find_bracket(f, 34.0, 120.0, step=0.25)
        if bracket is None:
            print(f"{target:>11,.0f} | No crossing found in [2024, 2110]")
            continue
        a, b = bracket
        x0 = 0.5 * (a + b)

        res_bis = benchmark_solver(bisection, f, a, b, tol=tol)
        res_fp = benchmark_solver(false_position, f, a, b, tol=tol)
        res_nr = benchmark_solver(newton_raphson, f, df, x0, tol=tol, eval_with_df=eval_fdf)

        for r in (res_bis, res_fp, res_nr):
            print(
                f"{target:>11,.0f} | {r['method']:<14} | {BASE_YEAR + r['root']:>9.4f} | "
                f"{r['iterations']:>5d} | {r['final_ea']:>12.3e} | "
                f"{r['residual']:>10.3e} | {r['elapsed_ms']:>9.4f}"
            )
        print("-" * len(header))

    #Wide-Bracket Stress Test on Primary Milestone ([2024, 2040] or auto-widened)
    p_tgt = cfg["primary_target"]
    f_w = lambda t: long_quad.evaluate(t) - p_tgt
    df_w = lambda t: long_quad.derivative(t)
    eval_fdf_w = lambda t: (lambda p_dp: (p_dp[0] - p_tgt, p_dp[1]))(
        long_quad.evaluate_with_derivative(t)
    )
    wide_a, wide_b = 34.0, 50.0
    while f_w(wide_a) * f_w(wide_b) > 0 and wide_b < 140.0:
        wide_b += 10.0

    print(
        f"\n[2B-Wide] Wide-Bracket Convergence Stress Test "
        f"(Target = {p_tgt:,.0f} on [{int(BASE_YEAR + wide_a)}, {int(BASE_YEAR + wide_b)}]):"
    )
    print(header)
    print("-" * len(header))
    if f_w(wide_a) * f_w(wide_b) <= 0:
        x0_w = 0.5 * (wide_a + wide_b)
        wb_bis = benchmark_solver(bisection, f_w, wide_a, wide_b, tol=tol)
        wb_fp = benchmark_solver(false_position, f_w, wide_a, wide_b, tol=tol)
        wb_nr = benchmark_solver(newton_raphson, f_w, df_w, x0_w, tol=tol, eval_with_df=eval_fdf_w)
        convergence_records["wide_primary"] = (wb_bis, wb_fp, wb_nr)
        for r in (wb_bis, wb_fp, wb_nr):
            print(
                f"{p_tgt:>11,.0f} | {r['method']:<14} | {BASE_YEAR + r['root']:>9.4f} | "
                f"{r['iterations']:>5d} | {r['final_ea']:>12.3e} | "
                f"{r['residual']:>10.3e} | {r['elapsed_ms']:>9.4f}"
            )
        print("-" * len(header))

    #2C. Newton-Raphson Initial Guess Sensitivity (Deg-7)
    r_tgt = cfg["robust_target"]
    print(f"\n[2C] Robustness Test: Newton-Raphson Initial Guess Sensitivity (Deg-7, Target = {r_tgt:,.0f}):")
    f_r = lambda t: deg7.evaluate(t) - r_tgt
    df_r = lambda t: deg7.derivative(t)
    eval_fdf_r = lambda t: (lambda p_dp: (p_dp[0] - r_tgt, p_dp[1]))(
        deg7.evaluate_with_derivative(t)
    )
    ref_br = find_bracket(f_r, 20.0, 34.0, step=0.25)
    if ref_br is not None:
        true_year = BASE_YEAR + bisection(f_r, ref_br[0], ref_br[1], tol=tol)["root"]
        print(f"  Reference Historical Root (Bisection in [2010, 2024]): {true_year:.4f}")
        for guess_yr in [2013.0, 2020.0, 2005.0, 1995.0]:
            r_nr = newton_raphson(f_r, df_r, guess_yr - BASE_YEAR, tol=tol, eval_with_df=eval_fdf_r)
            found_yr = BASE_YEAR + r_nr["root"]
            outcome = "Matched true root" if abs(found_yr - true_year) < 1e-3 else "Jumped to spurious root!"
            if not r_nr["converged"]:
                outcome = f"Failed ({r_nr['status']})"
            print(
                f"  Initial Guess {guess_yr:.0f} -> Year {found_yr:9.4f} "
                f"(iters={r_nr['iterations']:2d}) | {outcome}"
            )

    return convergence_records

# 6. EXPERIMENT 3: SENSITIVITY & RELIABILITY ANALYSIS

def run_sensitivity_analysis(city: str, cfg: dict, models: dict):
    pops = cfg["pops"]
    print("\n" + "=" * 92)
    print(f"EXPERIMENT 3: SENSITIVITY & RELIABILITY ANALYSIS — {city.upper()} ({cfg['island']})")
    print("=" * 92)

    t_train, p_train = T_DATA[:-1], pops[:-1]
    actual_2024_pop = pops[-1]
    actual_2024_t = T_DATA[-1]

    holdout_models = {
        "Deg-6 Full (1990–2020)": NewtonDividedDifference(t_train, p_train),
        "Deg-3 Decadal (90,00,10,20)": NewtonDividedDifference(
            t_train[[0, 2, 4, 6]], p_train[[0, 2, 4, 6]]
        ),
        "Deg-2 Recent (2010–2020)": NewtonDividedDifference(t_train[4:], p_train[4:]),
        "Deg-1 Recent (2015–2020)": NewtonDividedDifference(t_train[5:], p_train[5:]),
    }

    print(f"\n[3A] Holdout Back-Test (Fit 1990–2020 -> Predict Actual 2024 Pop = {actual_2024_pop:,.0f}):")
    print(
        f"{'Model':<30} | {'Pred 2024 Pop':>13} | {'Pop Error (%)':>13} | "
        f"{'Pred Year for 2024 Pop':>24}"
    )
    print("-" * 92)

    backtest_results = {}
    for name, mdl in holdout_models.items():
        pred_pop = mdl.evaluate(actual_2024_t)
        rel_err_pct = ((pred_pop - actual_2024_pop) / actual_2024_pop) * 100.0

        f_bt = lambda t, m=mdl: m.evaluate(t) - actual_2024_pop
        bracket = find_bracket(f_bt, 30.0, 55.0, step=0.1)
        if bracket is not None:
            r = bisection(f_bt, bracket[0], bracket[1], tol=1e-6)
            pred_yr_str = f"{BASE_YEAR + r['root']:.2f} ({(r['root'] - actual_2024_t):+.2f} yr)"
        else:
            pred_yr_str = "No crossing (turnaround)"

        backtest_results[name] = (pred_pop, rel_err_pct)
        print(f"{name:<30} | {pred_pop:>13,.0f} | {rel_err_pct:>+12.2f}% | {pred_yr_str:>24}")

    #3B. Multi-Model Threshold Sweep 
    print("\n[3B] Multi-Model Threshold Sweep (Predicted Crossing Year):")
    col_names = list(models.keys())
    col_w = 18
    header_3b = f"{'Target Pop':>11} | " + " | ".join(f"{c:>{col_w}}" for c in col_names)
    print(header_3b)
    print("-" * len(header_3b))

    for tgt in cfg["sweep_thresholds"]:
        row_cells = []
        scan_start = 20.0 if tgt < actual_2024_pop else 34.0
        for name in col_names:
            mdl = models[name]
            f_sw = lambda t, m=mdl, target=tgt: m.evaluate(t) - target
            br = find_bracket(f_sw, scan_start, 90.0, step=0.25)
            if br is not None:
                r = bisection(f_sw, br[0], br[1], tol=1e-6)
                row_cells.append(f"{BASE_YEAR + r['root']:>{col_w}.2f}")
            else:
                row_cells.append(f"{'No Crossing':>{col_w}}")
        print(f"{tgt:>11,.0f} | " + " | ".join(row_cells))

    #3C. Data Perturbation Test (±2% Error on 2024 Census Count)
    p_tgt = cfg["primary_target"]
    print(
        f"\n[3C] Data Perturbation Test (Varying 2024 Census by -2% to +2% -> "
        f"Target {p_tgt:,.0f}, Deg-2 Long-Term):"
    )
    perturb_pcts = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    base_quad = models["Deg-2 Long-Term"]
    br_base = find_bracket(lambda t: base_quad.evaluate(t) - p_tgt, 34.0, 140.0, step=0.25)
    if br_base is None:
        raise RuntimeError(f"Baseline {p_tgt:,.0f} crossing bracket not found for {city}.")
    base_year = BASE_YEAR + bisection(
        lambda t: base_quad.evaluate(t) - p_tgt, br_base[0], br_base[1], tol=1e-6
    )["root"]

    shifts_months = []
    print(f"{'2024 Perturb':>12} | {'Perturbed 2024 Pop':>18} | {'Pred Year':>14} | {'Shift (Months)':>14}")
    print("-" * 68)
    for pct in perturb_pcts:
        p_mod = pops[[0, 3, 7]].copy()
        p_mod[-1] = p_mod[-1] * (1.0 + pct / 100.0)
        mdl_p = NewtonDividedDifference(T_DATA[[0, 3, 7]], p_mod)
        f_p = lambda t, m=mdl_p: m.evaluate(t) - p_tgt
        br = find_bracket(f_p, 30.0, 140.0, step=0.25)
        if br is not None:
            yr_p = BASE_YEAR + bisection(f_p, br[0], br[1], tol=1e-6)["root"]
            shift_mo = (yr_p - base_year) * 12.0
            shifts_months.append(shift_mo)
            print(f"{pct:>+11.1f}% | {p_mod[-1]:>18,.0f} | {yr_p:>14.3f} | {shift_mo:>+14.2f}")
        else:
            shifts_months.append(np.nan)
            print(f"{pct:>+11.1f}% | {p_mod[-1]:>18,.0f} | {'No Crossing':>14} | {'N/A':>14}")

    return backtest_results, perturb_pcts, np.array(shifts_months)

# 7. CROSS-ISLAND SUMMARY & 300-DPI COMPARATIVE VISUALIZATIONS

def print_cross_island_summary(all_interp, all_conv, all_backtest):
    print("\n" + "=" * 92)
    print("CONSOLIDATED TRI-ISLAND SUMMARY (LUZON vs. VISAYAS vs. MINDANAO)")
    print("=" * 92)
    print(
        f"{'City (Island)':<26} | {'2024 Pop':>10} | {'Milestone':>10} | "
        f"{'Pred Year':>9} | {'Bis/FP/NR Iters':>15} | {'Deg-6 2024 Err':>14}"
    )
    print("-" * 92)
    for city, cfg in CITIES.items():
        wb_bis, wb_fp, wb_nr = all_conv[city]["wide_primary"]
        pred_yr = BASE_YEAR + wb_nr["root"]
        iters_str = f"{wb_bis['iterations']:>2d} / {wb_fp['iterations']:>2d} / {wb_nr['iterations']:>2d}"
        deg6_err = all_backtest[city]["Deg-6 Full (1990–2020)"][1]
        label = f"{city} ({cfg['island']})"
        print(
            f"{label:<26} | {cfg['pops'][-1]:>10,.0f} | {cfg['primary_target']:>10,.0f} | "
            f"{pred_yr:>9.2f} | {iters_str:>15} | {deg6_err:>+13.2f}%"
        )


def generate_plots(all_models, all_conv, all_backtest, perturb_pcts, all_shifts):
    plt.style.use("seaborn-v0_8-whitegrid")

    # --- Figure 1: 3-Panel Tri-Island Interpolation & Extrapolation Stability ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    t_plot = np.linspace(0.0, 44.0, 500)
    yr_plot = BASE_YEAR + t_plot
    styles = {
        "Deg-7 Full": ("#d62728", "--", 1.8),
        "Deg-3 Recent": ("#1f77b4", "-", 2.1),
        "Deg-2 Long-Term": ("#2ca02c", "-.", 2.2),
    }

    for ax, (city, cfg) in zip(axes, CITIES.items()):
        pops = cfg["pops"]
        for m_name, (col, ls, lw) in styles.items():
            mdl = all_models[city][m_name]
            mask = t_plot >= min(mdl.x_nodes)
            ax.plot(
                yr_plot[mask],
                mdl.evaluate(t_plot[mask]) / 1e6,
                label=m_name,
                color=col,
                linestyle=ls,
                linewidth=lw,
            )
        ax.scatter(YEARS, pops / 1e6, color="black", s=40, zorder=5, label="PSA Census")
        tgt_m = cfg["primary_target"] / 1e6
        ax.axhline(tgt_m, color="dimgray", linestyle=":", linewidth=1.2, label=f"Target ({tgt_m:.2f}M)")
        ax.axvline(2024, color="black", linestyle=":", alpha=0.5, linewidth=1.0)
        ax.set_xlim(1989, 2034)
        ax.set_ylim((np.min(pops) * 0.90) / 1e6, (cfg["primary_target"] * 1.12) / 1e6)
        ax.set_title(f"{city} ({cfg['island']})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Year")
        if ax is axes[0]:
            ax.set_ylabel("Population (Millions)")
        ax.legend(fontsize=8, loc="upper left", frameon=True)

    fig.suptitle(
        "Tri-Island Population Interpolation Models: Historical Fit vs. Extrapolation Stability",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("tricity_fig1_interpolation_models.png", dpi=300)
    plt.close()

    # --- Figure 2: 3-Panel Root-Finding Convergence (Wide Bracket Stress Test) ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    m_colors = {"Bisection": "#1f77b4", "False Position": "#ff7f0e", "Newton-Raphson": "#2ca02c"}
    m_markers = {"Bisection": "o", "False Position": "s", "Newton-Raphson": "^"}

    for ax, (city, cfg) in zip(axes, CITIES.items()):
        for res in all_conv[city]["wide_primary"]:
            iters = [row[0] for row in res["history"] if np.isfinite(row[3]) and row[3] > 0]
            errs = [row[3] for row in res["history"] if np.isfinite(row[3]) and row[3] > 0]
            if iters:
                ax.semilogy(
                    iters,
                    errs,
                    label=f"{res['method']} ({res['iterations']} iters)",
                    color=m_colors[res["method"]],
                    marker=m_markers[res["method"]],
                    markersize=4.2,
                    linewidth=1.8,
                )
        ax.axhline(1e-6, color="red", linestyle="--", linewidth=1.0, label="Tolerance ($10^{-6}\\%$)")
        ax.set_title(
            f"{city} ({cfg['island']})\nTarget: {cfg['primary_target']/1e6:.2f}M",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Iteration Number")
        if ax is axes[0]:
            ax.set_ylabel("Approximate Relative Error $\\epsilon_a$ (%)")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Root-Finding Convergence Comparison (Wide Bracket: Bisection, False Position, Newton-Raphson)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("tricity_fig2_rootfinding_convergence.png", dpi=300)
    plt.close()

    # --- Figure 3: Cross-Island Holdout Error (Log Scale) & ±2% Perturbation Shifts ---
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 5.0))

    model_keys = [
        "Deg-6 Full (1990–2020)",
        "Deg-3 Decadal (90,00,10,20)",
        "Deg-2 Recent (2010–2020)",
        "Deg-1 Recent (2015–2020)",
    ]
    short_labels = ["Deg-6\nFull", "Deg-3\nDecadal", "Deg-2\nRecent", "Deg-1\nRecent"]
    x_idx = np.arange(len(model_keys))
    width = 0.25

    for idx, (city, cfg) in enumerate(CITIES.items()):
        abs_errs = [abs(all_backtest[city][k][1]) for k in model_keys]
        ax_left.bar(
            x_idx + (idx - 1) * width,
            abs_errs,
            width=width,
            label=f"{city} ({cfg['island']})",
            color=cfg["color"],
            alpha=0.88,
        )
    ax_left.set_yscale("log")
    ax_left.set_xticks(x_idx)
    ax_left.set_xticklabels(short_labels, fontsize=9)
    ax_left.set_ylabel("Absolute 2024 Holdout Error (%, Log Scale)")
    ax_left.set_title("Holdout Validation Error (1990–2020 Predicting 2024)", fontsize=10.5, fontweight="bold")
    ax_left.legend(fontsize=8.5)

    for city, cfg in CITIES.items():
        shifts = all_shifts[city]
        valid = np.isfinite(shifts)
        ax_right.plot(
            perturb_pcts[valid],
            shifts[valid],
            color=cfg["color"],
            marker="o",
            linewidth=2.0,
            label=f"{city} ({cfg['primary_target']/1e6:.2f}M)",
        )
    ax_right.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax_right.axvline(0, color="gray", linestyle="--", linewidth=1.0)
    ax_right.set_title("Perturbation Sensitivity (±2% 2024 Census Shift)", fontsize=10.5, fontweight="bold")
    ax_right.set_xlabel("2024 Census Data Perturbation (%)")
    ax_right.set_ylabel("Shift in Predicted Milestone Crossing (Months)")
    ax_right.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("tricity_fig3_sensitivity_analysis.png", dpi=300)
    plt.close()

    print(
        "\nSaved figures: tricity_fig1_interpolation_models.png, "
        "tricity_fig2_rootfinding_convergence.png, tricity_fig3_sensitivity_analysis.png"
    )


# 8. MAIN EXECUTION
if __name__ == "__main__":
    export_consolidated_census()

    all_models = {}
    all_interp = {}
    all_conv = {}
    all_backtest = {}
    all_shifts = {}
    perturb_pcts_ref = None

    for city_name, city_cfg in CITIES.items():
        models, interp_stats = run_interpolation_comparison(city_name, city_cfg)
        conv_records = run_root_finding_comparison(city_name, city_cfg, models)
        bt_results, perturb_pcts, shifts = run_sensitivity_analysis(city_name, city_cfg, models)

        all_models[city_name] = models
        all_interp[city_name] = interp_stats
        all_conv[city_name] = conv_records
        all_backtest[city_name] = bt_results
        all_shifts[city_name] = shifts
        perturb_pcts_ref = perturb_pcts

    print_cross_island_summary(all_interp, all_conv, all_backtest)
    generate_plots(all_models, all_conv, all_backtest, perturb_pcts_ref, all_shifts)
