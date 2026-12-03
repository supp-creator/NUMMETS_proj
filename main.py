"""
Comparative Numerical Modeling of Urban Population Growth and Threshold Prediction
Dataset: Philippine Statistics Authority (PSA) Census Data for the City of Manila (1990–2024)

  1. Interpolation Comparison: Lagrange vs. Newton's Divided Difference (full vs. limited subsets,
     floating-point conditioning, evaluation runtime, and O(n) incremental updates with duplicate-node validation)
  2. Root-Finding Comparison: Bisection, False Position, and Newton-Raphson (coupled Horner evaluation,
     reused f(x), endpoint exact-root checks, multi-root scan, convergence rate, and initial-guess sensitivity)
  3. Sensitivity Analysis: Holdout validation (1990–2020 -> 2024), multi-threshold sweep,
     polynomial degree comparison, and +/-2% census perturbation impact (safe NaN & negative-bar plotting)
  4. Concrete Study Scope: City of Manila, Metro Manila (PSA 1990–2024 census records)
"""

import time
import numpy as np
import matplotlib

matplotlib.use("Agg")  #PNG export
import matplotlib.pyplot as plt


#1. OFFICIAL PSA CENSUS DATASET: CITY OF MANILA, METRO MANILA (1990–2024)

YEARS = np.array([1990, 1995, 2000, 2007, 2010, 2015, 2020, 2024], dtype=float)
POPS = np.array(
    [1601234, 1654761, 1581082, 1660714, 1652171, 1780148, 1846513, 1902590],
    dtype=float,
)
BASE_YEAR = 1990.0
T_DATA = YEARS - BASE_YEAR  # Shifted time t = Year - 1990 for numerical conditioning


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
                raise ValueError(
                    f"Duplicate interpolation node detected at x={x_nodes[i]}."
                )


#2. INTERPOLATION METHODS

def lagrange_eval(x_nodes: np.ndarray, y_nodes: np.ndarray, x):
    """Evaluate Lagrange interpolating polynomial at scalar or array x in O(n^2)."""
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

    def add_point(self, x_new: float, y_new: float):
        """Append a new census observation in O(n) operations."""
        x_new = float(x_new)
        y_new = float(y_new)
        for xi in self.x_nodes:
            if abs(x_new - xi) < 1e-12:
                raise ValueError(f"Duplicate node x_new={x_new} already exists.")

        m = len(self.x_nodes)
        new_diag = [y_new]
        for j in range(1, m + 1):
            val = (new_diag[j - 1] - self._last_diag[j - 1]) / (
                x_new - self.x_nodes[m - j]
            )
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


#3. ROOT-FINDING ALGORITHMS 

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
    """Bracketing Method 1: Bisection with endpoint root check and relative error (%) criterion."""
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

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": "Bisection",
        "root": c,
        "iterations": len(history),
        "converged": converged,
        "final_ea": ea,
        "residual": abs(f(c)),
        "elapsed_ms": elapsed_ms,
        "history": history,
    }


def false_position(f, a: float, b: float, tol: float = 1e-6, max_iter: int = 200):
    """Bracketing Method 2: False Position (Regula Falsi) with exact endpoint and zero-denom guards."""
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

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": "False Position",
        "root": c,
        "iterations": len(history),
        "converged": converged,
        "final_ea": ea,
        "residual": abs(f(c)),
        "elapsed_ms": elapsed_ms,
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
    """
    Open Method: Newton-Raphson using exact analytical derivative df (or coupled
    eval_with_df(x) -> (f(x), df(x)) to avoid redundant Horner passes).
    """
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
        x = x_new
        fx = fx_new
        dfx = dfx_new

        if abs(fx_new) < 1e-10 or ea < tol:
            converged = True
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": "Newton-Raphson",
        "root": x,
        "iterations": len(history),
        "converged": converged,
        "status": status,
        "final_ea": ea,
        "residual": abs(fx) if np.isfinite(x) else np.inf,
        "elapsed_ms": elapsed_ms,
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


#4. EXPERIMENT 1: INTERPOLATION COMPARISON (LAGRANGE VS. NEWTON)

def run_interpolation_comparison():
    print("=" * 88)
    print("EXPERIMENT 1: LAGRANGE VS. NEWTON'S DIVIDED DIFFERENCE (CITY OF MANILA, 1990–2024)")
    print("=" * 88)

    t_grid = np.linspace(0.0, 34.0, 1000)
    y_grid_raw = t_grid + BASE_YEAR

    newton_shifted = NewtonDividedDifference(T_DATA, POPS)
    p_lag_shifted = lagrange_eval(T_DATA, POPS, t_grid)
    p_new_shifted = newton_shifted.evaluate(t_grid)
    max_diff_shifted = np.max(np.abs(p_lag_shifted - p_new_shifted))

    newton_raw = NewtonDividedDifference(YEARS, POPS)
    p_lag_raw = lagrange_eval(YEARS, POPS, y_grid_raw)
    p_new_raw = newton_raw.evaluate(y_grid_raw)
    max_diff_raw = np.max(np.abs(p_lag_raw - p_new_raw))

    print("\n[1A] Algebraic Equivalence & Floating-Point Conditioning (1,000 grid points):")
    print(f"  Max |P_Lagrange - P_Newton| (Shifted t = Year - 1990): {max_diff_shifted:.3e} persons")
    print(f"  Max |P_Lagrange - P_Newton| (Unshifted Raw Years):     {max_diff_raw:.3e} persons")

    repeats = 100
    t0 = time.perf_counter()
    for _ in range(repeats):
        lagrange_eval(T_DATA, POPS, t_grid)
    lag_eval_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        newton_shifted.evaluate(t_grid)
    new_eval_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    print("\n[1B] Evaluation Runtime over 1,000 Points (avg of 100 runs):")
    print(f"  Lagrange Interpolation (O(n^2)):        {lag_eval_ms:.4f} ms")
    print(f"  Newton's Divided Difference (Horner):   {new_eval_ms:.4f} ms")
    print(f"  Speedup Factor (Lagrange / Newton):     {lag_eval_ms / new_eval_ms:.2f}x")

    t_sub, p_sub = T_DATA[:-1], POPS[:-1]
    t_new_pt, p_new_pt = T_DATA[-1], POPS[-1]
    update_runs = 2000

    t0 = time.perf_counter()
    for _ in range(update_runs):
        lagrange_eval(T_DATA, POPS, 32.0)
    lag_inc_us = (time.perf_counter() - t0) * 1e6 / update_runs

    precomputed_models = [NewtonDividedDifference(t_sub, p_sub) for _ in range(update_runs)]
    t0 = time.perf_counter()
    for mdl in precomputed_models:
        mdl.add_point(t_new_pt, p_new_pt)
        mdl.evaluate(32.0)
    new_inc_us = (time.perf_counter() - t0) * 1e6 / update_runs

    verify_diff = abs(precomputed_models[0].evaluate(32.0) - newton_shifted.evaluate(32.0))
    print("\n[1C] Incremental Update Test (Appending 2024 Census to 1990–2020 Model):")
    print(f"  Lagrange (full recomputation + eval):   {lag_inc_us:.2f} us")
    print(f"  Newton (O(n) add_point + Horner eval):  {new_inc_us:.2f} us")
    print(f"  Incremental vs. Batch difference:       {verify_diff:.3e} persons")

    models = {
        "Deg-7 Full (1990–2024)": NewtonDividedDifference(T_DATA, POPS),
        "Deg-3 Recent Cubic (2010–2024)": NewtonDividedDifference(T_DATA[4:], POPS[4:]),
        "Deg-2 Recent Quad (2015–2024)": NewtonDividedDifference(T_DATA[5:], POPS[5:]),
        "Deg-2 Long-Term Quad (1990,2007,2024)": NewtonDividedDifference(
            T_DATA[[0, 3, 7]], POPS[[0, 3, 7]]
        ),
    }

    print("\n[1D] Inter-Censal Estimates: Full Dataset vs. Limited Subsets (Post-2010):")
    test_yrs = np.array([2012.0, 2018.0, 2022.0])
    print(
        f"{'Year':<6} | {'Deg-7 Full (8 pts)':>18} | {'Deg-3 Recent (4 pts)':>20} | "
        f"{'Deg-2 Recent (3 pts)':>20} | {'Max Spread':>14}"
    )
    print("-" * 88)
    for yr in test_yrs:
        tv = yr - BASE_YEAR
        v7 = models["Deg-7 Full (1990–2024)"].evaluate(tv)
        v3 = models["Deg-3 Recent Cubic (2010–2024)"].evaluate(tv)
        v2 = models["Deg-2 Recent Quad (2015–2024)"].evaluate(tv)
        spread = max(v7, v3, v2) - min(v7, v3, v2)
        print(f"{int(yr):<6} | {v7:>18,.0f} | {v3:>20,.0f} | {v2:>20,.0f} | {spread:>14,.0f}")

    return models


# 5. EXPERIMENT 2: ROOT-FINDING COMPARISON (BISECTION, FALSE POSITION, NEWTON-RAPHSON)

def run_root_finding_comparison(models: dict):
    print("\n" + "=" * 88)
    print("EXPERIMENT 2: ROOT-FINDING COMPARISON (BISECTION, FALSE POSITION, NEWTON-RAPHSON)")
    print("=" * 88)

    tol = 1e-6
    deg7 = models["Deg-7 Full (1990–2024)"]
    cubic = models["Deg-3 Recent Cubic (2010–2024)"]
    convergence_records = {}

    print("\n[2A] Historical Thresholds (Interpolation inside 2010–2024 | Deg-7 Full Model):")
    header = (
        f"{'Target Pop':>11} | {'Method':<14} | {'Year':>9} | "
        f"{'Iters':>5} | {'Final ea (%)':>12} | {'|f(t)|':>10} | {'Time (ms)':>9}"
    )
    print(header)
    print("-" * len(header))

    for target in [1700000.0, 1750000.0, 1850000.0]:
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

        if target == 1850000.0:
            convergence_records["interp_1850k"] = (res_bis, res_fp, res_nr)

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

    print("\n[2B] Projected Thresholds (Extrapolation > 2024 | Deg-3 Recent Cubic Model):")
    print(header)
    print("-" * len(header))

    for target in [1950000.0, 2000000.0, 2100000.0]:
        f = lambda t, tgt=target: cubic.evaluate(t) - tgt
        df = lambda t: cubic.derivative(t)
        eval_fdf = lambda t, tgt=target: (
            lambda p_dp: (p_dp[0] - tgt, p_dp[1])
        )(cubic.evaluate_with_derivative(t))

        bracket = find_bracket(f, 34.0, 60.0, step=0.25)
        if bracket is None:
            print(f"{target:>11,.0f} | No crossing found in [2024, 2050]")
            continue
        a, b = bracket
        x0 = 0.5 * (a + b)

        res_bis = benchmark_solver(bisection, f, a, b, tol=tol)
        res_fp = benchmark_solver(false_position, f, a, b, tol=tol)
        res_nr = benchmark_solver(newton_raphson, f, df, x0, tol=tol, eval_with_df=eval_fdf)

        if target == 2000000.0:
            convergence_records["extrap_2000k"] = (res_bis, res_fp, res_nr)

        for r in (res_bis, res_fp, res_nr):
            print(
                f"{target:>11,.0f} | {r['method']:<14} | {BASE_YEAR + r['root']:>9.4f} | "
                f"{r['iterations']:>5d} | {r['final_ea']:>12.3e} | "
                f"{r['residual']:>10.3e} | {r['elapsed_ms']:>9.4f}"
            )
        print("-" * len(header))

    print("\n[2C] Robustness Test: Newton-Raphson Initial Guess Sensitivity (Deg-7, Target = 1,750,000):")
    f1750 = lambda t: deg7.evaluate(t) - 1750000.0
    df1750 = lambda t: deg7.derivative(t)
    eval_fdf1750 = lambda t: (lambda p_dp: (p_dp[0] - 1750000.0, p_dp[1]))(
        deg7.evaluate_with_derivative(t)
    )
    true_bis = bisection(f1750, 20.0, 25.0, tol=tol)
    true_year = BASE_YEAR + true_bis["root"]
    print(f"  Reference Historical Root (Bisection on [2010, 2015]): {true_year:.4f}")

    for guess_yr in [2013.0, 2020.0, 2005.0, 1995.0]:
        r_nr = newton_raphson(f1750, df1750, guess_yr - BASE_YEAR, tol=tol, eval_with_df=eval_fdf1750)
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

def run_sensitivity_analysis(models: dict):
    print("\n" + "=" * 88)
    print("EXPERIMENT 3: SENSITIVITY & RELIABILITY ANALYSIS")
    print("=" * 88)

    t_train, p_train = T_DATA[:-1], POPS[:-1]
    actual_2024_pop = POPS[-1]
    actual_2024_t = T_DATA[-1]

    holdout_models = {
        "Deg-6 Full (1990–2020)": NewtonDividedDifference(t_train, p_train),
        "Deg-3 Decadal (1990,2000,2010,2020)": NewtonDividedDifference(
            t_train[[0, 2, 4, 6]], p_train[[0, 2, 4, 6]]
        ),
        "Deg-2 Recent (2010,2015,2020)": NewtonDividedDifference(t_train[4:], p_train[4:]),
        "Deg-1 Recent (2015,2020)": NewtonDividedDifference(t_train[5:], p_train[5:]),
    }

    print(f"\n[3A] Holdout Back-Test (Fit 1990–2020 -> Predict Actual 2024 Pop = {actual_2024_pop:,.0f}):")
    print(
        f"{'Model':<36} | {'Pred 2024 Pop':>13} | {'Pop Error (%)':>13} | "
        f"{'Pred Year for 1,902,590':>23}"
    )
    print("-" * 94)

    backtest_results = {}
    for name, mdl in holdout_models.items():
        pred_pop = mdl.evaluate(actual_2024_t)
        rel_err_pct = ((pred_pop - actual_2024_pop) / actual_2024_pop) * 100.0

        f_bt = lambda t, m=mdl: m.evaluate(t) - actual_2024_pop
        bracket = find_bracket(f_bt, 30.0, 50.0, step=0.1)
        if bracket is not None:
            r = bisection(f_bt, bracket[0], bracket[1], tol=1e-6)
            pred_yr_str = f"{BASE_YEAR + r['root']:.2f} ({(r['root'] - actual_2024_t):+.2f} yr)"
        else:
            pred_yr_str = "No crossing (turnaround)"

        backtest_results[name] = (pred_pop, rel_err_pct)
        print(f"{name:<36} | {pred_pop:>13,.0f} | {rel_err_pct:>+12.2f}% | {pred_yr_str:>23}")

    print("\n[3B] Multi-Model Threshold Sweep (Predicted Crossing Year):")
    thresholds = [1850000.0, 1950000.0, 2000000.0, 2050000.0, 2100000.0]
    col_names = list(models.keys())
    print(f"{'Target Pop':>11} | " + " | ".join(f"{c[:22]:>22}" for c in col_names))
    print("-" * (14 + 25 * len(col_names)))

    for tgt in thresholds:
        row_cells = []
        scan_start = 20.0 if tgt < actual_2024_pop else 34.0
        for name in col_names:
            mdl = models[name]
            f_sw = lambda t, m=mdl, target=tgt: m.evaluate(t) - target
            br = find_bracket(f_sw, scan_start, 70.0, step=0.25)
            if br is not None:
                r = bisection(f_sw, br[0], br[1], tol=1e-6)
                row_cells.append(f"{BASE_YEAR + r['root']:>22.2f}")
            else:
                row_cells.append(f"{'Diverges / No Root':>22}")
        print(f"{tgt:>11,.0f} | " + " | ".join(row_cells))

    print("\n[3C] Data Perturbation Test (Varying 2024 Census Count by -2% to +2%):")
    print("     Evaluating predicted crossing year for 2,000,000 (Deg-2 Long-Term Quad 1990,2007,2024):")
    perturb_pcts = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    base_quad = models["Deg-2 Long-Term Quad (1990,2007,2024)"]
    br_base = find_bracket(lambda t: base_quad.evaluate(t) - 2000000.0, 34.0, 120.0, step=0.25)
    if br_base is None:
        raise RuntimeError("Baseline 2.0M crossing bracket not found in [2024, 2110].")
    base_year_2m = BASE_YEAR + bisection(
        lambda t: base_quad.evaluate(t) - 2000000.0, br_base[0], br_base[1], tol=1e-6
    )["root"]

    shifts_months = []
    print(f"{'2024 Perturb':>12} | {'Perturbed 2024 Pop':>18} | {'Pred Year (2.0M)':>16} | {'Shift (Months)':>14}")
    print("-" * 70)
    for pct in perturb_pcts:
        p_mod = POPS[[0, 3, 7]].copy()
        p_mod[-1] = p_mod[-1] * (1.0 + pct / 100.0)
        mdl_p = NewtonDividedDifference(T_DATA[[0, 3, 7]], p_mod)
        f_p = lambda t, m=mdl_p: m.evaluate(t) - 2000000.0
        br = find_bracket(f_p, 30.0, 120.0, step=0.25)
        if br is not None:
            yr_p = BASE_YEAR + bisection(f_p, br[0], br[1], tol=1e-6)["root"]
            shift_mo = (yr_p - base_year_2m) * 12.0
            shifts_months.append(shift_mo)
            print(f"{pct:>+11.1f}% | {p_mod[-1]:>18,.0f} | {yr_p:>16.3f} | {shift_mo:>+14.2f}")
        else:
            shifts_months.append(np.nan)
            print(f"{pct:>+11.1f}% | {p_mod[-1]:>18,.0f} | {'No Crossing':>16} | {'N/A':>14}")
    return backtest_results, perturb_pcts, np.array(shifts_months)


# 7. VISUALIZATION MODULE (HIGH-DPI PAPER FIGURES)

def generate_plots(models, convergence_records, backtest_results, perturb_pcts, shifts_months):
    plt.style.use("seaborn-v0_8-whitegrid")

    # Figure 1: Interpolation & Extrapolation Model Comparison 
    fig, ax = plt.subplots(figsize=(10, 6))
    t_plot = np.linspace(0.0, 44.0, 500)
    yr_plot = BASE_YEAR + t_plot

    styles = {
        "Deg-7 Full (1990–2024)": ("#d62728", "--", 2.0),
        "Deg-3 Recent Cubic (2010–2024)": ("#1f77b4", "-", 2.5),
        "Deg-2 Recent Quad (2015–2024)": ("#2ca02c", "-.", 2.2),
        "Deg-2 Long-Term Quad (1990,2007,2024)": ("#ff7f0e", ":", 2.2),
    }

    for name, mdl in models.items():
        color, ls, lw = styles[name]
        t_min_plot = min(mdl.x_nodes)
        mask = t_plot >= t_min_plot
        y_vals = mdl.evaluate(t_plot[mask]) / 1e6
        ax.plot(yr_plot[mask], y_vals, label=name, color=color, linestyle=ls, linewidth=lw)

    ax.scatter(YEARS, POPS / 1e6, color="black", s=55, zorder=5, label="PSA Official Census (Manila)")

    for tgt in [1.95, 2.00, 2.10]:
        ax.axhline(tgt, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.text(1990.5, tgt + 0.015, f"Threshold: {tgt:.2f}M", fontsize=8.5, color="dimgray")

    ax.axvline(2024, color="black", linestyle=":", linewidth=1.1, alpha=0.6)
    ax.text(2024.3, 1.54, "Extrapolation Region\n(Post-2024)", fontsize=8.5, color="black")

    ax.set_title("City of Manila Population Models: Historical Fit vs. Extrapolation Stability", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Population (Millions)")
    ax.set_xlim(1989, 2034)
    ax.set_ylim(1.48, 2.25)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig("manila_fig1_interpolation_models.png", dpi=300)
    plt.close()

    #Figure 2: Root-Finding Convergence Comparison (Semilog) 
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panel_specs = [
        ("interp_1850k", "Interpolation Root (Target = 1.85M | Deg-7 Model)", axes[0]),
        ("extrap_2000k", "Extrapolation Root (Target = 2.00M | Deg-3 Cubic Model)", axes[1]),
    ]

    method_colors = {
        "Bisection": "#1f77b4",
        "False Position": "#ff7f0e",
        "Newton-Raphson": "#2ca02c",
    }
    method_markers = {
        "Bisection": "o",
        "False Position": "s",
        "Newton-Raphson": "^",
    }

    for key, title, ax in panel_specs:
        if key not in convergence_records:
            continue
        for res in convergence_records[key]:
            iters = [row[0] for row in res["history"] if np.isfinite(row[3]) and row[3] > 0]
            errors = [row[3] for row in res["history"] if np.isfinite(row[3]) and row[3] > 0]
            if iters:
                ax.semilogy(
                    iters,
                    errors,
                    label=f"{res['method']} ({res['iterations']} iters)",
                    color=method_colors[res["method"]],
                    marker=method_markers[res["method"]],
                    markersize=4.5,
                    linewidth=1.8,
                )
        ax.axhline(1e-6, color="red", linestyle="--", linewidth=1.0, label="Tolerance ($10^{-6}\\%$)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Iteration Number")
        ax.set_ylabel("Approximate Relative Error $\\epsilon_a$ (%)")
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("manila_fig2_rootfinding_convergence.png", dpi=300)
    plt.close()

    #Figure 3: Sensitivity Analysis (Holdout Back-Test & Perturbation)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax_left = axes[0]
    bt_names = [k.replace(" (", "\n(") for k in backtest_results.keys()]
    bt_preds = [v[0] / 1e6 for v in backtest_results.values()]
    bars = ax_left.bar(bt_names, bt_preds, color=["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"], alpha=0.85)
    ax_left.axhline(0.0, color="gray", linewidth=0.9)
    ax_left.axhline(POPS[-1] / 1e6, color="black", linestyle="--", linewidth=1.5, label="Actual 2024 PSA (1.903M)")

    y_min = min(0.0, min(bt_preds) - 0.35)
    y_max = max(max(bt_preds), POPS[-1] / 1e6) * 1.18
    for bar, val in zip(bars, bt_preds):
        if val >= 0:
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.04,
                f"{val:.3f}M",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        else:
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                val - 0.05,
                f"{val:.3f}M",
                ha="center",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="#b91c1c",
            )
    ax_left.set_title("Holdout Validation: 1990–2020 Models Predicting 2024", fontsize=10.5, fontweight="bold")
    ax_left.set_ylabel("Predicted 2024 Population (Millions)")
    ax_left.set_ylim(y_min, y_max)
    ax_left.legend(fontsize=8.5)

    ax_right = axes[1]
    valid_mask = np.isfinite(shifts_months)
    ax_right.plot(
        perturb_pcts[valid_mask],
        shifts_months[valid_mask],
        color="#1f77b4",
        marker="o",
        linewidth=2.2,
    )
    ax_right.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax_right.axvline(0, color="gray", linestyle="--", linewidth=1.0)
    ax_right.set_title("Perturbation Sensitivity (2.0M Crossing Time Shift)", fontsize=10.5, fontweight="bold")
    ax_right.set_xlabel("2024 Census Data Perturbation (%)")
    ax_right.set_ylabel("Shift in Predicted Crossing Time (Months)")

    plt.tight_layout()
    plt.savefig("manila_fig3_sensitivity_analysis.png", dpi=300)
    plt.close()

    print(
        "\nSaved figures: manila_fig1_interpolation_models.png, "
        "manila_fig2_rootfinding_convergence.png, manila_fig3_sensitivity_analysis.png"
    )

# 8. MAIN EXECUTION

if __name__ == "__main__":
    models = run_interpolation_comparison()
    convergence_records = run_root_finding_comparison(models)
    backtest_results, perturb_pcts, shifts_months = run_sensitivity_analysis(models)
    generate_plots(models, convergence_records, backtest_results, perturb_pcts, shifts_months)
