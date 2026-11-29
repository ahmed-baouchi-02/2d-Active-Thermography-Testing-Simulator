import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt


def _geom_sum(h0, r, n):
    """Sum of n geometric steps starting at h0 with growth ratio r."""
    if n <= 0:
        return 0.0
    if np.isclose(r, 1.0, atol=1e-12):
        return h0 * n
    return h0 * (r**n - 1.0) / (r - 1.0)


def _solve_ratio_dynamic(length_fn, target_L):
    """
    Safely solves length_fn(r) = target_L for r > 0 by dynamically bracketing
    around r = 1.0 (handles r > 1 expansion, 0 < r < 1 contraction, and r = 1).
    """
    f = lambda r: length_fn(r) - target_L
    f1 = f(1.0)
    if np.isclose(f1, 0.0, atol=1e-12):
        return 1.0

    if f1 < 0.0:
        # Need r > 1 (steps expand away from fine boundary)
        r_low = 1.0 + 1e-12
        r_high = 2.0
        while f(r_high) < 0.0:
            r_high *= 2.0
            if r_high > 1e8:
                return 1.0
    else:
        # Need 0 < r < 1 (steps contract away from coarse boundary)
        r_high = 1.0 - 1e-12
        r_low = 0.5
        while f(r_low) > 0.0:
            r_low *= 0.5
            if r_low < 1e-12:
                return 1.0

    return float(brentq(f, r_low, r_high, xtol=1e-12, rtol=1e-12))


def _grade_segment(x0, x1, n, h_left=None, h_right=None):
    """
    Builds n elements on [x0, x1]:
      - Neither h_left nor h_right -> uniform spacing
      - Only h_left               -> single-sided grading from x0
      - Only h_right              -> single-sided grading from x1
      - Both h_left and h_right   -> double-sided grading clustered at BOTH x0 and x1
    """
    L = float(x1 - x0)
    n = int(n)
    if n <= 1 or (h_left is None and h_right is None):
        return np.linspace(x0, x1, n + 1)

    # Single-sided from left boundary
    if h_left is not None and h_right is None:
        r = _solve_ratio_dynamic(lambda r: _geom_sum(h_left, r, n), L)
        steps = h_left * (r ** np.arange(n))
        steps *= L / np.sum(steps)
        seg = x0 + np.concatenate(([0.0], np.cumsum(steps)))
        seg[-1] = x1
        return seg

    # Single-sided from right boundary
    if h_right is not None and h_left is None:
        r = _solve_ratio_dynamic(lambda r: _geom_sum(h_right, r, n), L)
        steps = (h_right * (r ** np.arange(n)))[::-1]
        steps *= L / np.sum(steps)
        seg = x0 + np.concatenate(([0.0], np.cumsum(steps)))
        seg[-1] = x1
        return seg

    # Double-sided grading: cluster toward BOTH ends simultaneously
    # Split element count proportionally so meeting interior cells match smoothly
    n_left = max(1, min(n - 1, int(round(n * (h_right / (h_left + h_right))))))
    n_right = n - n_left

    r = _solve_ratio_dynamic(
        lambda r: _geom_sum(h_left, r, n_left) + _geom_sum(h_right, r, n_right),
        L,
    )
    steps_left = h_left * (r ** np.arange(n_left))
    steps_right = (h_right * (r ** np.arange(n_right)))[::-1]
    steps = np.concatenate([steps_left, steps_right])
    steps *= L / np.sum(steps)

    seg = x0 + np.concatenate(([0.0], np.cumsum(steps)))
    seg[-1] = x1
    return seg


def discretization(boundaries, divisions, bias=False):
    """
    Generates a 1D discretization vector with optional smooth step-size biasing.

    Parameters:
    - boundaries: list of N+1 ordered coordinates [x0, x1, ..., xN]
    - divisions: list of N integers representing subdivisions per sub-domain
    - bias: bool, if True, grades step sizes smoothly away from finer sub-domains
            (supports single-sided and double-sided grading between fine regions)

    Returns:
    - 1D NumPy array of unique node coordinates
    """
    boundaries = np.asarray(boundaries, dtype=float)
    divisions = np.asarray(divisions, dtype=int)

    if len(boundaries) - 1 != len(divisions):
        raise ValueError("Number of divisions must be one less than boundary points.")

    lengths = np.diff(boundaries)
    uniform_steps = lengths / divisions
    n_sub = len(divisions)

    # If bias is False or only 1 sub-domain exists, return standard uniform sub-domains
    if not bias or n_sub == 1:
        segments = [
            np.linspace(
                boundaries[i],
                boundaries[i + 1],
                divisions[i] + 1,
                endpoint=(i == n_sub - 1),
            )
            for i in range(n_sub)
        ]
        return np.concatenate(segments)

    # Determine required end step sizes at each interface from finer adjacent neighbors
    h_left_req = [None] * n_sub
    h_right_req = [None] * n_sub

    for i in range(n_sub):
        # Check if left neighbor is finer than sub-domain i
        if i > 0 and uniform_steps[i - 1] < uniform_steps[i] * (1.0 - 1e-9):
            h_left_req[i] = float(uniform_steps[i - 1])

        # Check if right neighbor is finer than sub-domain i
        if i < n_sub - 1 and uniform_steps[i + 1] < uniform_steps[i] * (1.0 - 1e-9):
            h_right_req[i] = float(uniform_steps[i + 1])

    # Build each sub-domain:
    # - Fine sub-domains (no finer neighbor) stay uniform
    # - Coarser sub-domains grade single-sided or double-sided from their finer neighbors
    segments = []
    for i in range(n_sub):
        seg = _grade_segment(
            x0=boundaries[i],
            x1=boundaries[i + 1],
            n=divisions[i],
            h_left=h_left_req[i],
            h_right=h_right_req[i],
        )
        segments.append(seg if i == n_sub - 1 else seg[:-1])

    return np.concatenate(segments)


# --- 2. 2D Mesh Generation & Visualization ---
def plot_2d_mesh(x, x_bounds, y, y_bounds):
    # Create 2D grid matrices
    X, Y = np.meshgrid(x, y)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")

    # Draw the mesh cells (transparent fill with thin black edges)
    ax.pcolormesh(
        X, Y, np.zeros_like(X[:-1, :-1]), facecolor="none", edgecolor="#333333", linewidth=0.6
    )

    # Highlight the sub-domain interfaces in red dashed lines
    for xb in x_bounds[1:-1]:
        ax.axvline(
            xb,
            color="crimson",
            linestyle="--",
            linewidth=1.5,
            label="Sub-domain Interface" if xb == x_bounds[1] else "",
        )
    for yb in y_bounds[1:-1]:
        ax.axhline(yb, color="crimson", linestyle="--", linewidth=1.5)

    # Formatting
    ax.set_title(
        f"2D Domain Mesh \nTotal Elements: {(len(x) - 1) * (len(y) - 1)} ({len(x) - 1} × {len(y) - 1})",
        fontsize=14,
    )
    ax.set_xlabel("X Coordinate", fontsize=12)
    ax.set_ylabel("Z Coordinate", fontsize=12)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")  # Keep true geometric proportions

    if len(x_bounds) > 2 or len(y_bounds) > 2:
        ax.legend(loc="upper right")

    plt.show()
