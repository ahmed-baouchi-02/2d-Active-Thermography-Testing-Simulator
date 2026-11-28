import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def _solve_growth_ratio(L, n, h_target):
    """
    Finds the geometric growth ratio r such that n steps starting with size h_target
    span a total length L: h_target * (1 - r^n) / (1 - r) = L.
    """
    if np.isclose(n * h_target, L):
        return 1.0
    
    # Define the residual function for the geometric series sum
    func = lambda r: h_target * (1.0 - r**n) / (1.0 - r) - L if not np.isclose(r, 1.0) else n * h_target - L
    
    # Search for r in a wide reasonable range (contraction to expansion)
    return brentq(func, 1e-4, 100.0)

def discretization(boundaries, divisions, bias=False):
    """
    Generates a 1D discretization vector with optional smooth step-size biasing.
    
    Parameters:
    - boundaries: list of N+1 ordered coordinates [x0, x1, ..., xN]
    - divisions: list of N integers representing subdivisions per sub-domain
    - bias: bool, if True, grades step sizes smoothly away from the finest sub-domain
    
    Returns:
    - 1D NumPy array of unique node coordinates
    """
    boundaries = np.asarray(boundaries, dtype=float)
    divisions = np.asarray(divisions, dtype=int)
    
    if len(boundaries) - 1 != len(divisions):
        raise ValueError("Number of divisions must be one less than boundary points.")
    
    lengths = np.diff(boundaries)
    uniform_steps = lengths / divisions
    
    # If bias is False, return standard uniform sub-domains
    if not bias:
        segments = [
            np.linspace(boundaries[i], boundaries[i+1], divisions[i] + 1, endpoint=(i == len(divisions)-1))
            for i in range(len(divisions))
        ]
        return np.concatenate(segments)
    
    # Identify the sub-domain with the smallest uniform step size
    min_idx = int(np.argmin(uniform_steps))
    n_sub = len(divisions)
    
    # Track the required boundary step sizes at the left and right of each sub-domain
    left_step = np.copy(uniform_steps)
    right_step = np.copy(uniform_steps)
    
    # 1. Propagate smoothness to the RIGHT of the finest sub-domain
    for i in range(min_idx + 1, n_sub):
        h_start = right_step[i - 1]  # Match step size from previous sub-domain's right edge
        r = _solve_growth_ratio(lengths[i], divisions[i], h_start)
        right_step[i] = h_start * (r ** (divisions[i] - 1))
        left_step[i] = h_start

    # 2. Propagate smoothness to the LEFT of the finest sub-domain
    for i in range(min_idx - 1, -1, -1):
        h_end = left_step[i + 1]     # Match step size from next sub-domain's left edge
        r = _solve_growth_ratio(lengths[i], divisions[i], h_end)
        left_step[i] = h_end * (r ** (divisions[i] - 1))
        right_step[i] = h_end

    # Construct the node coordinates for each sub-domain
    segments = []
    for i in range(n_sub):
        n = divisions[i]
        L = lengths[i]
        x0, x1 = boundaries[i], boundaries[i+1]
        
        if i == min_idx or np.isclose(left_step[i], right_step[i]):
            # Keep the finest domain (or already matching domains) strictly uniform
            seg = np.linspace(x0, x1, n + 1)
        elif i > min_idx:
            # Expanding/contracting from left to right
            r = _solve_growth_ratio(L, n, left_step[i])
            steps = left_step[i] * (r ** np.arange(n))
            seg = x0 + np.concatenate(([0.0], np.cumsum(steps)))
        else:
            # Expanding/contracting from right to left (mirroring the geometric series)
            r = _solve_growth_ratio(L, n, right_step[i])
            steps = right_step[i] * (r ** np.arange(n - 1, -1, -1))
            seg = x0 + np.concatenate(([0.0], np.cumsum(steps)))
            
        # Ensure exact endpoint alignment to prevent floating-point drift
        seg[-1] = x1
        segments.append(seg if i == n_sub - 1 else seg[:-1])
        
    return np.concatenate(segments)


# --- 2. 2D Mesh Generation & Visualization ---
def plot_2d_mesh(x,x_bounds , y, y_bounds):
    # Create 2D grid matrices
    X, Y = np.meshgrid(x, y)
    
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    
    # Draw the mesh cells (transparent fill with thin black edges)
    ax.pcolormesh(X, Y, np.zeros_like(X[:-1, :-1]), facecolor='none', edgecolor='#333333', linewidth=0.6)
    
    # Highlight the sub-domain interfaces in red dashed lines
    for xb in x_bounds[1:-1]:
        ax.axvline(xb, color='crimson', linestyle='--', linewidth=1.5, label='Sub-domain Interface' if xb == x_bounds[1] else "")
    for yb in y_bounds[1:-1]:
        ax.axhline(yb, color='crimson', linestyle='--', linewidth=1.5)
        
    # Formatting
    ax.set_title(f'2D Domain Mesh \nTotal Elements: {(len(x)-1)*(len(y)-1)} ({len(x)-1} × {len(y)-1})', fontsize=14)
    ax.set_xlabel('X Coordinate', fontsize=12)
    ax.set_ylabel('Z Coordinate', fontsize=12)
    ax.invert_yaxis() 
    ax.set_aspect('equal', adjustable='box')  # Keep true geometric proportions
    
    if len(x_bounds) > 2 or len(y_bounds) > 2:
        ax.legend(loc='upper right')
        
    plt.show()