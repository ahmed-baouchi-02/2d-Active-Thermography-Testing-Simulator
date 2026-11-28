import json
import numpy as np
from datetime import datetime

def load_simulation_results(filename):
    """
    Loads saved simulation results from a .npz file for post-processing.
    
    Returns:
    - T        : 3D NumPy array (idx_x, idx_z, idx_t)
    - x_coord  : 1D NumPy array
    - z_coord  : 1D NumPy array
    - dt       : float
    - metadata : dict
    """
    with np.load(filename, allow_pickle=False) as data:
        T = data["T"]
        x_coord = data["x_coord"]
        z_coord = data["z_coord"]
        dt = float(data["dt"])
        metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}
        
    print(f"Loaded '{filename}' | T shape: {T.shape} | dt: {dt} s")
    return T, x_coord, z_coord, dt, metadata