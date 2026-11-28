import json
import numpy as np
from datetime import datetime

def save_simulation_results(filename, T, x_coord, z_coord, dt, metadata=None):
    """
    Saves the temperature evolution T(idx_x, idx_z, idx_t) along with all
    spatial/temporal coordinates and optional simulation metadata into a .npz file.
    
    Parameters:
    - filename : str, output file path (e.g., 'sim_results.npz')
    - T        : 3D NumPy array of shape (idx_x, idx_z, idx_t)
    - x_coord  : 1D NumPy array of X coordinates
    - z_coord  : 1D NumPy array of Z coordinates
    - dt       : float, simulation time step [s]
    - metadata : dict (optional), extra info (e.g., excitation type, boundaries, alpha, lamda)
    """
    if not filename.endswith(".npz"):
        filename += ".npz"
        
    # Build metadata dictionary with timestamp and array dimensions
    meta = {
        "saved_at": datetime.now().isoformat(),
        "shape_T": list(T.shape),
        "dt": float(dt),
        "t_total": float((T.shape[2] - 1) * dt)
    }
    if metadata:
        meta.update(metadata)
        
    # Convert NumPy arrays inside metadata to lists so JSON serialization succeeds
    def _json_default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return str(obj)

    meta_json = json.dumps(meta, default=_json_default)
    
    # Save compressed archive
    np.savez_compressed(
        filename,
        T=np.asarray(T),
        x_coord=np.asarray(x_coord),
        z_coord=np.asarray(z_coord),
        dt=np.array(dt, dtype=float),
        metadata_json=np.array(meta_json)
    )
    print(f"Simulation results saved successfully to '{filename}' (Shape: {T.shape}, dt: {dt} s)")
