import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import air_properties as air
import convection as cv


def run_thermal_simulation(
    x_coords,
    z_coords,
    x_limiters,
    z_limiters,
    D_def,
    lamda,
    alpha,
    T0,
    L_mm,
    time_step,
    idx_t,
    power,
):
    """
    Runs the 2D transient heat conduction finite-difference solver using
    pre-computed mesh topology and sparse linear algebra.
    """
    idx_x = int(x_coords.size)
    idx_z = int(z_coords.size)
    N_nodes = idx_x * idx_z

    T = np.zeros((idx_x, idx_z, idx_t), dtype=float)
    T[:, :, 0] = T0

    # Detect air sub-domains (where thermal conductivity == 0)
    air_indices = np.where(np.isclose(lamda[:, 0], 0.0))[0].tolist()
    air_set = set(air_indices)
    has_air = len(air_set) > 0

    # 1. Pre-compute mesh-to-subdomain mapping and interface locations once
    xsD_arr = np.array(
        [int(np.where(x_limiters >= x_coords[i])[0][0]) for i in range(idx_x)],
        dtype=int,
    )
    zsD_arr = np.array(
        [int(np.where(z_limiters >= z_coords[j])[0][0]) for j in range(idx_z)],
        dtype=int,
    )

    x_match_map = {}
    for i in range(1, idx_x - 1):
        m = np.where(np.isclose(x_limiters, x_coords[i]))[0]
        if m.size > 0:
            x_match_map[i] = int(m[0])

    z_match_map = {}
    for j in range(1, idx_z - 1):
        m = np.where(np.isclose(z_limiters, z_coords[j]))[0]
        if m.size > 0:
            z_match_map[j] = int(m[0])

    # Pre-classify every interior & top/bottom node once
    # Task kinds: 0 = top BC, 1 = bottom BC, 2 = Z-interface, 3 = X-interface, 4 = interior PDE
    node_tasks = []
    row_idx = 2 * idx_z

    for j in range(idx_z):
        zs = zsD_arr[j]
        zm = z_match_map.get(j, -1)
        for i in range(1, idx_x - 1):
            xs = xsD_arr[i]
            xm = x_match_map.get(i, -1)
            mat_default = int(D_def[zs - 1, xs - 1]) - 1

            if j == 0:
                dz = (z_coords[1] - z_coords[0]) * 1e-3
                node_tasks.append((0, row_idx, i, j, mat_default, dz))
            elif j == idx_z - 1:
                dz = (z_coords[j] - z_coords[j - 1]) * 1e-3
                node_tasks.append((1, row_idx, i, j, mat_default, dz))
            elif zm != -1 and D_def[zm - 1, xs - 1] != D_def[zm, xs - 1]:
                mat_top = int(D_def[zm - 1, xs - 1]) - 1
                mat_bot = int(D_def[zm, xs - 1]) - 1
                dz_p = z_coords[j + 1] - z_coords[j]
                dz_m = z_coords[j] - z_coords[j - 1]
                node_tasks.append((2, row_idx, i, j, mat_top, mat_bot, dz_p, dz_m))
            elif xm != -1 and D_def[zs - 1, xm - 1] != D_def[zs - 1, xm]:
                mat_left = int(D_def[zs - 1, xm - 1]) - 1
                mat_right = int(D_def[zs - 1, xm]) - 1
                dx_p = x_coords[i + 1] - x_coords[i]
                dx_m = x_coords[i] - x_coords[i - 1]
                node_tasks.append((3, row_idx, i, j, mat_left, mat_right, dx_p, dx_m))
            else:
                dx_p = x_coords[i + 1] - x_coords[i]
                dx_m = x_coords[i] - x_coords[i - 1]
                dx_c = x_coords[i + 1] - x_coords[i - 1]
                dz_p = z_coords[j + 1] - z_coords[j]
                dz_m = z_coords[j] - z_coords[j - 1]
                dz_c = z_coords[j + 1] - z_coords[j - 1]
                node_tasks.append(
                    (4, row_idx, i, j, mat_default, dx_p, dx_m, dx_c, dz_p, dz_m, dz_c)
                )
            row_idx += 1

    # Pre-build static left/right adiabatic boundary entries
    bc_rows, bc_cols, bc_vals = [], [], []
    r_bc = 0
    for j in range(idx_z):
        bc_rows.extend([r_bc, r_bc])
        bc_cols.extend([idx_x * j, idx_x * j + 1])
        bc_vals.extend([1.0, -1.0])
        r_bc += 1

        bc_rows.extend([r_bc, r_bc])
        bc_cols.extend([idx_x * (j + 1) - 2, idx_x * (j + 1) - 1])
        bc_vals.extend([1.0, -1.0])
        r_bc += 1

    def _build_sparse_matrix(T_curr):
        rows = list(bc_rows)
        cols = list(bc_cols)
        vals = list(bc_vals)

        for task in node_tasks:
            kind = task[0]
            r = task[1]
            i = task[2]
            j = task[3]

            if kind == 0:
                rows.extend([r, r])
                cols.extend([i, idx_x + i])
                vals.extend([-1.0, 1.0])

            elif kind == 1:
                rows.extend([r, r])
                cols.extend([idx_x * (idx_z - 1) + i, idx_x * (idx_z - 2) + i])
                vals.extend([1.0, -1.0])

            elif kind == 2:
                mat_top, mat_bot, dz_p, dz_m = task[4], task[5], task[6], task[7]
                k_bot = air.conductiviy(T_curr[i, j]) if mat_bot in air_set else lamda[mat_bot, 1]
                k_top = air.conductiviy(T_curr[i, j]) if mat_top in air_set else lamda[mat_top, 1]
                c_p = 1e3 * k_bot / dz_p
                c_m = 1e3 * k_top / dz_m
                rows.extend([r, r, r])
                cols.extend([idx_x * (j + 1) + i, idx_x * (j - 1) + i, idx_x * j + i])
                vals.extend([c_p, c_m, -(c_p + c_m)])

            elif kind == 3:
                mat_left, mat_right, dx_p, dx_m = task[4], task[5], task[6], task[7]
                k_right = air.conductiviy(T_curr[i, j]) if mat_right in air_set else lamda[mat_right, 0]
                k_left = air.conductiviy(T_curr[i, j]) if mat_left in air_set else lamda[mat_left, 0]
                c_p = 1e3 * k_right / dx_p
                c_m = 1e3 * k_left / dx_m
                rows.extend([r, r, r])
                cols.extend([idx_x * j + i + 1, idx_x * j + i - 1, idx_x * j + i])
                vals.extend([c_p, c_m, -(c_p + c_m)])

            else:
                mat_id, dx_p, dx_m, dx_c, dz_p, dz_m, dz_c = (
                    task[4],
                    task[5],
                    task[6],
                    task[7],
                    task[8],
                    task[9],
                    task[10],
                )
                if mat_id in air_set:
                    ax = az = air.alpha(T_curr[i, j])
                else:
                    ax, az = alpha[mat_id, 0], alpha[mat_id, 1]

                c_xp = -2.0e6 * ax * time_step / abs(dx_p * dx_c)
                c_xm = -2.0e6 * ax * time_step / abs(dx_m * dx_c)
                c_zp = -2.0e6 * az * time_step / abs(dz_p * dz_c)
                c_zm = -2.0e6 * az * time_step / abs(dz_m * dz_c)
                c_0 = 1.0 + 2.0e6 * time_step * (
                    (ax / abs(dx_p * dx_m)) + (az / abs(dz_p * dz_m))
                )

                rows.extend([r, r, r, r, r])
                cols.extend([
                    idx_x * j + i + 1,
                    idx_x * (j + 1) + i,
                    idx_x * j + i,
                    idx_x * j + i - 1,
                    idx_x * (j - 1) + i,
                ])
                vals.extend([c_xp, c_zp, c_0, c_xm, c_zm])

        return sp.csc_matrix((vals, (rows, cols)), shape=(N_nodes, N_nodes))

    # Pre-factorize A once if no temperature-dependent air domains exist
    if not has_air:
        solve_step = spla.factorized(_build_sparse_matrix(T[:, :, 0]))

    B = np.zeros(N_nodes, dtype=float)
    L_meters = L_mm * 0.001
    sim_time = (idx_t - 1) * time_step

    # 2. Time-stepping loop
    for k in range(idx_t - 1):
        B.fill(0.0)
        T_curr = T[:, :, k]
        q_exc_mid = 0.5 * (power[k + 1] + power[k])

        for task in node_tasks:
            kind = task[0]
            r = task[1]
            i = task[2]
            j = task[3]

            if kind == 0:
                mat_id, dz = task[4], task[5]
                k_val = air.conductiviy(T_curr[i, 0]) if mat_id in air_set else lamda[mat_id, 1]
                B[r] = -(dz / k_val) * (q_exc_mid - cv.Conv_UP_Surf(T_curr[i, 0], T0, L_meters))
            elif kind == 1:
                mat_id, dz = task[4], task[5]
                k_val = air.conductiviy(T_curr[i, j]) if mat_id in air_set else lamda[mat_id, 1]
                B[r] = (dz / k_val) * cv.Conv_LOW_Surf(T_curr[i, j], T0, L_meters)
            elif kind == 4:
                B[r] = T_curr[i, j]

        if has_air:
            U = spla.spsolve(_build_sparse_matrix(T_curr), B)
        else:
            U = solve_step(B)

        T[:, :, k + 1] = U.reshape((idx_z, idx_x)).T

        if (k + 1) % 20 == 0 or (k + 1) == (idx_t - 1):
            print(
                f"\rCompleted iteration {k + 1} / {idx_t - 1} | Time: {(k + 1) * time_step:.2f} / {sim_time:.2f} [s]",
                end="",
                flush=True,
            )

    print()
    return T