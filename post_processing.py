import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, TwoSlopeNorm
import numpy as np

try:
    from scipy.signal import hilbert as _scipy_hilbert
except ImportError:
    _scipy_hilbert = None

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant [W / (m^2 * K^4)]


def _blackbody_net_flux_c(T_c, T_ref_c):
    """Net black-body radiative flux [W/m^2] from temperatures in °C."""
    T_k = np.asarray(T_c, dtype=float) + 273.15
    T_ref_k = float(T_ref_c) + 273.15
    return SIGMA * (T_k**4 - T_ref_k**4)


def _normalize_to_max(arr):
    """Normalize array by its global finite maximum into [0, 1]; returns zeros if max <= 0."""
    arr = np.asarray(arr, dtype=float)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.zeros_like(arr, dtype=float)
    max_val = float(np.max(arr[finite_mask]))
    if max_val <= 0.0 or np.isclose(max_val, 0.0):
        return np.zeros_like(arr, dtype=float)
    return np.clip(arr / max_val, 0.0, 1.0)


def _analytic_signal_time(arr, axis=-1):
    """Compute analytic signal along `axis` using SciPy if available, else NumPy FFT."""
    arr = np.asarray(arr, dtype=float)
    n = arr.shape[axis]
    if n <= 1:
        return arr.astype(complex)
    if _scipy_hilbert is not None:
        return _scipy_hilbert(arr, axis=axis)

    fft_vals = np.fft.fft(arr, n=n, axis=axis)
    h = np.zeros(n, dtype=float)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0

    shape = [1] * arr.ndim
    shape[axis] = n
    return np.fft.ifft(fft_vals * h.reshape(shape), axis=axis)


def _tukey_window_1d(n, alpha=0.15):
    """Generate a 1D Tukey taper window of length `n` without requiring SciPy."""
    if n <= 1 or alpha <= 0.0:
        return np.ones(n, dtype=float)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if np.isclose(alpha, 1.0):
        return np.hanning(n)

    w = np.ones(n, dtype=float)
    edge = int(np.floor(alpha * (n - 1) / 2.0))
    if edge > 0:
        idx = np.arange(0, edge, dtype=float)
        taper = 0.5 * (1.0 - np.cos(np.pi * idx / edge))
        w[:edge] = taper
        w[-edge:] = taper[::-1]
    return w


def _wrap_deg_180(deg):
    """Wrap angles in degrees cleanly into [-180.0, 180.0]."""
    wrapped = ((np.asarray(deg, dtype=float) + 180.0) % 360.0) - 180.0
    return np.where(np.isclose(wrapped, -180.0) & (deg > 0), 180.0, wrapped)


def compute_phase_shift_analysis(
    q_top_all,
    q_ext_per_step,
    q_ext_scale=1.0,
    dt=1.0,
    detrend_dc=True,
    taper_alpha=0.15,
    rel_amp_thresh=1e-3,
    spatial_ref=True,
    return_time_lag=False,
):
    """
    Compute phase shift Δφ(x, t) [deg] between upper surface flux `q_top_all` (nx, nt)
    and scaled external excitation `q_ext_scale * q_ext_per_step` (nt,).
    """
    q_top = np.asarray(q_top_all, dtype=float)
    q_ext = np.asarray(q_ext_per_step, dtype=float) * float(q_ext_scale)

    if q_top.ndim != 2:
        raise ValueError(f"Expected 2D q_top_all (nx, nt), got {q_top.shape}")
    nx, nt = q_top.shape
    if q_ext.shape != (nt,):
        raise ValueError(f"Expected q_ext_per_step shape ({nt},), got {q_ext.shape}")

    if nt < 2 or np.allclose(q_ext, q_ext[0]):
        zero_phase = np.zeros((nx, nt), dtype=float)
        return (zero_phase, np.zeros((nx, nt), dtype=float)) if return_time_lag else zero_phase

    if detrend_dc:
        top_sig = q_top - np.nanmean(q_top, axis=1, keepdims=True)
        ext_sig = q_ext - np.nanmean(q_ext)
    else:
        top_sig = q_top.copy()
        ext_sig = q_ext.copy()

    if np.allclose(ext_sig, 0.0):
        zero_phase = np.zeros((nx, nt), dtype=float)
        return (zero_phase, np.zeros((nx, nt), dtype=float)) if return_time_lag else zero_phase

    win = _tukey_window_1d(nt, alpha=taper_alpha)
    top_win = top_sig * win[np.newaxis, :]
    ext_win = ext_sig * win

    z_top = _analytic_signal_time(top_win, axis=1)
    z_ext = _analytic_signal_time(ext_win, axis=0)

    amp_top = np.abs(z_top)
    amp_ext = np.abs(z_ext)

    thresh_top = max(1e-12, float(rel_amp_thresh) * float(np.nanmax(amp_top)))
    thresh_ext = max(1e-12, float(rel_amp_thresh) * float(np.nanmax(amp_ext)))

    valid_mask = (
        np.isfinite(amp_top)
        & np.isfinite(amp_ext)
        & (amp_top > thresh_top)
        & (amp_ext[np.newaxis, :] > thresh_ext)
    )

    raw_phase_deg = np.degrees(np.angle(z_top * np.conj(z_ext)[np.newaxis, :]))
    phase_deg = np.where(valid_mask, _wrap_deg_180(raw_phase_deg), 0.0)

    if spatial_ref and nx > 1:
        ref_deg = np.nanmedian(phase_deg, axis=0, keepdims=True)
        phase_deg = np.where(valid_mask, _wrap_deg_180(phase_deg - ref_deg), 0.0)

    if not return_time_lag:
        return phase_deg

    theta_ext_unwrapped = np.unwrap(np.angle(z_ext))
    omega_ext = np.gradient(theta_ext_unwrapped, float(dt))
    min_omega = 2.0 * np.pi * (1.0 / max(nt * float(dt), 1e-9)) * 0.25
    valid_freq = np.abs(omega_ext) > min_omega

    phase_rad = np.radians(phase_deg)
    time_lag_s = np.zeros((nx, nt), dtype=float)
    if np.any(valid_freq):
        omega_safe = np.where(valid_freq, omega_ext, np.nan)[np.newaxis, :]
        lag_calc = -phase_rad / omega_safe
        time_lag_s = np.where(valid_mask & valid_freq[np.newaxis, :], lag_calc, 0.0)

    return phase_deg, time_lag_s


def detect_optimal_defect_edges(phase_shift_all, x_coord, dt):
    """
    Locate optimal observation time t* where |delta(Delta_phi)| peaks inside
    the valid non-edge time window, and estimate left/right defect edges from
    inflection points of delta(Delta_phi)(x, t*).
    """
    nx, nt = phase_shift_all.shape
    trim = max(1, int(0.05 * nt)) if nt > 10 else 0
    valid_t = np.arange(trim, nt - trim) if trim > 0 else np.arange(nt)
    if valid_t.size == 0:
        valid_t = np.arange(nt)

    peak_per_t = np.nanmax(np.abs(phase_shift_all[:, valid_t]), axis=0)
    k_star = int(valid_t[int(np.nanargmax(peak_per_t))])
    t_star = k_star * float(dt)
    profile_star = phase_shift_all[:, k_star]

    if nx > 2 and np.nanmax(np.abs(profile_star)) > 1e-6:
        dphi_dx = np.gradient(profile_star, x_coord)
        x_left = float(x_coord[int(np.nanargmin(dphi_dx))])
        x_right = float(x_coord[int(np.nanargmax(dphi_dx))])
        if x_left > x_right:
            x_left, x_right = x_right, x_left
    else:
        x_left = float(x_coord[0])
        x_right = float(x_coord[-1])

    return k_star, t_star, profile_star, x_left, x_right


def build_thermal_figure(
    T,
    x_coord,
    z_coord,
    dt=1.0,
    T_ref=20.0,
    q_ext=None,
    q_ext_scale=1.0,
    y_pad_ratio=0.35,
    temp_cmap="rainbow",
    flux_cmap="magma",
    phase_cmap="RdBu_r",
    n_flux_levels=12,
    detrend_dc=True,
    taper_alpha=0.15,
    rel_amp_thresh=1e-3,
    spatial_ref=True,
    interactive_hint=False,
):
    """
    Creates the multi-panel figure with graded normalized heat flux, locked global
    colorbars, and a spatial surface profile plot δ(Δφ)(x, t*) with defect-edge markers.
    """
    T = np.asarray(T, dtype=float)
    x_coord = np.asarray(x_coord, dtype=float)
    z_coord = np.asarray(z_coord, dtype=float)
    q_ext_scale = float(q_ext_scale)

    if T.ndim != 3:
        raise ValueError(f"Expected 3D array T(idx_x, idx_z, idx_t), got shape {T.shape}")

    nx, nz, nt = T.shape

    t_vmin = float(np.nanmin(T))
    t_vmax = float(np.nanmax(T))
    if np.isclose(t_vmin, t_vmax):
        t_vmax = t_vmin + 1e-6

    q_top_all = _blackbody_net_flux_c(T[:, 0, :], T_ref)
    q_bot_all = _blackbody_net_flux_c(T[:, -1, :], T_ref)

    q_top_norm_all = _normalize_to_max(q_top_all)
    q_bot_norm_all = _normalize_to_max(q_bot_all)

    # Discrete graded colormap for normalized heat flux
    n_levels = max(2, int(n_flux_levels))
    flux_bounds = np.linspace(0.0, 1.0, n_levels + 1)
    graded_flux_cmap = plt.get_cmap(flux_cmap, n_levels)
    flux_norm = BoundaryNorm(flux_bounds, ncolors=graded_flux_cmap.N, clip=True)

    if q_ext is not None:
        q_ext_arr = np.asarray(q_ext, dtype=float)
        if q_ext_arr.ndim == 0:
            q_ext_per_step = np.full(nt, float(q_ext_arr))
        elif q_ext_arr.shape == (nt,):
            q_ext_per_step = q_ext_arr
        else:
            raise ValueError(f"q_ext must be scalar or shape ({nt},), got {q_ext_arr.shape}")
    else:
        q_ext_per_step = np.zeros(nt, dtype=float)

    q_ext_eff_per_step = q_ext_scale * q_ext_per_step
    phase_shift_all = compute_phase_shift_analysis(
        q_top_all=q_top_all,
        q_ext_per_step=q_ext_per_step,
        q_ext_scale=q_ext_scale,
        dt=dt,
        detrend_dc=detrend_dc,
        taper_alpha=taper_alpha,
        rel_amp_thresh=rel_amp_thresh,
        spatial_ref=spatial_ref,
        return_time_lag=False,
    )

    # Optimal time t* & defect edge coordinates
    k_star, t_star, profile_star, x_edge_left, x_edge_right = detect_optimal_defect_edges(
        phase_shift_all, x_coord, dt
    )

    trim = max(1, int(0.05 * nt)) if nt > 10 else 0
    valid_phase_slice = phase_shift_all[:, trim : nt - trim] if trim > 0 else phase_shift_all
    finite_phase = valid_phase_slice[np.isfinite(valid_phase_slice)]
    phi_vmax = max(
        float(np.percentile(np.abs(finite_phase), 98)) if finite_phase.size > 0 else 1.0,
        1.0,
    )
    phase_norm = TwoSlopeNorm(vmin=-phi_vmax, vcenter=0.0, vmax=phi_vmax)
    active_phase_cmap = phase_cmap if spatial_ref else "twilight_shifted"

    # Profile Y-limits
    q_top_vals = [float(np.nanmin(q_top_all)), float(np.nanmax(q_top_all))]
    if q_ext is not None:
        q_top_vals.extend(
            [float(np.nanmin(q_ext_eff_per_step)), float(np.nanmax(q_ext_eff_per_step))]
        )
    q_top_prof_min, q_top_prof_max = min(q_top_vals), max(q_top_vals)
    if np.isclose(q_top_prof_min, q_top_prof_max):
        q_top_prof_min -= 1.0
        q_top_prof_max += 1.0
    q_top_pad = 0.08 * (q_top_prof_max - q_top_prof_min)
    q_top_ylim = (q_top_prof_min - q_top_pad, q_top_prof_max + q_top_pad)

    q_bot_min_val = float(np.nanmin(q_bot_all))
    q_bot_max_val = float(np.nanmax(q_bot_all))
    q_bot_ylim = (min(0.0, q_bot_min_val), max(1.05 * max(q_bot_max_val, 0.0), 1e-6))

    x_span = max(float(x_coord[-1] - x_coord[0]), 1e-9)
    x_lim = (float(x_coord[0]), float(x_coord[-1]))
    n_y = 2
    y_coord = np.array([0.0, x_span * y_pad_ratio])

    X_sec, Z_sec = np.meshgrid(x_coord, z_coord, indexing="ij")
    X_surf, Y_surf = np.meshgrid(x_coord, y_coord, indexing="ij")

    fig = plt.figure(figsize=(17.8, 9.5), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.03, h_pad=0.03, wspace=0.06, hspace=0.08)

    gs = fig.add_gridspec(
        8,
        2,
        width_ratios=[1.42, 1.18],
        height_ratios=[1.1, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.1],
    )

    ax_top = fig.add_subplot(gs[0:1, 0])
    ax_sec = fig.add_subplot(gs[1:7, 0], sharex=ax_top)
    ax_bot = fig.add_subplot(gs[7:8, 0], sharex=ax_top)

    ax_phase = fig.add_subplot(gs[0:1, 1], sharex=ax_top)
    ax_phase_prof = fig.add_subplot(gs[1:4, 1], sharex=ax_top)
    ax_q_top = fig.add_subplot(gs[4:6, 1], sharex=ax_top)
    ax_q_bot = fig.add_subplot(gs[6:8, 1], sharex=ax_top)

    top_0 = np.repeat(q_top_norm_all[:, 0:1], n_y, axis=1)
    bot_0 = np.repeat(q_bot_norm_all[:, 0:1], n_y, axis=1)
    phase_0 = np.repeat(phase_shift_all[:, 0:1], n_y, axis=1)

    mesh_top = ax_top.pcolormesh(
        X_surf, Y_surf, top_0, shading="nearest", cmap=graded_flux_cmap, norm=flux_norm
    )
    ax_top.set_xlim(*x_lim)
    ax_top.set_ylabel("Y_top [m]", fontsize=8.5, labelpad=14)
    ax_top.set_yticks([])
    ax_top.tick_params(axis="x", labelbottom=False)
    hint_str = "  (SPACE / → next, ← prev)" if interactive_hint else ""
    title_top = ax_top.set_title(
        f"Step 0/{nt - 1} | t = 0.0000 s{hint_str}", fontsize=10.5, fontweight="bold"
    )

    mesh_sec = ax_sec.pcolormesh(
        X_sec, Z_sec, T[:, :, 0], shading="gouraud", cmap=temp_cmap, vmin=t_vmin, vmax=t_vmax
    )
    ax_sec.axvline(x_edge_left, color="white", ls=":", lw=1.1, alpha=0.85)
    ax_sec.axvline(x_edge_right, color="white", ls=":", lw=1.1, alpha=0.85)
    ax_sec.set_xlim(*x_lim)
    ax_sec.invert_yaxis()
    ax_sec.set_aspect("auto")
    ax_sec.set_ylabel("Depth Z [m]", fontsize=10)
    ax_sec.tick_params(axis="x", labelbottom=False)
    ax_sec.text(
        0.015,
        0.94,
        "Cross-Section T (X-Z)",
        transform=ax_sec.transAxes,
        color="white",
        fontsize=9,
        fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.5, lw=0),
    )

    mesh_bot = ax_bot.pcolormesh(
        X_surf, Y_surf, bot_0, shading="nearest", cmap=graded_flux_cmap, norm=flux_norm
    )
    ax_bot.set_xlim(*x_lim)
    ax_bot.set_ylabel("Y_bot [m]", fontsize=8.5, labelpad=14)
    ax_bot.set_yticks([])
    ax_bot.set_xlabel("Width X [m]", fontsize=10)

    mesh_phase = ax_phase.pcolormesh(
        X_surf, Y_surf, phase_0, shading="nearest", cmap=active_phase_cmap, norm=phase_norm
    )
    ax_phase.set_xlim(*x_lim)
    ax_phase.set_ylabel("δ(Δφ) [Y]", fontsize=8.5)
    ax_phase.set_yticks([])
    ax_phase.tick_params(axis="x", labelbottom=False)
    phase_prefix = "δ(Δφ) [Spatial Ref]" if spatial_ref else "Phase Shift: q''_top"
    ax_phase.set_title(
        f"{phase_prefix} vs ({q_ext_scale:g}·q_ext) [deg]",
        fontsize=10.5,
        fontweight="bold",
    )

    # Spatial Phase-Contrast Profile at Optimal t* + Live Step t_k
    ax_phase_prof.axhline(0.0, color="gray", lw=0.9, alpha=0.7)
    ax_phase_prof.axvspan(
        x_edge_left,
        x_edge_right,
        color="crimson",
        alpha=0.12,
        label=f"Defect Width: {x_edge_right - x_edge_left:.4f} m",
    )
    ax_phase_prof.axvline(
        x_edge_left,
        color="crimson",
        ls="--",
        lw=1.3,
        label=f"Edges: {x_edge_left:.4f}, {x_edge_right:.4f} m",
    )
    ax_phase_prof.axvline(x_edge_right, color="crimson", ls="--", lw=1.3)
    ax_phase_prof.plot(
        x_coord,
        profile_star,
        color="navy",
        lw=2.0,
        label=f"Optimal t*={t_star:.3f} s (step {k_star})",
    )
    (line_phase_curr,) = ax_phase_prof.plot(
        x_coord,
        phase_shift_all[:, 0],
        color="teal",
        ls="-.",
        lw=1.4,
        alpha=0.85,
        label="Current t",
    )
    prof_lim = max(phi_vmax * 1.15, float(np.nanmax(np.abs(profile_star))) * 1.15, 1.0)
    ax_phase_prof.set_ylim(-prof_lim, prof_lim)
    ax_phase_prof.set_ylabel("δ(Δφ) [deg]", fontsize=9.5)
    ax_phase_prof.tick_params(axis="x", labelbottom=False)
    ax_phase_prof.set_title(
        f"Spatial Phase Profile δ(Δφ)(X) & Defect Edges (t*={t_star:.3f} s)",
        fontsize=10,
        fontweight="bold",
    )
    ax_phase_prof.grid(True, linestyle="--", alpha=0.4)
    ax_phase_prof.legend(loc="upper right", fontsize=7.5, ncol=2)

    (line_q_top,) = ax_q_top.plot(
        x_coord, q_top_all[:, 0], color="tab:orange", lw=1.8, label="q''_top (BB)"
    )
    ext_line = None
    ext_legend_text = None
    if q_ext is not None:
        ext_val_0 = q_ext_eff_per_step[0]
        ext_label = (
            f"q_ext_abs ({ext_val_0:.2f} W/m², k={q_ext_scale:g})"
            if not np.isclose(q_ext_scale, 1.0)
            else f"q_ext ({ext_val_0:.2f} W/m²)"
        )
        ext_line = ax_q_top.axhline(
            ext_val_0, color="crimson", linestyle=":", linewidth=2.0, label=ext_label
        )
    ax_q_top.set_ylim(*q_top_ylim)
    ax_q_top.set_ylabel("q''_top [W/m²]", fontsize=9.5)
    ax_q_top.tick_params(axis="x", labelbottom=False)
    ax_q_top.set_title(f"Upper Surface Flux (T_ref={T_ref:g}°C)", fontsize=10, fontweight="bold")
    ax_q_top.grid(True, linestyle="--", alpha=0.4)
    legend_top = ax_q_top.legend(loc="upper right", fontsize=8)
    if ext_line is not None and len(legend_top.get_texts()) > 1:
        ext_legend_text = legend_top.get_texts()[1]

    (line_q_bot,) = ax_q_bot.plot(
        x_coord, q_bot_all[:, 0], color="tab:cyan", lw=1.8, label="q''_bot (BB)"
    )
    ax_q_bot.set_ylim(*q_bot_ylim)
    ax_q_bot.set_ylabel("q''_bot [W/m²]", fontsize=9.5)
    ax_q_bot.set_xlabel("Width X [m]", fontsize=10)
    ax_q_bot.set_title(
        f"Lower Surface Flux (T_ref={T_ref:g}°C, q_ext,bot = 0)", fontsize=10, fontweight="bold"
    )
    ax_q_bot.grid(True, linestyle="--", alpha=0.4)
    ax_q_bot.legend(loc="upper right", fontsize=8)

    cbar_temp = fig.colorbar(
        mesh_sec, ax=[ax_top, ax_sec, ax_bot], location="left", pad=0.02, aspect=28, format="%.2f"
    )
    cbar_temp.set_label("Temperature T [°C]", fontsize=10)
    cbar_temp.ax.yaxis.set_label_position("right")

    cbar_flux = fig.colorbar(
        mesh_bot,
        ax=[ax_top, ax_sec, ax_bot],
        location="right",
        pad=0.02,
        aspect=28,
        ticks=flux_bounds[:: max(1, n_levels // 6)],
        format="%.2f",
    )
    cbar_flux.set_label(f"Graded Normalized Heat Flux ({n_levels} levels) [-]", fontsize=10)

    cbar_phase = fig.colorbar(
        mesh_phase,
        ax=[ax_phase, ax_phase_prof, ax_q_top, ax_q_bot],
        location="right",
        pad=0.02,
        aspect=28,
        extend="both",
        format="%.1f°",
    )
    cbar_phase.set_label(
        "Phase Contrast δ(Δφ) [deg]" if spatial_ref else "Phase Shift Δφ [deg]", fontsize=10
    )

    def update_frame(idx):
        mesh_top.set_array(np.repeat(q_top_norm_all[:, idx : idx + 1], n_y, axis=1).ravel())
        mesh_sec.set_array(T[:, :, idx].ravel())
        mesh_bot.set_array(np.repeat(q_bot_norm_all[:, idx : idx + 1], n_y, axis=1).ravel())
        mesh_phase.set_array(np.repeat(phase_shift_all[:, idx : idx + 1], n_y, axis=1).ravel())
        line_phase_curr.set_ydata(phase_shift_all[:, idx])
        line_q_top.set_ydata(q_top_all[:, idx])
        line_q_bot.set_ydata(q_bot_all[:, idx])
        if ext_line is not None:
            val = q_ext_eff_per_step[idx]
            ext_line.set_ydata([val, val])
            if ext_legend_text is not None:
                lbl = (
                    f"q_ext_abs ({val:.2f} W/m², k={q_ext_scale:g})"
                    if not np.isclose(q_ext_scale, 1.0)
                    else f"q_ext ({val:.2f} W/m²)"
                )
                ext_legend_text.set_text(lbl)
        title_top.set_text(f"Step {idx}/{nt - 1} | t = {idx * dt:.4f} s{hint_str}")
        return (
            mesh_top,
            mesh_sec,
            mesh_bot,
            mesh_phase,
            line_phase_curr,
            line_q_top,
            line_q_bot,
            title_top,
        )

    return fig, update_frame, nt


def interactive_thermal_viewer(
    T,
    x_coord,
    z_coord,
    dt=1.0,
    T_ref=20.0,
    q_ext=None,
    q_ext_scale=1.0,
    y_pad_ratio=0.35,
    n_levels=12,
    temp_cmap="rainbow",
    flux_cmap="magma",
    phase_cmap="RdBu_r",
    detrend_dc=True,
    taper_alpha=0.15,
    rel_amp_thresh=1e-3,
    spatial_ref=True,
):
    """Interactive frame-by-frame viewer for T(idx_x, idx_z, idx_t)."""
    fig, update_frame, nt = build_thermal_figure(
        T=T,
        x_coord=x_coord,
        z_coord=z_coord,
        dt=dt,
        T_ref=T_ref,
        q_ext=q_ext,
        q_ext_scale=q_ext_scale,
        y_pad_ratio=y_pad_ratio,
        temp_cmap=temp_cmap,
        flux_cmap=flux_cmap,
        phase_cmap=phase_cmap,
        n_flux_levels=n_levels,
        detrend_dc=detrend_dc,
        taper_alpha=taper_alpha,
        rel_amp_thresh=rel_amp_thresh,
        spatial_ref=spatial_ref,
        interactive_hint=True,
    )
    state = {"t_idx": 0}

    def on_key(event):
        if nt <= 1:
            return
        if event.key in (" ", "right"):
            state["t_idx"] = (state["t_idx"] + 1) % nt
            update_frame(state["t_idx"])
            fig.canvas.draw_idle()
        elif event.key == "left":
            state["t_idx"] = (state["t_idx"] - 1) % nt
            update_frame(state["t_idx"])
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()