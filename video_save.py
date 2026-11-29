import os
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from post_processing import build_thermal_figure


def export_thermal_video(
    T,
    x_coord,
    z_coord,
    output_path="thermal_evolution.mp4",
    dt=1.0,
    T_ref=20.0,
    q_ext=None,
    q_ext_scale=1.0,
    fps=30,
    dpi=250,
    bitrate=5000,
    step_stride=1,
    y_pad_ratio=0.35,
    n_levels=12,
    temp_cmap="rainbow",
    flux_cmap="magma",
    phase_cmap="RdBu_r",
):
    """
    Export an animation (.mp4 via FFmpeg or .gif via Pillow) of T(idx_x, idx_z, idx_t)
    with globally locked colorbars and graded normalized heat flux across all frames.
    """
    if step_stride < 1:
        raise ValueError(f"step_stride must be >= 1, got {step_stride}")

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
        interactive_hint=False,
    )

    frame_indices = list(range(0, nt, step_stride))
    total_frames = len(frame_indices)

    def _animate(frame_num):
        idx = frame_indices[frame_num]
        artists = update_frame(idx)
        if (frame_num + 1) % 20 == 0 or (frame_num + 1) == total_frames:
            print(
                f"\rRendering video frame {frame_num + 1} / {total_frames}",
                end="",
                flush=True,
            )
        return artists

    anim = FuncAnimation(fig, _animate, frames=total_frames, blit=False)

    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".gif":
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, bitrate=bitrate)

    anim.save(output_path, writer=writer, dpi=dpi)
    print(f"\nVideo saved successfully to '{output_path}'.")
    plt.close(fig)
    return output_path