import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.patches as patches
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None


class ThermoSetupGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Thermo-Simulation Full Setup Builder (inputs.txt Generator)")
        self.root.geometry("1160x880")
        self.should_run = False
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self._photo_refs = []  # Keep references so Tkinter does not garbage-collect images

        # --- Top Control Frame: Domain & Subdivisions ---
        top_frame = ttk.LabelFrame(root, text="1. Domain Dimensions & Subdivisions", padding=10)
        top_frame.pack(fill="x", padx=10, pady=6)

        ttk.Label(top_frame, text="Length L [mm]:").grid(row=0, column=0, sticky="w", padx=5)
        self.var_L = tk.StringVar(value="40")
        ttk.Entry(top_frame, textvariable=self.var_L, width=10).grid(row=0, column=1, padx=5)

        ttk.Label(top_frame, text="Depth D [mm]:").grid(row=0, column=2, sticky="w", padx=5)
        self.var_D = tk.StringVar(value="3.7")
        ttk.Entry(top_frame, textvariable=self.var_D, width=10).grid(row=0, column=3, padx=5)

        ttk.Label(top_frame, text="Layers (nL - Z):").grid(row=0, column=4, sticky="w", padx=5)
        self.var_nL = tk.StringVar(value="3")
        ttk.Entry(top_frame, textvariable=self.var_nL, width=6).grid(row=0, column=5, padx=5)

        ttk.Label(top_frame, text="Partitions (nP - X):").grid(row=0, column=6, sticky="w", padx=5)
        self.var_nP = tk.StringVar(value="5")
        ttk.Entry(top_frame, textvariable=self.var_nP, width=6).grid(row=0, column=7, padx=5)

        ttk.Label(top_frame, text="Sub-Domains (nsD):").grid(row=1, column=0, sticky="w", padx=5, pady=(8, 0))
        self.var_nsD = tk.StringVar(value="3")
        ttk.Entry(top_frame, textvariable=self.var_nsD, width=10).grid(row=1, column=1, padx=5, pady=(8, 0))

        ttk.Button(
            top_frame,
            text="Update / Rebuild Grid & Fields",
            command=self.rebuild_dynamic_sections,
        ).grid(row=1, column=2, columnspan=3, sticky="w", padx=10, pady=(8, 0))

        ttk.Button(
            top_frame,
            text="Load Existing .txt File...",
            command=self.on_load_txt,
        ).grid(row=1, column=5, columnspan=3, sticky="e", padx=5, pady=(8, 0))

        # --- Scrollable Middle Canvas ---
        container = ttk.Frame(root)
        container.pack(fill="both", expand=True, padx=10, pady=4)

        canvas = tk.Canvas(container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        self.scroll_frame = ttk.Frame(canvas)

        self.scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        canvas.bind_all(
            "<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

        # Dynamic geometry/material storage
        self.x_lim_vars = []
        self.z_lim_vars = []
        self.grid_vars = []
        self.name_vars = []
        self.x_div_vars = []
        self.z_div_vars = []
        self.mat_widgets = []

        self.var_x_bias = tk.BooleanVar(value=True)
        self.var_z_bias = tk.BooleanVar(value=True)

        # Simulation & Excitation variables (Sections 6 - 9)
        self.var_manual_tail = tk.BooleanVar(value=False)
        self.var_sim_time = tk.StringVar(value="60")
        self.var_exc_mode = tk.StringVar(value="2")  # 1: PT, 2: LIT, 3: SHT, 4: FMT
        self.var_t_cutoff = tk.StringVar(value="60")
        self.var_p_max = tk.StringVar(value="3000")

        # Mode-specific excitation vars
        self.var_n_pulses = tk.StringVar(value="1")
        self.var_t_first = tk.StringVar(value="0.5")
        self.var_tau = tk.StringVar(value="0.1")
        self.var_t_dead = tk.StringVar(value="2.0")
        self.var_freq = tk.StringVar(value="0.1")
        self.var_t_start = tk.StringVar(value="0.0")
        self.var_f0 = tk.StringVar(value="0.05")
        self.var_f1 = tk.StringVar(value="0.5")

        self.var_dt = tk.StringVar(value="0.05")
        self.var_T0 = tk.StringVar(value="22")

        # Data Save variables ("1": Yes, "2": No, "MANUAL": Ask in console)
        self.var_save_data = tk.StringVar(value="1")
        self.var_data_name = tk.StringVar(value="simulation_results")

        # Post-Processing variables
        self.var_q_scale = tk.StringVar(value="0.3")

        # Video Save variables ("1": Yes, "2": No, "MANUAL": Ask in console)
        self.var_save_video = tk.StringVar(value="1")
        self.var_video_name = tk.StringVar(value="thermal_simulation_video")
        self.var_fps = tk.StringVar(value="20")
        self.var_dpi = tk.StringVar(value="250")
        self.var_bitrate = tk.StringVar(value="4000")

        self.lbl_shannon = None
        self.data_fields_container = None
        self.vid_fields_container = None

        # Live trace for Shannon-Nyquist validation
        for tracked_var in (
            self.var_exc_mode,
            self.var_sim_time,
            self.var_t_cutoff,
            self.var_tau,
            self.var_freq,
            self.var_t_start,
            self.var_f0,
            self.var_f1,
            self.var_dt,
        ):
            tracked_var.trace_add("write", lambda *_: self._update_shannon_badge())

        # Auto-load inputs.txt if present, otherwise initialize defaults
        default_txt = os.path.join(self.base_dir, "inputs.txt")
        if os.path.exists(default_txt):
            try:
                self.load_from_file(default_txt, silent=True)
            except Exception:
                self.rebuild_dynamic_sections(use_defaults=True)
        else:
            self.rebuild_dynamic_sections(use_defaults=True)

        # --- Bottom Action Buttons ---
        btn_frame = ttk.Frame(root, padding=10)
        btn_frame.pack(fill="x", padx=10, pady=6)

        ttk.Button(btn_frame, text="Save inputs.txt", command=self.on_save_only).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Save Copy As...", command=self.on_save_as).pack(side="left", padx=5)
        ttk.Button(
            btn_frame,
            text="Save & Run Simulation",
            command=self.on_save_and_run,
        ).pack(side="right", padx=5)

    def _try_load_custom_image(self, parent, filename, max_w=460, max_h=175):
        """Loads `filename` from program folder if present and PIL is installed."""
        img_path = os.path.join(self.base_dir, filename)
        if Image is None or not os.path.exists(img_path):
            return False
        pil_img = Image.open(img_path)
        pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_img)
        self._photo_refs.append(photo)
        ttk.Label(parent, image=photo).pack(pady=2)
        return True

    def _embed_top_schema(self, parent):
        """Top panel in right column: 2D Domain & Boundary Conditions Schema."""
        if self._try_load_custom_image(parent, "schema.png", max_w=470, max_h=185):
            return

        fig = Figure(figsize=(4.7, 1.85), dpi=100)
        fig.patch.set_facecolor("#F8FAFC")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#F8FAFC")

        x0, y0, W, H = 0.95, 0.52, 3.3, 1.45
        ax.add_patch(patches.Rectangle((x0, y0 + 0.95), W, 0.50, facecolor="#CBD5E1", edgecolor="#1E293B", lw=1.2))
        ax.add_patch(patches.Rectangle((x0, y0 + 0.55), W, 0.40, facecolor="#94A3B8", edgecolor="#1E293B", lw=1.2))
        ax.add_patch(patches.Rectangle((x0, y0), W, 0.55, facecolor="#CBD5E1", edgecolor="#1E293B", lw=1.2))

        ax.text(x0 + 0.12, y0 + 1.20, "Layer 1", fontsize=7, fontweight="bold", va="center", color="#0F172A")
        ax.text(x0 + 0.12, y0 + 0.27, "Layer 3", fontsize=7, fontweight="bold", va="center", color="#0F172A")

        # Subsurface Air Defects
        for dx in (1.05, 1.95):
            ax.add_patch(
                patches.Rectangle(
                    (x0 + dx, y0 + 0.55),
                    0.55,
                    0.40,
                    facecolor="#FEF08A",
                    edgecolor="#B45309",
                    lw=1.2,
                    hatch="///",
                )
            )
            ax.text(
                x0 + dx + 0.275,
                y0 + 0.75,
                "Air\n(λ=0)",
                fontsize=6.5,
                fontweight="bold",
                ha="center",
                va="center",
                color="#78350F",
            )

        # Top Excitation Arrows
        for dx in (0.45, 1.2, 2.0, 2.8):
            ax.annotate(
                "",
                xy=(x0 + dx, y0 + H + 0.02),
                xytext=(x0 + dx, y0 + H + 0.34),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
            )
        ax.text(
            x0 + W / 2,
            y0 + H + 0.40,
            r"Top ($z=0$):  $-\lambda_z \frac{\partial T}{\partial z} = q_{\mathrm{ext}}(t) - h_{\mathrm{up}}(T - T_0)$",
            fontsize=7.5,
            fontweight="bold",
            color="#B91C1C",
            ha="center",
        )

        # Bottom Convection Arrows
        for dx in (0.75, 1.65, 2.55):
            ax.annotate(
                "",
                xy=(x0 + dx, y0 - 0.32),
                xytext=(x0 + dx, y0 - 0.02),
                arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.2),
            )
        ax.text(
            x0 + W / 2,
            y0 - 0.46,
            r"Bottom ($z=D$):  $-\lambda_z \frac{\partial T}{\partial z} = h_{\mathrm{low}}(T - T_0)$",
            fontsize=7.5,
            fontweight="bold",
            color="#0369A1",
            ha="center",
        )

        # Insulated Side Walls
        ax.text(
            x0 - 0.10,
            y0 + H / 2,
            "Adiabatic\n" + r"$\frac{\partial T}{\partial x}=0$",
            fontsize=7,
            ha="right",
            va="center",
            color="#334155",
        )
        ax.text(
            x0 + W + 0.10,
            y0 + H / 2,
            "Adiabatic\n" + r"$\frac{\partial T}{\partial x}=0$",
            fontsize=7,
            ha="left",
            va="center",
            color="#334155",
        )

        ax.set_xlim(0, 5.2)
        ax.set_ylim(0, 2.55)
        ax.axis("off")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _embed_bottom_equations(self, parent):
        """Bottom panel in right column: Governing PDE & Numerical Model Equations."""
        if self._try_load_custom_image(parent, "equations.png", max_w=470, max_h=175):
            return

        fig = Figure(figsize=(4.7, 1.65), dpi=100)
        fig.patch.set_facecolor("#FFFFFF")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#FFFFFF")

        ax.text(
            0.04,
            0.84,
            "2D Transient Heat Conduction:",
            fontsize=8,
            fontweight="bold",
            color="#0F172A",
            transform=ax.transAxes,
        )
        ax.text(
            0.52,
            0.66,
            r"$\frac{\partial T}{\partial t} = \alpha_x \frac{\partial^2 T}{\partial x^2} + \alpha_z \frac{\partial^2 T}{\partial z^2}$",
            fontsize=10.5,
            ha="center",
            color="#0F172A",
            transform=ax.transAxes,
        )
        ax.text(
            0.04,
            0.44,
            "Interface Flux Continuity:",
            fontsize=8,
            fontweight="bold",
            color="#0F172A",
            transform=ax.transAxes,
        )
        ax.text(
            0.52,
            0.27,
            r"$\lambda_1 \frac{\partial T_1}{\partial n} = \lambda_2 \frac{\partial T_2}{\partial n}$",
            fontsize=9.5,
            ha="center",
            color="#1E293B",
            transform=ax.transAxes,
        )
        ax.text(
            0.04,
            0.07,
            "Solver: Implicit Backward Euler (Sparse FDM) + Biased Mesh",
            fontsize=7.3,
            color="#475569",
            transform=ax.transAxes,
        )

        ax.axis("off")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _compute_f_max(self):
        """Computes maximum signal frequency f_max [Hz] for the active excitation mode."""
        mode = self.var_exc_mode.get().strip()
        if mode == "1":
            tau = float(self.var_tau.get())
            if tau <= 0:
                raise ValueError("tau must be > 0")
            return 1.0 / tau
        elif mode == "2":
            freq = float(self.var_freq.get())
            if freq <= 0:
                raise ValueError("freq must be > 0")
            return freq
        elif mode == "3":
            t_end = min(float(self.var_t_cutoff.get()), float(self.var_sim_time.get()))
            width = t_end - float(self.var_t_start.get())
            if width <= 0:
                raise ValueError("Heating width must be > 0")
            return 1.0 / width
        elif mode == "4":
            f0 = float(self.var_f0.get())
            f1 = float(self.var_f1.get())
            if f0 <= 0 or f1 <= 0:
                raise ValueError("f0 and f1 must be > 0")
            return max(f0, f1)
        raise ValueError("Invalid mode")

    def _update_shannon_badge(self):
        if self.lbl_shannon is None or not self.lbl_shannon.winfo_exists():
            return
        try:
            f_max = self._compute_f_max()
            dt_shannon = 1.0 / (2.0 * f_max)
            dt_rec = 1.0 / (20.0 * f_max)
            dt_val = float(self.var_dt.get())
            if dt_val <= 0:
                self.lbl_shannon.config(
                    text=f"✖ dt must be > 0  (Shannon limit: < {dt_shannon:.4g} s)",
                    foreground="#C62828",
                )
            elif dt_val >= dt_shannon:
                self.lbl_shannon.config(
                    text=f"✖ SHANNON VIOLATION: dt >= {dt_shannon:.4g} s (Recommended <= {dt_rec:.4g} s)",
                    foreground="#C62828",
                )
            elif dt_val > dt_rec:
                self.lbl_shannon.config(
                    text=f"⚠ Shannon OK (< {dt_shannon:.4g} s), but > {dt_rec:.4g} s may under-resolve peaks",
                    foreground="#EF6C00",
                )
            else:
                self.lbl_shannon.config(
                    text=f"✔ Optimal Resolution (Shannon < {dt_shannon:.4g} s | Recommended <= {dt_rec:.4g} s)",
                    foreground="#2E7D32",
                )
        except Exception:
            self.lbl_shannon.config(
                text="ℹ Enter positive excitation parameters to check Shannon limit",
                foreground="#555555",
            )

    def rebuild_dynamic_sections(self, use_defaults=False):
        try:
            nL = int(self.var_nL.get())
            nP = int(self.var_nP.get())
            nsD = int(self.var_nsD.get())
            if nL < 1 or nP < 1 or nsD < 1 or nsD > nL * nP:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid Dimensions",
                "Ensure nL >= 1, nP >= 1, and 1 <= nsD <= (nL * nP).",
            )
            return

        for child in self.scroll_frame.winfo_children():
            child.destroy()

        self._photo_refs.clear()
        self.lbl_shannon = None
        self.data_fields_container = None
        self.vid_fields_container = None
        self.x_lim_vars.clear()
        self.z_lim_vars.clear()
        self.grid_vars.clear()
        self.name_vars.clear()
        self.x_div_vars.clear()
        self.z_div_vars.clear()
        self.mat_widgets.clear()

        default_x_lim = ["17", "19", "21", "23"]
        default_z_lim = ["1.7", "2"]
        default_grid = [
            ["1", "1", "1", "1", "1"],
            ["2", "3", "2", "3", "2"],
            ["1", "1", "1", "1", "1"],
        ]
        default_x_div = ["22", "5", "5", "5", "22"]
        default_z_div = ["13", "3", "13"]
        default_mats = [
            ("1", "0.7172", "4.9075e-7", "0.7172", "4.9075e-7"),
            ("1", "0.2114", "1.5033e-7", "0.2114", "1.5033e-7"),
            ("1", "0", "0", "0", "0"),
        ]

        # ======================================================================
        # TWO-COLUMN UPPER BODY:
        #   LEFT  = Sections 2, 3, and 4
        #   RIGHT = Stacked Schema (Top) + Governing Equations (Bottom)
        # ======================================================================
        upper_split = ttk.Frame(self.scroll_frame)
        upper_split.pack(fill="x", pady=4)

        left_col = ttk.Frame(upper_split)
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 8))

        right_col = ttk.Frame(upper_split)
        right_col.pack(side="right", fill="y", anchor="n")

        # --- Right Column (Top): Domain & Boundary Conditions Schema ---
        schema_frame = ttk.LabelFrame(right_col, text="Physical Domain & Boundary Conditions", padding=4)
        schema_frame.pack(fill="x", pady=(0, 6))
        self._embed_top_schema(schema_frame)

        # --- Right Column (Bottom): Governing Equations ---
        eq_frame = ttk.LabelFrame(right_col, text="Governing Physical Model & Equations", padding=4)
        eq_frame.pack(fill="x")
        self._embed_bottom_equations(eq_frame)

        # --- Left Column: Section 2 (Physical Limiters) ---
        lim_frame = ttk.LabelFrame(left_col, text="2. Physical Limiters (Internal Coordinates)", padding=10)
        lim_frame.pack(fill="x", pady=(0, 5))

        ttk.Label(lim_frame, text="X-Limiters (0 < x < L):").grid(row=0, column=0, sticky="w", padx=5)
        x_lim_box = ttk.Frame(lim_frame)
        x_lim_box.grid(row=0, column=1, sticky="w")
        for i in range(nP - 1):
            val = default_x_lim[i] if (use_defaults and i < len(default_x_lim)) else ""
            v = tk.StringVar(value=val)
            self.x_lim_vars.append(v)
            r_idx, c_idx = divmod(i, 6)
            ttk.Entry(x_lim_box, textvariable=v, width=7).grid(row=r_idx, column=c_idx, padx=3, pady=2)

        ttk.Label(lim_frame, text="Z-Limiters (0 < z < D):").grid(row=1, column=0, sticky="w", padx=5, pady=(6, 0))
        z_lim_box = ttk.Frame(lim_frame)
        z_lim_box.grid(row=1, column=1, sticky="w", pady=(6, 0))
        for i in range(nL - 1):
            val = default_z_lim[i] if (use_defaults and i < len(default_z_lim)) else ""
            v = tk.StringVar(value=val)
            self.z_lim_vars.append(v)
            r_idx, c_idx = divmod(i, 6)
            ttk.Entry(z_lim_box, textvariable=v, width=7).grid(row=r_idx, column=c_idx, padx=3, pady=2)

        # --- Left Column: Section 3 (Subdomain Grid Map & Labels) ---
        sub_frame = ttk.LabelFrame(
            left_col,
            text="3. Sub-Domain Grid Assignment (1 to nsD) & Optional Labels",
            padding=10,
        )
        sub_frame.pack(fill="x", pady=5)

        grid_box = ttk.Frame(sub_frame)
        grid_box.pack(side="left", padx=5)
        for r in range(nL):
            row_vars = []
            for c in range(nP):
                val = (
                    default_grid[r][c]
                    if (use_defaults and r < len(default_grid) and c < len(default_grid[r]))
                    else "1"
                )
                v = tk.StringVar(value=val)
                row_vars.append(v)
                cell = ttk.Frame(grid_box)
                cell.grid(row=r, column=c, padx=4, pady=3)
                ttk.Label(cell, text=f"({r+1},{c+1})", font=("Segoe UI", 8)).pack()
                ttk.Entry(cell, textvariable=v, width=5, justify="center").pack()
            self.grid_vars.append(row_vars)

        names_box = ttk.Frame(sub_frame)
        names_box.pack(side="left", padx=20, anchor="n")
        ttk.Label(names_box, text="Denomination Labels (blank = default):").pack(anchor="w")
        for s in range(nsD):
            row_f = ttk.Frame(names_box)
            row_f.pack(fill="x", pady=2)
            ttk.Label(row_f, text=f"ID {s+1}:", width=6).pack(side="left")
            v = tk.StringVar(value="")
            self.name_vars.append(v)
            ttk.Entry(row_f, textvariable=v, width=18).pack(side="left")

        # --- Left Column: Section 4 (Spatial Discretization) ---
        mesh_frame = ttk.LabelFrame(left_col, text="4. Mesh Elements per Partition / Layer", padding=10)
        mesh_frame.pack(fill="x", pady=5)

        ttk.Label(mesh_frame, text="X-Divisions:").grid(row=0, column=0, sticky="w", padx=5)
        for i in range(nP):
            val = default_x_div[i] if (use_defaults and i < len(default_x_div)) else "10"
            v = tk.StringVar(value=val)
            self.x_div_vars.append(v)
            ttk.Entry(mesh_frame, textvariable=v, width=6).grid(row=0, column=i + 1, padx=3)
        ttk.Checkbutton(mesh_frame, text="Apply X-Bias", variable=self.var_x_bias).grid(
            row=0, column=nP + 1, padx=8
        )

        ttk.Label(mesh_frame, text="Z-Divisions:").grid(row=1, column=0, sticky="w", padx=5, pady=(6, 0))
        for i in range(nL):
            val = default_z_div[i] if (use_defaults and i < len(default_z_div)) else "10"
            v = tk.StringVar(value=val)
            self.z_div_vars.append(v)
            ttk.Entry(mesh_frame, textvariable=v, width=6).grid(row=1, column=i + 1, padx=3, pady=(6, 0))
        ttk.Checkbutton(mesh_frame, text="Apply Z-Bias", variable=self.var_z_bias).grid(
            row=1, column=nP + 1, padx=8, pady=(6, 0)
        )

        # ======================================================================
        # FULL-WIDTH LOWER SECTIONS (Sections 5 - 9)
        # ======================================================================
        mat_frame = ttk.LabelFrame(
            self.scroll_frame,
            text="5. Material Properties (Enter 0 for lambda & alpha if Sub-Domain is Air)",
            padding=10,
        )
        mat_frame.pack(fill="x", pady=5)

        for s in range(nsD):
            row_f = ttk.Frame(mat_frame)
            row_f.pack(fill="x", pady=3)
            d_mode, d_kx, d_ax, d_kz, d_az = (
                default_mats[s]
                if (use_defaults and s < len(default_mats))
                else ("1", "0.5", "1e-7", "0.5", "1e-7")
            )
            v_mode = tk.StringVar(value=d_mode)
            v_kx = tk.StringVar(value=d_kx)
            v_ax = tk.StringVar(value=d_ax)
            v_kz = tk.StringVar(value=d_kz)
            v_az = tk.StringVar(value=d_az)

            ttk.Label(row_f, text=f"Sub-Domain {s+1}:", width=13, font=("Segoe UI", 9, "bold")).pack(side="left")
            ttk.Radiobutton(row_f, text="Isotropic (1)", variable=v_mode, value="1").pack(side="left", padx=4)
            ttk.Radiobutton(row_f, text="Anisotropic (2)", variable=v_mode, value="2").pack(side="left", padx=4)

            ttk.Label(row_f, text="λ / λx:").pack(side="left", padx=(8, 2))
            ttk.Entry(row_f, textvariable=v_kx, width=9).pack(side="left")

            ttk.Label(row_f, text="α / αx:").pack(side="left", padx=(8, 2))
            ttk.Entry(row_f, textvariable=v_ax, width=11).pack(side="left")

            ttk.Label(row_f, text="λz (aniso):").pack(side="left", padx=(8, 2))
            ttk.Entry(row_f, textvariable=v_kz, width=9).pack(side="left")

            ttk.Label(row_f, text="αz (aniso):").pack(side="left", padx=(8, 2))
            ttk.Entry(row_f, textvariable=v_az, width=11).pack(side="left")

            self.mat_widgets.append((v_mode, v_kx, v_ax, v_kz, v_az))

        # --- Section 6: Simulation & Excitation Setup ---
        self.sim_frame = ttk.LabelFrame(
            self.scroll_frame,
            text="6. Simulation & Thermography Excitation Setup",
            padding=10,
        )
        self.sim_frame.pack(fill="x", pady=5)

        ttk.Checkbutton(
            self.sim_frame,
            text="Stop auto-fill here and switch to MANUAL console input for Sections 6–9",
            variable=self.var_manual_tail,
            command=self._toggle_tail_sections,
        ).pack(anchor="w", pady=(0, 6))

        self.tail_container = ttk.Frame(self.sim_frame)
        self.tail_container.pack(fill="x")

        gen_row = ttk.Frame(self.tail_container)
        gen_row.pack(fill="x", pady=3)

        ttk.Label(gen_row, text="Total Time [s]:").pack(side="left", padx=(0, 4))
        ttk.Entry(gen_row, textvariable=self.var_sim_time, width=8).pack(side="left", padx=(0, 12))

        ttk.Label(gen_row, text="Cut-off Time t_cutoff [s]:").pack(side="left", padx=(0, 4))
        ttk.Entry(gen_row, textvariable=self.var_t_cutoff, width=8).pack(side="left", padx=(0, 12))

        ttk.Label(gen_row, text="Peak Power P_max [W/m²]:").pack(side="left", padx=(0, 4))
        ttk.Entry(gen_row, textvariable=self.var_p_max, width=9).pack(side="left", padx=(0, 12))

        ttk.Label(gen_row, text="Initial Temp T0 [°C]:").pack(side="left", padx=(0, 4))
        ttk.Entry(gen_row, textvariable=self.var_T0, width=7).pack(side="left")

        mode_row = ttk.Frame(self.tail_container)
        mode_row.pack(fill="x", pady=(6, 3))

        ttk.Label(mode_row, text="Excitation Mode:", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 8))
        modes = [
            ("1 - Pulsed (PT)", "1"),
            ("2 - Lock-In (LIT)", "2"),
            ("3 - Step Heating (SHT)", "3"),
            ("4 - Freq. Modulated (FMT)", "4"),
        ]
        for label, val in modes:
            ttk.Radiobutton(
                mode_row,
                text=label,
                variable=self.var_exc_mode,
                value=val,
                command=self._render_excitation_params,
            ).pack(side="left", padx=6)

        self.exc_params_frame = ttk.Frame(self.tail_container)
        self.exc_params_frame.pack(fill="x", pady=4)
        self._render_excitation_params()

        dt_row = ttk.Frame(self.tail_container)
        dt_row.pack(fill="x", pady=(4, 2))

        ttk.Label(dt_row, text="Time Step dt [s]:", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 4))
        ttk.Entry(dt_row, textvariable=self.var_dt, width=9).pack(side="left", padx=(0, 10))

        self.lbl_shannon = ttk.Label(dt_row, text="", font=("Segoe UI", 9, "bold"))
        self.lbl_shannon.pack(side="left")
        self._update_shannon_badge()

        # --- Section 7: Optional Save Simulation Data (.npz) ---
        data_frame = ttk.LabelFrame(
            self.tail_container,
            text="7. Optional: Save Simulation Data (.npz into ./data/ folder)",
            padding=8,
        )
        data_frame.pack(fill="x", pady=5)

        ttk.Radiobutton(
            data_frame, text="Yes (1)", variable=self.var_save_data, value="1", command=self._toggle_output_fields
        ).pack(side="left", padx=5)
        ttk.Radiobutton(
            data_frame, text="No (2)", variable=self.var_save_data, value="2", command=self._toggle_output_fields
        ).pack(side="left", padx=5)
        ttk.Radiobutton(
            data_frame,
            text="MANUAL (Ask in console)",
            variable=self.var_save_data,
            value="MANUAL",
            command=self._toggle_output_fields,
        ).pack(side="left", padx=5)

        self.data_fields_container = ttk.Frame(data_frame)
        self.data_fields_container.pack(side="left", padx=(15, 0))

        ttk.Label(self.data_fields_container, text="Data File Name (without .npz):").pack(side="left", padx=(0, 5))
        ttk.Entry(self.data_fields_container, textvariable=self.var_data_name, width=26).pack(side="left")

        # --- Section 8: Post-Processing ---
        post_frame = ttk.LabelFrame(self.tail_container, text="8. Post-Processing Options", padding=8)
        post_frame.pack(fill="x", pady=5)

        ttk.Label(post_frame, text="Reflected/Absorbed Heat Scale Factor (0 <= scale <= 1):").pack(
            side="left", padx=5
        )
        ttk.Entry(post_frame, textvariable=self.var_q_scale, width=10).pack(side="left", padx=5)

        # --- Section 9: Optional Video Export (.mp4) ---
        vid_frame = ttk.LabelFrame(
            self.tail_container,
            text="9. Optional: Export Simulation Video (.mp4 into ./video/ folder)",
            padding=8,
        )
        vid_frame.pack(fill="x", pady=5)

        vid_top = ttk.Frame(vid_frame)
        vid_top.pack(fill="x")

        ttk.Radiobutton(
            vid_top, text="Yes (1)", variable=self.var_save_video, value="1", command=self._toggle_output_fields
        ).pack(side="left", padx=5)
        ttk.Radiobutton(
            vid_top, text="No (2)", variable=self.var_save_video, value="2", command=self._toggle_output_fields
        ).pack(side="left", padx=5)
        ttk.Radiobutton(
            vid_top,
            text="MANUAL (Ask in console)",
            variable=self.var_save_video,
            value="MANUAL",
            command=self._toggle_output_fields,
        ).pack(side="left", padx=5)

        self.vid_fields_container = ttk.Frame(vid_frame)
        self.vid_fields_container.pack(fill="x", pady=(6, 0))

        ttk.Label(self.vid_fields_container, text="Video File Name:").pack(side="left", padx=(5, 4))
        ttk.Entry(self.vid_fields_container, textvariable=self.var_video_name, width=22).pack(side="left", padx=(0, 12))

        ttk.Label(self.vid_fields_container, text="FPS (10–30):").pack(side="left", padx=(4, 2))
        ttk.Entry(self.vid_fields_container, textvariable=self.var_fps, width=5).pack(side="left", padx=(0, 10))

        ttk.Label(self.vid_fields_container, text="DPI (150–300):").pack(side="left", padx=(4, 2))
        ttk.Entry(self.vid_fields_container, textvariable=self.var_dpi, width=6).pack(side="left", padx=(0, 10))

        ttk.Label(self.vid_fields_container, text="Bitrate (2500–4000):").pack(side="left", padx=(4, 2))
        ttk.Entry(self.vid_fields_container, textvariable=self.var_bitrate, width=7).pack(side="left")

        self._toggle_tail_sections()

    def _toggle_output_fields(self):
        if self.var_manual_tail.get():
            return
        if self.data_fields_container is not None:
            d_state = "normal" if self.var_save_data.get() == "1" else "disabled"
            self._set_state_recursive(self.data_fields_container, d_state)
        if self.vid_fields_container is not None:
            v_state = "normal" if self.var_save_video.get() == "1" else "disabled"
            self._set_state_recursive(self.vid_fields_container, v_state)

    def _toggle_tail_sections(self):
        state = "disabled" if self.var_manual_tail.get() else "normal"
        self._set_state_recursive(self.tail_container, state)
        if state == "normal":
            self._toggle_output_fields()

    def _set_state_recursive(self, widget, state):
        for child in widget.winfo_children():
            try:
                child.configure(state=state)
            except tk.TclError:
                pass
            self._set_state_recursive(child, state)

    def _render_excitation_params(self):
        for child in self.exc_params_frame.winfo_children():
            child.destroy()

        mode = self.var_exc_mode.get()
        if mode == "1":
            ttk.Label(self.exc_params_frame, text="N_pulses:").pack(side="left", padx=(0, 4))
            ttk.Entry(self.exc_params_frame, textvariable=self.var_n_pulses, width=6).pack(side="left", padx=(0, 10))

            ttk.Label(self.exc_params_frame, text="First Pulse t_first [s]:").pack(side="left", padx=(0, 4))
            ttk.Entry(self.exc_params_frame, textvariable=self.var_t_first, width=8).pack(side="left", padx=(0, 10))

            ttk.Label(self.exc_params_frame, text="Pulse FWHM tau [s]:").pack(side="left", padx=(0, 4))
            ttk.Entry(self.exc_params_frame, textvariable=self.var_tau, width=8).pack(side="left", padx=(0, 10))

            ttk.Label(self.exc_params_frame, text="Dead Time t_dead [s] (if N_pulses > 1):").pack(
                side="left", padx=(0, 4)
            )
            ttk.Entry(self.exc_params_frame, textvariable=self.var_t_dead, width=8).pack(side="left")

        elif mode == "2":
            ttk.Label(self.exc_params_frame, text="Modulation Frequency f [Hz]:").pack(side="left", padx=(0, 4))
            ttk.Entry(self.exc_params_frame, textvariable=self.var_freq, width=10).pack(side="left")

        elif mode == "3":
            ttk.Label(self.exc_params_frame, text="Heating Start Time t_start [s]:").pack(side="left", padx=(0, 4))
            ttk.Entry(self.exc_params_frame, textvariable=self.var_t_start, width=10).pack(side="left")

        elif mode == "4":
            ttk.Label(self.exc_params_frame, text="Initial Freq f0 [Hz]:").pack(side="left", padx=(0, 4))
            ttk.Entry(self.exc_params_frame, textvariable=self.var_f0, width=9).pack(side="left", padx=(0, 12))

            ttk.Label(self.exc_params_frame, text="Final Freq f1 [Hz]:").pack(side="left", padx=(0, 4))
            ttk.Entry(self.exc_params_frame, textvariable=self.var_f1, width=9).pack(side="left")

        self._toggle_tail_sections()
        self._update_shannon_badge()

    def on_load_txt(self):
        filepath = filedialog.askopenfilename(
            initialdir=self.base_dir,
            title="Select Input Text File",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
        )
        if not filepath:
            return
        try:
            self.load_from_file(filepath, silent=False)
        except Exception as exc:
            messagebox.showerror("Load Error", f"Could not parse '{os.path.basename(filepath)}':\n{exc}")

    def load_from_file(self, filepath, silent=False):
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f if not line.startswith("#")]

        idx = 0

        def has_more():
            return idx < len(lines)

        def next_val():
            nonlocal idx
            if idx >= len(lines):
                raise ValueError("Unexpected end of file while reading geometry/material parameters.")
            val = lines[idx].strip()
            idx += 1
            return val

        L_val = next_val()
        D_val = next_val()
        nL = int(next_val())
        nP = int(next_val())

        x_lims = [next_val() for _ in range(nP - 1)]
        z_lims = [next_val() for _ in range(nL - 1)]

        nsD = int(next_val())
        grid_vals = [[next_val() for _ in range(nP)] for _ in range(nL)]
        names = [next_val() for _ in range(nsD)]

        x_divs = [next_val() for _ in range(nP)]
        x_bias = next_val() in ("1", "true", "True", "yes")
        z_divs = [next_val() for _ in range(nL)]
        z_bias = next_val() in ("1", "true", "True", "yes")

        mats = []
        for _ in range(nsD):
            mode_raw = next_val().lower()
            if mode_raw in ("1", "iso", "isotropic"):
                kx = next_val()
                ax = next_val()
                mats.append(("1", kx, ax, kx, ax))
            elif mode_raw in ("2", "aniso", "anisotropic"):
                kx = next_val()
                kz = next_val()
                ax = next_val()
                az = next_val()
                mats.append(("2", kx, ax, kz, az))
            else:
                raise ValueError(f"Invalid material mode '{mode_raw}'.")

        if not has_more() or lines[idx].strip() == "MANUAL":
            self.var_manual_tail.set(True)
        else:
            self.var_manual_tail.set(False)
            self.var_sim_time.set(next_val())
            exc_mode = next_val()
            self.var_exc_mode.set(exc_mode)
            self.var_t_cutoff.set(next_val())
            self.var_p_max.set(next_val())

            if exc_mode == "1":
                np_val = next_val()
                self.var_n_pulses.set(np_val)
                self.var_t_first.set(next_val())
                self.var_tau.set(next_val())
                if int(np_val) > 1:
                    self.var_t_dead.set(next_val())
            elif exc_mode == "2":
                self.var_freq.set(next_val())
            elif exc_mode == "3":
                self.var_t_start.set(next_val())
            elif exc_mode == "4":
                self.var_f0.set(next_val())
                self.var_f1.set(next_val())

            self.var_dt.set(next_val())
            self.var_T0.set(next_val())

            if has_more():
                s_data = next_val().strip()
                if s_data.upper() == "MANUAL":
                    self.var_save_data.set("MANUAL")
                elif s_data.lower() in ("1", "yes", "save"):
                    self.var_save_data.set("1")
                    if has_more():
                        self.var_data_name.set(next_val() or "simulation_results")
                else:
                    self.var_save_data.set("2")

            if has_more():
                q_val = next_val().strip()
                if q_val.upper() != "MANUAL":
                    self.var_q_scale.set(q_val)

            if has_more():
                s_vid = next_val().strip()
                if s_vid.upper() == "MANUAL":
                    self.var_save_video.set("MANUAL")
                elif s_vid.lower() in ("1", "yes", "save"):
                    self.var_save_video.set("1")
                    if has_more():
                        self.var_video_name.set(next_val() or "thermal_simulation_video")
                    if has_more():
                        self.var_fps.set(next_val())
                    if has_more():
                        self.var_dpi.set(next_val())
                    if has_more():
                        self.var_bitrate.set(next_val())
                else:
                    self.var_save_video.set("2")

        self.var_L.set(L_val)
        self.var_D.set(D_val)
        self.var_nL.set(str(nL))
        self.var_nP.set(str(nP))
        self.var_nsD.set(str(nsD))

        self.rebuild_dynamic_sections(use_defaults=False)

        for i, val in enumerate(x_lims):
            self.x_lim_vars[i].set(val)
        for i, val in enumerate(z_lims):
            self.z_lim_vars[i].set(val)

        for r in range(nL):
            for c in range(nP):
                self.grid_vars[r][c].set(grid_vals[r][c])

        for s, val in enumerate(names):
            self.name_vars[s].set(val)

        for i, val in enumerate(x_divs):
            self.x_div_vars[i].set(val)
        self.var_x_bias.set(x_bias)

        for i, val in enumerate(z_divs):
            self.z_div_vars[i].set(val)
        self.var_z_bias.set(z_bias)

        for s, (m, kx, ax, kz, az) in enumerate(mats):
            v_mode, v_kx, v_ax, v_kz, v_az = self.mat_widgets[s]
            v_mode.set(m)
            v_kx.set(kx)
            v_ax.set(ax)
            v_kz.set(kz)
            v_az.set(az)

        if not silent:
            messagebox.showinfo("Loaded", f"Loaded parameters from '{os.path.basename(filepath)}'.")

    def generate_inputs_txt(self, target_path=None):
        try:
            L = float(self.var_L.get())
            D = float(self.var_D.get())
            nL = int(self.var_nL.get())
            nP = int(self.var_nP.get())
            nsD = int(self.var_nsD.get())

            if L <= 0 or D <= 0 or nL <= 0 or nP <= 0 or nsD <= 0:
                raise ValueError("Dimensions and counts must be strictly positive.")

            x_lims = [float(v.get()) for v in self.x_lim_vars]
            z_lims = [float(v.get()) for v in self.z_lim_vars]

            grid_vals = []
            for r in range(nL):
                for c in range(nP):
                    g = int(self.grid_vars[r][c].get())
                    if not (1 <= g <= nsD):
                        raise ValueError(f"Grid cell ({r+1},{c+1}) must be between 1 and {nsD}.")
                    grid_vals.append(str(g))

            names = [v.get().strip() for v in self.name_vars]
            x_divs = [int(v.get()) for v in self.x_div_vars]
            z_divs = [int(v.get()) for v in self.z_div_vars]

            x_bias = "1" if self.var_x_bias.get() else "0"
            z_bias = "1" if self.var_z_bias.get() else "0"

            mat_lines = []
            for idx, (v_mode, v_kx, v_ax, v_kz, v_az) in enumerate(self.mat_widgets, start=1):
                mode = v_mode.get().strip()
                mat_lines.append(f"# Sub-Domain {idx}")
                mat_lines.append(mode)
                if mode == "1":
                    mat_lines.append(str(float(v_kx.get())))
                    mat_lines.append(str(float(v_ax.get())))
                else:
                    mat_lines.append(str(float(v_kx.get())))
                    mat_lines.append(str(float(v_kz.get())))
                    mat_lines.append(str(float(v_ax.get())))
                    mat_lines.append(str(float(v_az.get())))

            tail_lines = []
            if not self.var_manual_tail.get():
                sim_time = float(self.var_sim_time.get())
                exc_mode = self.var_exc_mode.get().strip()
                t_cutoff = float(self.var_t_cutoff.get())
                p_max = float(self.var_p_max.get())
                dt = float(self.var_dt.get())
                T0 = float(self.var_T0.get())

                if sim_time <= 0 or t_cutoff <= 0 or dt <= 0:
                    raise ValueError("Simulation time, cut-off time, and dt must be positive.")

                f_max = self._compute_f_max()
                dt_shannon = 1.0 / (2.0 * f_max)
                if dt >= dt_shannon:
                    raise ValueError(
                        f"Shannon Violation: dt = {dt} s must be strictly less than {dt_shannon:.4g} s."
                    )

                tail_lines.extend([
                    "# --- 9. SIMULATION & EXCITATION SETUP ---",
                    str(sim_time),
                    exc_mode,
                    str(t_cutoff),
                    str(p_max),
                ])

                if exc_mode == "1":
                    np_val = int(self.var_n_pulses.get())
                    t_first = float(self.var_t_first.get())
                    tau = float(self.var_tau.get())
                    if np_val < 1 or tau <= 0:
                        raise ValueError("N_pulses must be >= 1 and tau > 0.")
                    tail_lines.extend([str(np_val), str(t_first), str(tau)])
                    if np_val > 1:
                        tail_lines.append(str(float(self.var_t_dead.get())))
                elif exc_mode == "2":
                    tail_lines.append(str(float(self.var_freq.get())))
                elif exc_mode == "3":
                    tail_lines.append(str(float(self.var_t_start.get())))
                elif exc_mode == "4":
                    tail_lines.extend([str(float(self.var_f0.get())), str(float(self.var_f1.get()))])

                tail_lines.extend([
                    str(dt),
                    "# --- 10. INITIAL TEMPERATURE ---",
                    str(T0),
                    "# --- 11. DATA SAVE ---",
                ])

                s_data = self.var_save_data.get().strip()
                tail_lines.append(s_data)
                if s_data == "1":
                    tail_lines.append(self.var_data_name.get().strip() or "simulation_results")

                q_scale = float(self.var_q_scale.get())
                if not (0.0 <= q_scale <= 1.0):
                    raise ValueError("Reflection scale factor must be between 0 and 1.")

                tail_lines.extend([
                    "# --- 12. POST-PROCESSING SCALE FACTOR ---",
                    str(q_scale),
                    "# --- 13. VIDEO EXPORT ---",
                ])

                s_vid = self.var_save_video.get().strip()
                tail_lines.append(s_vid)
                if s_vid == "1":
                    v_name = self.var_video_name.get().strip() or "thermal_simulation_video"
                    fps = int(self.var_fps.get())
                    dpi = int(self.var_dpi.get())
                    bitrate = int(self.var_bitrate.get())
                    if not (10 <= fps <= 30) or not (150 <= dpi <= 300) or not (2500 <= bitrate <= 4000):
                        raise ValueError("Check video bounds: FPS (10-30), DPI (150-300), Bitrate (2500-4000).")
                    tail_lines.extend([v_name, str(fps), str(dpi), str(bitrate)])
            else:
                tail_lines.append("# --- 9. SWITCHING TO MANUAL CONSOLE INPUT FROM SIMULATION SETUP ---")

        except ValueError as exc:
            messagebox.showerror("Validation Error", f"Please check your inputs:\n{exc}")
            return False

        lines = [
            "# ==============================================================================",
            "# THERMO-SIMULATION FULL AUTO-INPUT FILE (Generated via GUI)",
            "# ==============================================================================",
            "# --- 1. DIMENSIONS ---",
            str(L),
            str(D),
            "# --- 2. SUB-DIVISIONS (nLayers, nPartitions) ---",
            str(nL),
            str(nP),
            "# --- 3. PHYSICAL LIMITS ---",
            *[str(x) for x in x_lims],
            *[str(z) for z in z_lims],
            "# --- 4. NUMBER OF SUB-DOMAINS ---",
            str(nsD),
            "# --- 5. SUB-DOMAIN GRID ASSIGNMENT ---",
            *grid_vals,
            "# --- 6. SUB-DOMAIN LABELS (Blank lines keep defaults) ---",
            *names,
            "# --- 7. MESH ELEMENTS & BIAS ---",
            *[str(x) for x in x_divs],
            x_bias,
            *[str(z) for z in z_divs],
            z_bias,
            "# --- 8. MATERIAL PROPERTIES ---",
            *mat_lines,
            *tail_lines,
        ]

        out_path = target_path or os.path.join(self.base_dir, "inputs.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return True

    def on_save_only(self):
        if self.generate_inputs_txt():
            messagebox.showinfo("Saved", "inputs.txt has been saved successfully.")

    def on_save_as(self):
        filepath = filedialog.asksaveasfilename(
            initialdir=self.base_dir,
            title="Save Input Preset As",
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt")],
        )
        if filepath and self.generate_inputs_txt(target_path=filepath):
            messagebox.showinfo("Saved", f"Saved preset to '{os.path.basename(filepath)}'.")

    def on_save_and_run(self):
        if self.generate_inputs_txt():
            self.should_run = True
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ThermoSetupGUI(root)
    root.mainloop()
    sys.exit(0 if app.should_run else 1)