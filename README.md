# 2D Active Thermography Numerical Simulator

A modular Python finite-difference simulation suite for modeling **2D transient heat transfer in multi-layered, heterogeneous, and defective structures** under Active Infrared Thermography (IRT) excitation.

---

## Author & Academic Context

* **Author:** BAOUCHI Ahmed
* **Academic Level:** Master 2 (M2) Student — Non-Destructive Testing (NDT / CND) and Graduate Aerospace Engineer
* **Institution / Department:** USTHB, Bab Ezzouar, Algeria / Physics of Materials Department
* **Project / Course:** Numerical Simulation for NDT (`PW Thermal NDT Project`)
* **Email Address:** ahmedbaouchi95@gmail.com
* **Version:** 4.0

---

## 1. Physical Hypotheses & Mathematical Models

<div align="center">
  <img src="model_schematic.png" alt="Schematic representation of the physical problem" width="75%" />
  <br />
  <sub><em>Schematic representation of the physical problem</em></sub>
</div>

### 1.1 Governing Equation (2D Transient Heat Conduction)

The domain $\Omega = [0, L] \times [0, D]$ is modeled as a 2D rectangular cross-section (width $X$, depth $Z$) partitioned into $n_L$ horizontal layers and $n_P$ vertical partitions. Each sub-domain represents an isotropic solid, an orthotropic/anisotropic solid, or an internal air-filled defect (void/delamination).

Within each homogeneous sub-domain, transient heat diffusion without internal volumetric heat sources is governed by:

$$
\frac{\partial T}{\partial t} = \alpha_x \frac{\partial^2 T}{\partial x^2} + \alpha_z \frac{\partial^2 T}{\partial z^2}
$$

where $T(x,z,t)$ is temperature $[^{\circ}\text{C}]$ and $\alpha_x, \alpha_z$ are the directional thermal diffusivities $[\text{m}^2/\text{s}]$.

### 1.2 Boundary & Interface Conditions

* **Top Surface ($z = 0$ — Inspected Face):** Subjected to external optical/thermal excitation $q_{\text{ext}}(t)$ and natural convection cooling with the ambient environment at $T_0$:

$$
-\lambda_z \left.\frac{\partial T}{\partial z}\right|_{z=0} = q_{\text{ext}}(t) - h_{\text{up}}(T)\,(T - T_0)
$$

* **Bottom Surface ($z = D$ — Back Face):** Natural convection exchange with ambient air at $T_0$:

$$
-\lambda_z \left.\frac{\partial T}{\partial z}\right|_{z=D} = h_{\text{low}}(T)\,(T - T_0)
$$

* **Lateral Walls ($x = 0$ and $x = L$):** Insulated (adiabatic) boundaries:

$$
\left.\frac{\partial T}{\partial x}\right|_{x=0} = 0, \qquad \left.\frac{\partial T}{\partial x}\right|_{x=L} = 0
$$

* **Internal Sub-Domain Interfaces:** Continuity of temperature and normal conductive heat flux across material boundaries:

$$
\lambda_{z,1} \frac{\partial T_1}{\partial z} = \lambda_{z,2} \frac{\partial T_2}{\partial z}, \qquad \lambda_{x,1} \frac{\partial T_1}{\partial x} = \lambda_{x,2} \frac{\partial T_2}{\partial x}
$$

### 1.3 Natural Convection & Temperature-Dependent Air Model

* **Convection Correlations (`convection.py`):** Natural convection coefficients $h_{\text{up}}$ and $h_{\text{low}}$ are computed dynamically at each surface node from dimensionless Grashof ($Gr$) and Prandtl ($Pr$) numbers:
  * Upper heated horizontal plate: $Nu = 0.54\,(Gr \cdot Pr)^{0.25}$ (laminar, $Gr \cdot Pr \le 8 \times 10^6$) or $Nu = 0.15\,(Gr \cdot Pr)^{0.33}$ (turbulent).
  * Lower horizontal plate: $Nu = 0.27\,(Gr \cdot Pr)^{0.25}$.
* **Air-Filled Defects (`air_properties.py`):** Any sub-domain defined with $\lambda = 0$ is automatically treated as an air cavity whose dynamic viscosity $\mu(T)$, thermal conductivity $\lambda_{\text{air}}(T)$, specific heats $c_p(T), c_v(T)$, and diffusivity $\alpha_{\text{air}}(T)$ update dynamically at every time step based on local cell temperature.

### 1.4 Numerical Discretization & Solver (`meshing.py`, `solver.py`)

* **Non-Uniform Biased Mesh:** Spatial discretization supports uniform grids or smooth geometric step-size grading (`bias = True`) solved via Brent's root-finding method (`scipy.optimize.brentq`) to cluster nodes around thin layers and subsurface defects.
* **Implicit Time Integration:** Discretized using a first-order **Backward Euler implicit finite-difference scheme** on non-uniform stencils, assembled into a sparse Compressed Sparse Column (`scipy.sparse.csc_matrix`) linear system $\mathbf{A}\mathbf{U}^{k+1} = \mathbf{B}^k$. When no temperature-dependent air domains are present, $\mathbf{A}$ is LU-factorized once (`spla.factorized`) for rapid time-stepping.

### 1.5 Active Thermography Excitation Laws (`excitation.py`)

All excitation waveforms enforce $P(t) \ge 0$, apply a global cut-off time $t_{\text{cutoff}}$, and validate the **Nyquist–Shannon sampling criterion** ($\Delta t < \frac{1}{2 f_{\max}}$, with $\Delta t \le \frac{1}{20 f_{\max}}$ recommended):

| Mode | Excitation Law $P(t)$ for $t \le t_{\text{cutoff}}$ | Characteristic Frequency $f_{\max}$ |
| :--- | :--- | :--- |
| **1. Pulsed (PT)** | $\sum_{k=0}^{N-1} P_{\max} \exp\!\left(-\frac{1}{2}\left(\frac{t - (t_{\text{first}} + k(\tau + t_{\text{dead}}))}{\sigma}\right)^2\right)$ | $1 / \tau$ |
| **2. Lock-In (LIT)** | $\frac{1}{2} P_{\max} \left[1 + \sin(2\pi f t)\right]$ | $f$ |
| **3. Step Heating (SHT)** | $P_{\max}$ for $t_{\text{start}} \le t \le t_{\text{cutoff}}$, else $0$ | $1 / (t_{\text{cutoff}} - t_{\text{start}})$ |
| **4. Freq. Modulated (FMT)** | $\frac{1}{2} P_{\max} \left[1 + \sin\!\left(2\pi \left(f_0 t + \frac{f_1 - f_0}{2 T_{\text{chirp}}} t^2\right)\right)\right]$ | $\max(f_0, f_1)$ |

### 1.6 Post-Processing & Phase-Contrast Analysis (`post_processing.py`)

* **Surface Black-Body Radiative Flux:**

$$
q''_{\text{BB}}(x, t) = \sigma \left(T(x, z_{\text{surf}}, t)^4 - T_{\text{ref}}^4\right), \quad \sigma = 5.670374 \times 10^{-8}\ \text{W}/(\text{m}^2\cdot\text{K}^4)
$$

* **Instantaneous Phase Shift ($\Delta\phi$):** Computed via the discrete Hilbert analytic signal $\mathcal{H}\{\cdot\}$ between the upper-surface radiative response $q''_{\text{top}}(x, t)$ and the absorbed excitation reference $k_{\text{abs}} \cdot q_{\text{ext}}(t)$:

$$
\Delta\phi(x, t) = \arg\!\left(Z_{\text{top}}(x, t) \cdot Z_{\text{ext}}^*(t)\right) \in [-180^\circ, +180^\circ]
$$

---

## 2. Program Variables & Parameters Reference

| Variable | Symbol | Unit | Description |
| :--- | :---: | :---: | :--- |
| `L` | $L$ | $\text{mm}$ | Total horizontal width of the 2D domain ($X$-axis) |
| `D` | $D$ | $\text{mm}$ | Total depth / thickness of the 2D domain ($Z$-axis) |
| `nL`, `nP` | $n_L, n_P$ | $-$ | Number of depth layers ($Z$) and width partitions ($X$) |
| `x_limiters` | $x_i$ | $\text{mm}$ | Internal vertical partition coordinates ($0 < x_i < L$) |
| `z_limiters` | $z_j$ | $\text{mm}$ | Internal horizontal layer coordinates ($0 < z_j < D$) |
| `nsD` | $N_{\text{sD}}$ | $-$ | Total number of distinct material sub-domains ($1 \le N_{\text{sD}} \le n_L n_P$) |
| `D_def` | $\mathbf{D}$ | $-$ | $n_L \times n_P$ integer matrix mapping grid blocks to material IDs |
| `dev_num_x`, `dev_num_z` | $N_x, N_z$ | $-$ | Number of finite-difference elements per partition/layer |
| `flag_bias_x`, `flag_bias_z` | $-$ | `bool` | Enables geometric mesh grading toward the finest sub-domain |
| `lamda` | $\lambda_x, \lambda_z$ | $\text{W}/(\text{m}\cdot\text{K})$ | Directional thermal conductivity (`0` denotes an air pocket) |
| `alpha` | $\alpha_x, \alpha_z$ | $\text{m}^2/\text{s}$ | Directional thermal diffusivity (`0` denotes an air pocket) |
| `simulation_time` | $T_{\text{total}}$ | $\text{s}$ | Total simulated physical duration |
| `time_step` | $\Delta t$ | $\text{s}$ | Discrete solver time step (validated against Shannon limit) |
| `T0` | $T_0$ | $^{\circ}\text{C}$ | Uniform initial temperature and ambient reference temperature |
| `q_ext_scale` | $k_{\text{abs}}$ | $[-]$ | Scaling factor ($0 \le k_{\text{abs}} \le 1$) for effective absorbed excitation |
| `T` | $T(x,z,t)$ | $^{\circ}\text{C}$ | Output 3D temperature field of shape `(idx_x, idx_z, idx_t)` |

---

## 3. Project Architecture & File Structure

```text
Program/
├── main_program.py          # Main simulation workflow orchestrator
├── setup_gui.py             # Tkinter GUI builder for generating/editing inputs.txt
├── run_gui.bat              # Windows launcher: opens GUI -> executes main_program.py
├── run.bat                  # Windows launcher: runs inputs.txt directly
├── inputs.txt               # Sequential auto-input configuration file
├── auto_inputs.py           # Hybrid stdin/console reader supporting # comments & MANUAL
│
├── solver.py                # Pre-computed topology & sparse linear system solver
├── meshing.py               # Uniform & geometrically biased 1D/2D mesh generator
├── excitation.py            # PT, LIT, SHT, FMT signal generator & Shannon check
├── air_properties.py        # Temperature-dependent thermophysical air correlations
├── convection.py            # Natural convection heat flux boundary models
├── post_processing.py       # 6-panel interactive viewer & Hilbert phase-shift engine
├── video_save.py            # Fast MP4 / GIF animation exporter
├── data_save.py             # Compressed .npz + JSON metadata exporter
├── data_load.py             # Saved simulation loader
├── utilities.py             # Input validation & terminal grid visualization helpers
│
├── model_schematic.png      # Schematic diagram of the 2D physical model
├── data/                    # Auto-created directory for saved .npz results
└── video/                   # Auto-created directory for exported .mp4 / .gif videos
```

---

## 4. Installation & Requirements

### Prerequisites

* **Python 3.9+** (Anaconda distribution recommended on Windows)
* Required packages:

```bash
pip install numpy scipy matplotlib
```

* **FFmpeg** (required only for `.mp4` video export; `.gif` export uses Pillow):

```bash
conda install -c conda-forge ffmpeg
```

---

## 5. How to Use the Program

You can run the simulator using **two workflows** depending on your preference:

### Method A: Graphical Setup Builder (Recommended)

1. Double-click **`run_gui.bat`** (or run `python setup_gui.py`).
2. Configure domain dimensions, internal limiters, the $(n_L \times n_P)$ sub-domain grid map, mesh divisions, material properties, excitation parameters (with live Shannon–Nyquist check), and output options.
   * *Tip:* Check **"Stop auto-fill here and switch to MANUAL console input"** if you want to enter simulation or video parameters interactively after inspecting the mesh.
3. Click **"Save & Run Simulation"**. The GUI writes `inputs.txt` and automatically starts the solver in the terminal.

### Method B: Pure Terminal Mode

* **Pure Interactive Mode:** Double-click **`run.bat`** to run `python main_program.py` directly in your terminal without piping a file.
* **Recommendation:** For first-time use of the program, it is recommended to run this mode so the user can better understand the program setup and interaction.

### Interactive Post-Processing Controls

When the **6-Panel Interactive Thermal Viewer** opens at the end of a run:

* **Spacebar** or **Right Arrow (`→`):** Advance to the next time step.
* **Left Arrow (`←`):** Step backward to the previous time step.
* **Close the viewer window** to proceed to automatic `.mp4` video export (if enabled).

---

## 6. Citation

If you use this software or methodology in your coursework, reports, or research, please cite it as:

```bibtex
@software{baouchi2026_2d-Active-Thermography-Testing-Simulator,
  author  = {Baouchi, Ahmed},
  title   = {2D Active Thermography Numerical Simulator},
  year    = {2026},
  url     = {https://github.com/ahmed-baouchi-02/2d-Active-Thermography-Testing-Simulator/},
  note    = {Finite-difference transient heat conduction solver with PT, LIT, SHT, and FMT excitation and Hilbert phase-shift analysis}
}
```
