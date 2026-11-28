# Program Thermographic testing simulator
# By AHMED BAOUCHI GRADUATE AEROSPACE AND M2 CNDM, FACULTY OF PHYSICS, UNIV. USTHB.
# ALL RIGHTS RESIRVED
import os
import numpy as np
import utilities as utl
import meshing as mesh
import excitation as ext
import data_save as sv
import post_processing as post
import video_save as video
import solver as sol
import auto_inputs as entry

input = entry.make_input_reader(sentinel="MANUAL")
base_dir = os.path.dirname(os.path.abspath(__file__))

print("=================================================================")
print("      2D ACTIVE THERMOGRAPHY NUMERICAL SIMULATOR (v4.0)          ")
print("=================================================================")
print("  Author  : [Your Name] — Master 2 (NDT / CND)")
print("  Model   : 2D Transient Heat Conduction (Implicit FDM / Sparse)")
print("  Modes   : Pulsed (PT) | Lock-In (LIT) | Step (SHT) | FMT")
print("-----------------------------------------------------------------")
print("  TIP     : Press Ctrl+C at any time to abort the simulation.")
print("=================================================================\n")

print('Give the length and depth (dimensions) of the domain')
L = float(input('The length [millimeters] (a positive number) = '))
D = float(input('The depth [millimeters] (a positive number) = '))

if L <= 0 or D <= 0:
    print('Definition Error: dimensions should be positive numbers')
    exit()

print(f'\nSuccessful Operation: Domain (Length = {L} [mm], Depth = {D} [mm])')
utl.nextstep()

print('# Domain subdivision:')
nL = int(input('Number of layers (with respect to depth) = '))
nP = int(input('Number of partitions (with respect to length) = '))

if nL <= 0 or nP <= 0:
    print('Definition Error: counts should be positive numbers')
    exit()

print(f'\nSuccessful Operation: Domain subdivision (nb_Layers = {nL}, nb_Partitions = {nP})')
utl.nextstep()

print('# Evaluation of the value of the physical limiters')
x_limiters = np.zeros(nP + 1)
z_limiters = np.zeros(nL + 1)
x_limiters[0], x_limiters[nP] = 0.0, L
z_limiters[0], z_limiters[nL] = 0.0, D

for i in range(1, nP):
    x_limiters[i] = utl.get_number(
        f"Give the {i + 1}th x-axis limiter point coordinate", x_limiters[i - 1], L, float
    )

for i in range(1, nL):
    z_limiters[i] = utl.get_number(
        f"Give the {i + 1}th z-axis limiter point coordinate", z_limiters[i - 1], D, float
    )

print('\nSuccessful Operation: Limiters evaluation')
utl.nextstep()

print('# Subdomains Definition:')
max_sD = nL * nP
nsD = utl.get_number('Give the number of subdomains', 0, max_sD + 1)

D_def = np.zeros((nL, nP), dtype=int)
print('\n# Define the subdomains using domain partitions:')
utl.draw_grid(nL, nP)

for i in range(nL):
    for j in range(nP):
        D_def[i, j] = utl.get_number_eq(f'({i + 1},{j + 1}) portion defines Sub-Domain:', 1, nsD, int)

utl.draw_color_grid(D_def)
print('\nSuccessful Operation: Sub-Domain definition')
utl.nextstep()

print('# Spatial Discretization Step:')
dev_num_x = np.zeros(nP, dtype=int)
dev_num_z = np.zeros(nL, dtype=int)

for i in range(nP):
    dev_num_x[i] = utl.get_number(
        f"Number of divisions x-axis Sub-domain {i + 1}: Between {x_limiters[i]} and {x_limiters[i + 1]} =",
        0,
        int(1e4),
    )

flag_bias_x = int(input('Would you like to apply a bias on X-axis (0: No / 1: Yes)? ')) == 1
x_coords = mesh.discretization(x_limiters, dev_num_x, flag_bias_x)

for i in range(nL):
    dev_num_z[i] = utl.get_number(
        f"Number of divisions z-axis Sub-domain {i + 1}: Between {z_limiters[i]} and {z_limiters[i + 1]} =",
        0,
        int(1e4),
    )

flag_bias_z = int(input('Would you like to apply a bias on Z-axis (0: No / 1: Yes)? ')) == 1
z_coords = mesh.discretization(z_limiters, dev_num_z, flag_bias_z)

print('\nSuccessful Operation: Domain Discretization')
mesh.plot_2d_mesh(x_coords, x_limiters, z_coords, z_limiters)
utl.nextstep()

print('Sub-Domains physical properties')
alpha = np.zeros((nsD, 2))  # Thermal diffusivity [m²/s]
lamda = np.zeros((nsD, 2))  # Thermal conductivity [W/(m·K)]

for i in range(nsD):
    print(f"\n--- Sub-Domain {i + 1} ---")
    while True:
        iso_choice = input("Is your domain isotropic (1) or anisotropic (2)? [1/2]: ").strip().lower()
        if iso_choice in ('1', 'iso', 'isotropic'):
            print('NOTE: If the sub-domain is air, enter 0 for both values.')
            k = float(input("  Enter thermal conductivity lambda [W/(m·K)]: "))
            a = float(input("  Enter thermal diffusivity alpha [m²/s]: "))
            lamda[i, :] = k
            alpha[i, :] = a
            break
        elif iso_choice in ('2', 'aniso', 'anisotropic'):
            kx = float(input("  Enter X-direction conductivity lambda_x [W/(m·K)]: "))
            kz = float(input("  Enter Z-direction conductivity lambda_z [W/(m·K)]: "))
            ax = float(input("  Enter X-direction diffusivity alpha_x [m²/s]: "))
            az = float(input("  Enter Z-direction diffusivity alpha_y [m²/s]: "))
            lamda[i, 0], lamda[i, 1] = kx, kz
            alpha[i, 0], alpha[i, 1] = ax, az
            break
        else:
            print("  Invalid choice. Please enter 1 for isotropic or 2 for anisotropic.")

print('\nSuccessful Operation: Sub-Domains Physical Properties Definition')
utl.nextstep()

print('# Simulation setup:')
simulation_time = float(input("Total simulation time simulation_time [s]: "))
time_step, time, power, excitation_mode = ext.generate_excitation_power(simulation_time)
idx_t = int(time.size)

print('# Initial conditions definition:')
T0 = float(input('Give the initial Temperature of the system (°C): '))
print('\nSuccessful Operation: Initial conditions definition')
utl.nextstep()

print('# Calculations Process Step:')
T = sol.run_thermal_simulation(
    x_coords=x_coords,
    z_coords=z_coords,
    x_limiters=x_limiters,
    z_limiters=z_limiters,
    D_def=D_def,
    lamda=lamda,
    alpha=alpha,
    T0=T0,
    L_mm=L,
    time_step=time_step,
    idx_t=idx_t,
    power=power,
)

print('\nSuccessful Operation: Calculations Completed')
utl.nextstep()

iso_choice = input("Would you like to save data to a file >> yes (1) or no (2)? [1/2]: ").strip().lower()
if iso_choice in ('1', 'yes', 'save'):
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    file_name = os.path.basename(input("  Enter the file name: ").strip()) or 'simulation_results'
    file_path = os.path.join(data_dir, file_name)

    extra_info = {
        "excitation_mode": excitation_mode,
        "excitation_power": power,
        "excitation_time": time,
        "simulation_time": simulation_time,
        "time_step": time_step,
    }
    sv.save_simulation_results(file_path, T, x_coords, z_coords, time_step, metadata=extra_info)

print('\nSuccessful Operation: Data Save')
utl.nextstep()

print('# Post Processing')
print('Give the scale of the reflected heat energy with respect to the heat absorbed')
q_ext_scale = utl.get_number_eq('Scale factor [default = 1] =', 0, 1, float)

post.interactive_thermal_viewer(T, x_coords, z_coords, time_step, T0, power, q_ext_scale)

print('\nSuccessful Operation: Post Processing')
utl.nextstep()

iso_choice = input("Would you like to save the simulation as video >> yes (1) or no (2)? [1/2]: ").strip().lower()
if iso_choice in ('1', 'yes', 'save'):
    video_dir = os.path.join(base_dir, "video")
    os.makedirs(video_dir, exist_ok=True)

    file_name = os.path.basename(input("  Enter the file name: ").strip()) or 'thermal_simulation_video'
    if not file_name.lower().endswith((".mp4", ".gif")):
        file_name += ".mp4"
    file_path = os.path.join(video_dir, file_name)

    print('Give the video parameters:')
    fps = utl.get_number_eq('FPS [default = 15] =', 10, 30, int)
    dpi = utl.get_number_eq('DPI [default = 200] =', 150, 300, int)
    bitrate = utl.get_number_eq('Bitrate [default = 2500] =', 2500, 4000, int)

    video.export_thermal_video(
        T, x_coords, z_coords, file_path, time_step, T0, power, q_ext_scale, fps, dpi, bitrate
    )

print('\n$ $ $ $ $ $ $ $')
print('§§§§§ END §§§§§')
print('$ $ $ $ $ $ $ $')
print('#################################################################')