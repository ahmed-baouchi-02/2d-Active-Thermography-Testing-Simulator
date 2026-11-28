import matplotlib.pyplot as plt
import numpy as np
import auto_inputs as entry

input = entry.make_input_reader(sentinel="MANUAL")


def generate_excitation_power(t_total):
  """
    Generates discrete temporal excitation power P(t) >= 0 for multi-pulse PT,
    LIT, SHT/LPT, and FMT with a global excitation cut-off time t_cutoff,
    while enforcing the Shannon-Nyquist sampling condition.
    """
  print("Select Thermography Excitation Type:")
  print("  1 - Pulsed Thermography (PT - Single or Multi-Pulse Train)")
  print("  2 - Lock-In Thermography (LIT)")
  print("  3 - Step Heating / Long Pulse Thermography (SHT / LPT)")
  print("  4 - Frequency Modulated Thermography (FMT)")

  choice = input("\nEnter choice (1-4): ").strip()

  # Common excitation cut-off time across all modes
  t_cutoff = float(
      input(
          "Excitation cut-off time t_cutoff [s] (enter >= T_total for no"
          " cut-off): "
      )
  )
  if t_cutoff <= 0:
    raise ValueError("Excitation cut-off time t_cutoff must be positive.")

  t_active_end = min(t_cutoff, t_total)

  # 1. Gather signal parameters first to determine f_max
  if choice == "1":
    mode_name = "Pulsed Thermography (PT)"
    p_max = float(input("Peak excitation power P_max [W or W/m²]: "))
    n_pulses = int(input("Number of pulses N_pulses: "))
    t_first = float(input("First pulse center time t_first [s]: "))
    tau = float(input("Single pulse duration (FWHM width) tau [s]: "))

    if n_pulses > 1:
      t_dead = float(
          input("Dead time (cooling interval) between pulses t_dead [s]: ")
      )
    else:
      t_dead = 0.0

    pulse_period = tau + t_dead
    min_required_time = t_first + (n_pulses - 1) * pulse_period + tau
    if t_active_end < min_required_time:
      print(
          f"Warning: Active excitation window ({t_active_end:.3f}s) is shorter"
          f" than full pulse train ({min_required_time:.3f}s). Later pulses"
          " will be cut off or clipped."
      )

    f_max = 1.0 / tau

  elif choice == "2":
    mode_name = "Lock-In Thermography (LIT)"
    p_max = float(input("Peak excitation power P_max [W or W/m²]: "))
    freq = float(input("Modulation frequency f [Hz]: "))
    f_max = freq

  elif choice == "3":
    mode_name = "Step Heating / Long Pulse Thermography (SHT/LPT)"
    p_max = float(input("Step power amplitude P_max [W or W/m²]: "))
    t_start = float(input("Heating start time t_start [s]: "))
    pulse_width = t_active_end - t_start
    if pulse_width <= 0:
      raise ValueError(
          "Heating duration (t_cutoff - t_start) must be positive."
      )
    f_max = 1.0 / pulse_width

  elif choice == "4":
    mode_name = "Frequency Modulated Thermography (FMT)"
    p_max = float(input("Modulation amplitude P_max [W or W/m²]: "))
    f0 = float(input("Initial frequency f0 [Hz]: "))
    f1 = float(input("Final frequency f1 [Hz]: "))
    f_max = max(f0, f1)

  else:
    raise ValueError(
        "Invalid selection. Please choose a number between 1 and 4."
    )

  # 2. Compute Shannon-Nyquist limit and resolution recommendation
  dt_shannon = 1.0 / (2.0 * f_max)
  dt_recommended = 1.0 / (20.0 * f_max)

  print(f"\n--- Sampling Criterion ({mode_name}) ---")
  print(f"Max signal frequency (f_max) : {f_max:.4g} Hz")
  print(f"Strict Shannon limit (dt_max): < {dt_shannon:.4g} s")
  print(
      f"Recommended for accuracy     : <= {dt_recommended:.4g} s (20 pts/pulse"
      " or cycle)"
  )

  # 3. Ask for dt and enforce Shannon condition
  while True:
    dt = float(input("\nEnter time step dt [s]: "))
    if dt <= 0:
      print("Error: dt must be strictly positive.")
    elif dt >= dt_shannon:
      print(
          f"Shannon Violation! dt = {dt} s >= {dt_shannon:.4g} s. Please enter a"
          " smaller dt."
      )
    else:
      if dt > dt_recommended:
        print(
            f"Note: Shannon satisfied, though dt > {dt_recommended:.4g} s may"
            " under-resolve peak amplitude."
        )
      else:
        print("Shannon condition and resolution check passed.")
      break

  # 4. Build time vector and compute excitation power
  t = np.arange(0.0, t_total + dt, dt)

  if choice == "1":
    sigma = tau / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    raw_signal = np.zeros_like(t)
    for k in range(n_pulses):
      t_center_k = t_first + k * pulse_period
      raw_signal += p_max * np.exp(-0.5 * ((t - t_center_k) / sigma) ** 2)
    power = np.maximum(0.0, raw_signal)

  elif choice == "2":
    # Unclipped non-negative modulated sine wave: oscillates smoothly between 0 and p_max
    power = 0.5 * p_max * (1.0 + np.sin(2.0 * np.pi * freq * t))

  elif choice == "3":
    raw_signal = np.where((t >= t_start) & (t <= t_cutoff), p_max, 0.0)
    power = np.maximum(0.0, raw_signal)

  elif choice == "4":
    chirp_duration = t_cutoff if t_cutoff < t_total else t_total
    phase = 2.0 * np.pi * (
        f0 * t + 0.5 * ((f1 - f0) / chirp_duration) * (t**2)
    )
    power = 0.5 * p_max * (1.0 + np.sin(phase))

  # Apply global excitation cut-off time across all modes
  power = np.where(t <= t_cutoff, power, 0.0)

  plt.figure(figsize=(9, 4), layout="constrained")
  plt.plot(t, power, color="crimson", linewidth=1.6)
  plt.fill_between(t, power, color="crimson", alpha=0.15)
  if t_cutoff < t_total:
    plt.axvline(
        t_cutoff,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label=f"Cut-off ({t_cutoff} s)",
    )
    plt.legend()
  plt.title(f"Discrete Excitation Power: {mode_name}", fontsize=13)
  plt.xlabel("Time t [s]", fontsize=11)
  plt.ylabel("Excitation Power P(t)", fontsize=11)
  plt.ylim(bottom=-0.05 * np.max(power) if np.max(power) > 0 else -0.1)
  plt.grid(True, linestyle="--", alpha=0.5)
  plt.show()

  return dt, t, power, mode_name