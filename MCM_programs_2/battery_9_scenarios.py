"""
Battery Discharge Profiles Across 9 Usage Scenarios
Comparative time-to-empty simulation using existing battery model structure.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from matplotlib import cm
import sys

sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    ScreenModel, CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, rk4_step, T_ambient
)

# ================================
# Scenario Definitions
# ================================

scenarios_config = {
    # Group 1 (Low Screen)
    "C1_Deep_Sleep": {
        "group": 1, "kappa_screen": 0.0, "L0": 0.0,
        "lambda_task": 0.05, "P_cpu_base": 0.5, "alpha_n": 0.1,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C2_Background_Audio": {
        "group": 1, "kappa_screen": 0.01, "L0": 0.0,
        "lambda_task": 0.5, "P_cpu_base": 1.0, "alpha_n": 0.2,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C3_Hotspot_Download": {
        "group": 1, "kappa_screen": 0.05, "L0": 0.0,
        "lambda_task": 2.0, "P_cpu_base": 1.5, "alpha_n": 2.5,
        "is_screen_always_on": False, "GPS_active": False,
    },

    # Group 2 (Med Screen)
    "C4_Offline_Reading": {
        "group": 2, "kappa_screen": 0.8, "L0": 0.6,
        "lambda_task": 0.1, "P_cpu_base": 0.8, "alpha_n": 0.0,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C5_Mixed_Baseline": {
        "group": 2, "kappa_screen": 1.0, "L0": 1.0,
        "lambda_task": 0.5, "P_cpu_base": 1.0, "alpha_n": 0.5,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C6_Video_Call": {
        "group": 2, "kappa_screen": 1.0, "L0": 1.0,
        "lambda_task": 1.5, "P_cpu_base": 2.0, "alpha_n": 2.0,
        "is_screen_always_on": False, "GPS_active": False,
    },

    # Group 3 (High Screen - Force Always On)
    "C7_Local_Video": {
        "group": 3, "kappa_screen": 1.0, "L0": 1.2,
        "lambda_task": 0.5, "P_cpu_base": 1.2, "alpha_n": 0.0,
        "is_screen_always_on": True, "GPS_active": False,
    },
    "C8_Live_Streaming": {
        "group": 3, "kappa_screen": 1.0, "L0": 1.2,
        "lambda_task": 1.5, "P_cpu_base": 1.8, "alpha_n": 2.0,
        "is_screen_always_on": True, "GPS_active": False,
    },
    "C9_Hardcore_Gaming": {
        "group": 3, "kappa_screen": 1.0, "L0": 1.5,
        "lambda_task": 3.0, "P_cpu_base": 3.5, "alpha_n": 1.5,
        "is_screen_always_on": True, "GPS_active": True,
    },
}

# ================================
# Baseline Parameters
# ================================

BASELINE = {
    "lambda_screen": 0.2,      # events/min
    "brightness_mean": 500.0,  # nits
    "brightness_std": 100.0,   # nits
    "lambda_bg_min": 0.005 / 60.0,  # /s
    "lambda_bg_max": 0.015 / 60.0,  # /s
    "M_bg": 12,
    "dt": 5.0,
    "t_max": 36 * 3600,
}


def run_single_simulation(config, seed=None):
    if seed is not None:
        np.random.seed(seed)

    dt = BASELINE["dt"]
    t_max = BASELINE["t_max"]
    n_steps = int(t_max / dt)
    t_array = np.arange(n_steps) * dt

    # Initialize models
    screen = ScreenModel()
    cpu = CPUModel()
    network = NetworkModel()
    background = BackgroundAppModel()
    gps = GPSModel()

    # Storage
    SOC_array = np.zeros(n_steps)
    SOH_array = np.zeros(n_steps)
    T_array = np.zeros(n_steps)

    SOC_array[0] = 1.0
    SOH_array[0] = 1.0
    T_array[0] = T_ambient

    # Scenario parameters
    kappa_screen = config["kappa_screen"]
    L0 = config["L0"]
    lambda_task = config["lambda_task"]
    P_cpu_base = config["P_cpu_base"]
    alpha_n = config["alpha_n"]
    is_screen_always_on = config.get("is_screen_always_on", False)
    GPS_active = config.get("GPS_active", False)

    lambda_screen = BASELINE["lambda_screen"] * kappa_screen
    brightness_mean = BASELINE["brightness_mean"] * L0
    brightness_std = BASELINE["brightness_std"] * L0
    lambda_bg_min = BASELINE["lambda_bg_min"] * lambda_task
    lambda_bg_max = BASELINE["lambda_bg_max"] * lambda_task

    for i in range(n_steps - 1):
        # Screen power
        if is_screen_always_on:
            P_screen = screen.alpha_s * screen.area * max(0, brightness_mean)
        else:
            P_screen = screen.generate_power(dt, lambda_screen, brightness_mean, brightness_std)

        # CPU power (deterministic load)
        target_load = np.clip(0.05 + 0.12 * lambda_task, 0.05, 1.0)
        P_cpu = P_cpu_base + cpu.generate_power(target_load, dt)

        # Network power
        P_network = network.generate_power(is_daytime=True) * (1.0 + alpha_n)

        # Background tasks (stochastic)
        P_bg = background.generate_power(dt, BASELINE["M_bg"], lambda_bg_min, lambda_bg_max)

        # GPS
        P_gps = gps.generate_power(t_array[i]) if GPS_active else 0.0

        # Total power + coupling
        P_total = P_screen + P_cpu + P_network + P_bg + P_gps
        P_total += compute_coupling_power(np.array([P_screen, P_cpu, P_network, P_bg, P_gps]))

        # RK4 step
        SOC_new, SOH_new = rk4_step(SOC_array[i], SOH_array[i], P_total, T_array[i], dt)
        SOC_array[i + 1] = SOC_new
        SOH_array[i + 1] = SOH_new
        T_array[i + 1] = update_temperature(T_array[i], P_total, dt)

        if SOC_array[i + 1] <= 0:
            SOC_array = SOC_array[: i + 2]
            t_array = t_array[: i + 2]
            break

    return t_array / 3600.0, SOC_array[: len(t_array)]


def average_runs(config, n_runs=10):
    # Print parameter set (required)
    print(
        f"Running {config['name']}: kappa_screen={config['kappa_screen']}, L0={config['L0']}, "
        f"lambda_task={config['lambda_task']}, P_cpu_base={config['P_cpu_base']}, "
        f"alpha_n={config['alpha_n']}, is_screen_always_on={config.get('is_screen_always_on', False)}, "
        f"GPS_active={config.get('GPS_active', False)}"
    )

    curves = []
    durations = []
    for r in range(n_runs):
        t_h, soc = run_single_simulation(config, seed=r)
        curves.append((t_h, soc))
        durations.append(t_h[-1])

    durations = np.array(durations)
    max_time = np.percentile(durations, 90)
    t_common = np.linspace(0, max_time, int(max_time * 20) + 1)

    soc_interp = []
    for t_h, soc in curves:
        f = interp1d(t_h, soc * 100, kind="linear", bounds_error=False, fill_value=(100, 0))
        soc_interp.append(f(t_common))

    soc_interp = np.array(soc_interp)
    soc_mean = np.mean(soc_interp, axis=0)

    return t_common, soc_mean, np.mean(durations)


def main():
    scenario_names = list(scenarios_config.keys())
    cmap = plt.colormaps.get_cmap("coolwarm").resampled(len(scenario_names))

    results = []

    plt.figure(figsize=(16, 9))

    for idx, name in enumerate(scenario_names):
        config = scenarios_config[name].copy()
        config["name"] = name

        t_common, soc_mean, mean_duration = average_runs(config, n_runs=10)
        results.append((name, mean_duration))

        color = cmap(idx)
        if config["group"] == 1:
            linestyle = "--"
            linewidth = 1.6
        elif config["group"] == 2:
            linestyle = "-"
            linewidth = 2.0
        else:
            linestyle = "-"
            linewidth = 2.5

        plt.plot(t_common, soc_mean, color=color, linestyle=linestyle, linewidth=linewidth)

        # Annotate line end
        end_x = t_common[-1]
        end_y = soc_mean[-1]
        plt.text(
            end_x + 0.05, end_y,
            f"{name}: {mean_duration:.1f}h",
            fontsize=9, color=color, va="center"
        )

    plt.title("Battery Discharge Profiles Across 9 Usage Scenarios", fontsize=15, fontweight="bold")
    plt.xlabel("Time (Hours)", fontsize=12, fontweight="bold")
    plt.ylabel("SOC (%)", fontsize=12, fontweight="bold")
    plt.ylim(-2, 105)
    plt.grid(True, alpha=0.2, linestyle="--")

    output_path = "d:/AAAStudying/2025-2026/MCM/MCM_programs/battery_9_scenarios.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()

    print("\nScenario Name | Duration (h)")
    print("-" * 35)
    for name, duration in results:
        print(f"{name:<20} | {duration:>7.2f}")

    print(f"\n✓ Plot saved: {output_path}")


if __name__ == "__main__":
    main()
