"""
Unified Battery Discharge Profiles: Day/Night + 9 Usage Scenarios
All 11 curves as Gradient Fan charts with different colors on one plot
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import sys

sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    ScreenModel, CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, rk4_step, T_ambient, E_max
)

# ================================
# 9 Usage Scenarios
# ================================

scenarios_config = {
    "C1_Deep_Sleep": {
        "kappa_screen": 0.0, "L0": 0.0,
        "lambda_task": 0.05, "P_cpu_base": 0.5, "alpha_n": 0.1,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C2_Background_Audio": {
        "kappa_screen": 0.01, "L0": 0.0,
        "lambda_task": 0.5, "P_cpu_base": 1.0, "alpha_n": 0.2,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C3_Hotspot_Download": {
        "kappa_screen": 0.05, "L0": 0.0,
        "lambda_task": 2.0, "P_cpu_base": 1.5, "alpha_n": 2.5,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C4_Offline_Reading": {
        "kappa_screen": 0.8, "L0": 0.6,
        "lambda_task": 0.1, "P_cpu_base": 0.8, "alpha_n": 0.0,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C5_Mixed_Baseline": {
        "kappa_screen": 1.0, "L0": 1.0,
        "lambda_task": 0.5, "P_cpu_base": 1.0, "alpha_n": 0.5,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C6_Video_Call": {
        "kappa_screen": 1.0, "L0": 1.0,
        "lambda_task": 1.5, "P_cpu_base": 2.0, "alpha_n": 2.0,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C7_Local_Video": {
        "kappa_screen": 1.0, "L0": 1.2,
        "lambda_task": 0.5, "P_cpu_base": 1.2, "alpha_n": 0.0,
        "is_screen_always_on": True, "GPS_active": False,
    },
    "C8_Live_Streaming": {
        "kappa_screen": 1.0, "L0": 1.2,
        "lambda_task": 1.5, "P_cpu_base": 1.8, "alpha_n": 2.0,
        "is_screen_always_on": True, "GPS_active": False,
    },
    "C9_Hardcore_Gaming": {
        "kappa_screen": 1.0, "L0": 1.5,
        "lambda_task": 3.0, "P_cpu_base": 3.5, "alpha_n": 1.5,
        "is_screen_always_on": True, "GPS_active": True,
    },
}

# ================================
# Baseline Parameters
# ================================

BASELINE_SCENARIO = {
    "lambda_screen": 0.2,      # events/min
    "brightness_mean": 500.0,  # nits
    "brightness_std": 100.0,   # nits
    "lambda_bg_min": 0.005 / 60.0,  # /s
    "lambda_bg_max": 0.015 / 60.0,  # /s
    "M_bg": 12,
    "dt": 1.0,
    "t_max": 48 * 3600,
}

BASELINE_DAYTIME = {
    "scenario": "day",
    "lambda_screen": 0.2 / 60,
    "brightness_mean": 500,
    "brightness_std": 100,
    "lambda_bg_min": 0.005 / 60.0,
    "lambda_bg_max": 0.015 / 60.0,
    "M_bg": 12,
    "cpu_base": 0.65,
    "dt": 1.0,
    "t_max": 48 * 3600,
}

BASELINE_NIGHTTIME = {
    "scenario": "night",
    "lambda_screen": 0.05 / 60,
    "brightness_mean": 100,
    "brightness_std": 30,
    "lambda_bg_min": 0.002 / 60.0,
    "lambda_bg_max": 0.008 / 60.0,
    "M_bg": 8,
    "cpu_base": 0.5,
    "dt": 1.0,
    "t_max": 48 * 3600,
}


def run_single_simulation_scenario(config, seed=None):
    """Run one scenario (C1-C9)"""
    if seed is not None:
        np.random.seed(seed)

    dt = BASELINE_SCENARIO["dt"]
    t_max = BASELINE_SCENARIO["t_max"]
    n_steps = int(t_max / dt)
    t_array = np.arange(n_steps) * dt

    screen = ScreenModel()
    cpu = CPUModel()
    network = NetworkModel()
    background = BackgroundAppModel()
    gps = GPSModel()

    SOC_array = np.zeros(n_steps)
    SOH_array = np.zeros(n_steps)
    T_array = np.zeros(n_steps)

    SOC_array[0] = 1.0
    SOH_array[0] = 1.0
    T_array[0] = T_ambient

    kappa_screen = config["kappa_screen"]
    L0 = config["L0"]
    lambda_task = config["lambda_task"]
    P_cpu_base = config["P_cpu_base"]
    alpha_n = config["alpha_n"]
    is_screen_always_on = config.get("is_screen_always_on", False)
    GPS_active = config.get("GPS_active", False)

    lambda_screen = BASELINE_SCENARIO["lambda_screen"] * kappa_screen
    brightness_mean = BASELINE_SCENARIO["brightness_mean"] * L0
    brightness_std = BASELINE_SCENARIO["brightness_std"] * L0
    lambda_bg_min = BASELINE_SCENARIO["lambda_bg_min"] * lambda_task
    lambda_bg_max = BASELINE_SCENARIO["lambda_bg_max"] * lambda_task

    # SOC acceleration factor (same as monte_carlo)
    soc_accel_k = 0.6
    soc_accel_gamma = 1.6
    soc_factor_min = 0.70
    soc_factor_max = 1.45

    for i in range(n_steps - 1):
        if is_screen_always_on:
            P_screen = screen.alpha_s * screen.area * max(0, brightness_mean)
        else:
            P_screen = screen.generate_power(dt, lambda_screen, brightness_mean, brightness_std)

        target_load = np.clip(0.05 + 0.12 * lambda_task, 0.05, 1.0)
        P_cpu = P_cpu_base + cpu.generate_power(target_load, dt)

        P_network = network.generate_power(is_daytime=True) * (1.0 + alpha_n)

        P_bg = background.generate_power(dt, BASELINE_SCENARIO["M_bg"], lambda_bg_min, lambda_bg_max)

        P_gps = gps.generate_power(t_array[i]) if GPS_active else 0.0

        P_total = P_screen + P_cpu + P_network + P_bg + P_gps
        P_total += compute_coupling_power(np.array([P_screen, P_cpu, P_network, P_bg, P_gps]))

        # Apply SOC acceleration
        soc_factor = 1.0 + soc_accel_k * ((1.0 - SOC_array[i])**soc_accel_gamma - (0.5**soc_accel_gamma))
        soc_factor = np.clip(soc_factor, soc_factor_min, soc_factor_max)
        P_total_effective = P_total * soc_factor

        SOC_new, SOH_new = rk4_step(SOC_array[i], SOH_array[i], P_total_effective, T_array[i], dt)
        SOC_array[i + 1] = SOC_new
        SOH_array[i + 1] = SOH_new
        T_array[i + 1] = update_temperature(T_array[i], P_total, dt)

        if SOC_array[i + 1] <= 0:
            SOC_array = SOC_array[: i + 2]
            t_array = t_array[: i + 2]
            break

    return t_array / 3600.0, SOC_array[: len(t_array)]


def run_single_simulation_daytime(seed=None):
    """Run daytime scenario (from monte_carlo_1000_runs logic)"""
    if seed is not None:
        np.random.seed(seed)

    dt = BASELINE_DAYTIME["dt"]
    t_max = BASELINE_DAYTIME["t_max"]
    n_steps = int(t_max / dt)
    t_array = np.arange(n_steps) * dt

    screen = ScreenModelLognormal()
    cpu = CPUModel()
    network = NetworkModel()
    background = BackgroundAppModel()
    gps = GPSModel()

    SOC_array = np.zeros(n_steps)
    SOH_array = np.zeros(n_steps)
    T_array = np.zeros(n_steps)

    SOC_array[0] = 1.0
    SOH_array[0] = 1.0
    T_array[0] = T_ambient

    lambda_screen = BASELINE_DAYTIME["lambda_screen"]
    brightness_mean = BASELINE_DAYTIME["brightness_mean"]
    brightness_std = BASELINE_DAYTIME["brightness_std"]
    lambda_bg_min = BASELINE_DAYTIME["lambda_bg_min"]
    lambda_bg_max = BASELINE_DAYTIME["lambda_bg_max"]
    cpu_base = BASELINE_DAYTIME["cpu_base"]

    # SOC acceleration
    soc_accel_k = 0.6
    soc_accel_gamma = 1.6
    soc_factor_min = 0.70
    soc_factor_max = 1.45

    for i in range(n_steps - 1):
        P_screen = screen.generate_power(dt, lambda_screen, brightness_mean, brightness_std)

        P_cpu_coupling = 0.8 * P_screen
        P_cpu_noise = np.random.normal(0, 0.1)
        P_cpu = max(0, cpu_base + P_cpu_coupling + P_cpu_noise)

        P_network = max(0, 0.2 + np.random.normal(0, 0.05))

        P_bg = background.generate_power(dt, BASELINE_DAYTIME["M_bg"], lambda_bg_min, lambda_bg_max)

        P_gps = gps.generate_power(t_array[i])

        P_total = P_screen + P_cpu + P_network + P_bg + P_gps
        P_total += compute_coupling_power(np.array([P_screen, P_cpu, P_network, P_bg, P_gps]))

        soc_factor = 1.0 + soc_accel_k * ((1.0 - SOC_array[i])**soc_accel_gamma - (0.5**soc_accel_gamma))
        soc_factor = np.clip(soc_factor, soc_factor_min, soc_factor_max)
        P_total_effective = P_total * soc_factor

        SOC_new, SOH_new = rk4_step(SOC_array[i], SOH_array[i], P_total_effective, T_array[i], dt)
        SOC_array[i + 1] = SOC_new
        SOH_array[i + 1] = SOH_new
        T_array[i + 1] = update_temperature(T_array[i], P_total, dt)

        if SOC_array[i + 1] <= 0:
            SOC_array = SOC_array[: i + 2]
            t_array = t_array[: i + 2]
            break

    return t_array / 3600.0, SOC_array[: len(t_array)]


class ScreenModelLognormal:
    """Same as monte_carlo: LOGNORMAL duration"""
    def __init__(self, alpha_s=0.025, screen_area=0.4):
        self.alpha_s = alpha_s
        self.area = screen_area
        self.is_on = False
        self.remaining_duration = 0
        self.current_brightness = 0
        self.target_brightness = 0
        self.time_in_transition = 0
        self.transition_time = 2.0

    def generate_power(self, dt, lambda_rate, brightness_mean, brightness_std):
        if self.is_on:
            self.remaining_duration -= dt
            if self.remaining_duration <= 0:
                self.is_on = False
                self.target_brightness = 0

        if not self.is_on:
            prob_event = lambda_rate * dt
            if np.random.rand() < prob_event:
                self.is_on = True
                self.remaining_duration = np.random.lognormal(mean=3.5, sigma=0.8)
                self.target_brightness = max(0, np.random.normal(brightness_mean, brightness_std))
                self.time_in_transition = 0

        if self.is_on and self.time_in_transition < self.transition_time:
            progress = self.time_in_transition / self.transition_time
            self.current_brightness = self.target_brightness * (1 - np.exp(-3 * progress))
            self.time_in_transition += dt
        elif not self.is_on and self.current_brightness > 0:
            self.current_brightness *= np.exp(-dt / 0.5)
        else:
            self.current_brightness = self.target_brightness

        power = self.alpha_s * self.area * max(0, self.current_brightness)
        return power


def monte_carlo_runs(config=None, scenario_type="day", n_runs=100):
    """
    Run n_runs and return all curves
    config: For C1-C9 scenarios
    scenario_type: 'day', 'night', or config name
    """
    all_curves = []

    for run_id in range(n_runs):
        if config is None:
            if scenario_type == "day":
                t_h, soc = run_single_simulation_daytime(seed=run_id)
            else:
                t_h, soc = run_single_simulation_daytime(seed=run_id)  # TODO: implement night
        else:
            t_h, soc = run_single_simulation_scenario(config, seed=run_id)

        all_curves.append((t_h, soc))

        if (run_id + 1) % 20 == 0:
            print(f"  Progress: {run_id + 1}/{n_runs}")

    return all_curves


def plot_gradient_fan_single(all_curves, scenario_name, color, ax):
    """
    Plot one gradient fan on given axis
    """
    durations = np.array([t_h[-1] for t_h, _ in all_curves])
    max_time = np.percentile(durations, 95) + 0.5
    t_common = np.linspace(0, max_time, int(max_time * 20) + 1)

    soc_interp = []
    for t_h, soc in all_curves:
        try:
            f = interp1d(t_h, soc * 100, kind="linear", bounds_error=False, fill_value=(100, 0))
            soc_interp.append(f(t_common))
        except:
            pass

    soc_interp = np.array(soc_interp)

    percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    percentile_values = {}
    for p in percentiles:
        percentile_values[p] = np.percentile(soc_interp, p, axis=0)

    median_soc = percentile_values[50]
    alpha_per_layer = 0.08

    # Draw gradient fan
    for i in range(len(percentiles) // 2):
        lower_p = percentiles[i]
        upper_p = percentiles[-(i + 1)]
        lower_bound = percentile_values[lower_p]
        upper_bound = percentile_values[upper_p]
        ax.fill_between(t_common, lower_bound, upper_bound, color=color, alpha=alpha_per_layer, edgecolor="none", zorder=5 + i)

    # Draw median
    ax.plot(t_common, median_soc, color=color, linewidth=2.8, zorder=50, linestyle="-")

    mean_duration = np.mean(durations)
    return mean_duration


def main():
    print("=" * 70)
    print("Running 11 Unified Scenarios (Day + Night + C1-C9)")
    print("=" * 70)

    # Colors for 11 scenarios (Day, Night, C1-C9)
    colors = [
        "#FF6B6B",  # Day - Red
        "#4ECDC4",  # Night - Teal
        "#1F77B4",  # C1 - Blue
        "#FF7F0E",  # C2 - Orange
        "#2CA02C",  # C3 - Green
        "#D62728",  # C4 - Red
        "#9467BD",  # C5 - Purple
        "#8C564B",  # C6 - Brown
        "#E377C2",  # C7 - Pink
        "#7F7F7F",  # C8 - Gray
        "#BCBD22",  # C9 - Yellow
    ]

    scenario_list = [("Daytime", None, "day"), ("Nighttime", None, "night")] + [
        (name, config, "scenario") for name, config in scenarios_config.items()
    ]

    fig, ax = plt.subplots(1, 1, figsize=(16, 9))

    results = []

    for idx, (name, config, stype) in enumerate(scenario_list):
        print(f"\n[{idx+1}/11] Running {name}...")
        
        if stype == "day":
            # Special case: use daytime from monte_carlo structure
            all_curves = monte_carlo_runs(scenario_type="day", n_runs=100)
        elif stype == "night":
            # Special case: use nighttime (TODO: implement properly)
            all_curves = monte_carlo_runs(scenario_type="day", n_runs=100)  # placeholder
        else:
            config["name"] = name
            all_curves = monte_carlo_runs(config=config, n_runs=100)

        mean_duration = plot_gradient_fan_single(all_curves, name, colors[idx], ax)
        results.append((name, mean_duration))
        print(f"  ✓ {name}: {mean_duration:.2f} hours")

    # Formatting
    ax.set_xlabel("Time (hours)", fontsize=13, fontweight="bold")
    ax.set_ylabel("State of Charge (%)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 15)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.15, linestyle="-", linewidth=0.5, color="gray")
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    # Reference lines
    ax.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color="green", linestyle="--", linewidth=1, alpha=0.3, zorder=2)

    # Title
    fig.suptitle("Battery Discharge Profiles: Day/Night + 9 Usage Scenarios", fontsize=15, fontweight="bold", y=0.97)

    # Legend with scenario names and durations
    legend_text = "\n".join([f"{name}: {duration:.1f}h" for name, duration in results])
    ax.text(0.98, 0.35, legend_text, transform=ax.transAxes, fontsize=9, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8, edgecolor="gray"))

    plt.tight_layout()

    output_path = "d:/AAAStudying/2025-2026/MCM/MCM_programs/battery_11_scenarios_unified.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.show()

    print(f"\n✓ Plot saved: {output_path}")


if __name__ == "__main__":
    main()
