"""
Battery Discharge: 9 Usage Scenarios with Gradient Fan + Gradient Colors
Day/Night + 7 Usage Scenarios (C1-C7)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import matplotlib.cm as cm
import sys

sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    ScreenModel, CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, rk4_step, T_ambient
)

# ================================
# 7 Usage Scenarios (C1-C7)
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
    "C3_Offline_Reading": {
        "kappa_screen": 0.8, "L0": 0.6,
        "lambda_task": 0.1, "P_cpu_base": 0.8, "alpha_n": 0.0,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C4_Video_Call": {
        "kappa_screen": 1.0, "L0": 1.0,
        "lambda_task": 1.5, "P_cpu_base": 2.0, "alpha_n": 2.0,
        "is_screen_always_on": False, "GPS_active": False,
    },
    "C5_Local_Video": {
        "kappa_screen": 1.0, "L0": 1.2,
        "lambda_task": 0.5, "P_cpu_base": 1.2, "alpha_n": 0.0,
        "is_screen_always_on": True, "GPS_active": False,
    },
    "C6_Live_Streaming": {
        "kappa_screen": 1.0, "L0": 1.2,
        "lambda_task": 1.5, "P_cpu_base": 1.8, "alpha_n": 2.0,
        "is_screen_always_on": True, "GPS_active": False,
    },
    "C7_Hardcore_Gaming": {
        "kappa_screen": 1.0, "L0": 1.5,
        "lambda_task": 3.0, "P_cpu_base": 3.5, "alpha_n": 1.5,
        "is_screen_always_on": True, "GPS_active": True,
    },
}

# Baseline for scenarios
BASELINE = {
    "lambda_screen": 0.2,
    "brightness_mean": 500.0,
    "brightness_std": 100.0,
    "lambda_bg_min": 0.005 / 60.0,
    "lambda_bg_max": 0.015 / 60.0,
    "M_bg": 12,
    "dt": 1.0,
    "t_max": 48 * 3600,
}

# Daytime/Nighttime configs
DAYTIME_CONFIG = {
    "name": "Daytime",
    "lambda_screen": 0.2 / 60,
    "brightness_mean": 500,
    "brightness_std": 100,
    "lambda_bg_min": 0.005 / 60.0,
    "lambda_bg_max": 0.015 / 60.0,
    "M_bg": 12,
    "cpu_base": 0.65,
    "dt": 1.0,
    "t_max": 48 * 3600,
    "screen_model": "lognormal",
}

NIGHTTIME_CONFIG = {
    "name": "Nighttime",
    "lambda_screen": 0.05 / 60,
    "brightness_mean": 100,
    "brightness_std": 30,
    "lambda_bg_min": 0.002 / 60.0,
    "lambda_bg_max": 0.008 / 60.0,
    "M_bg": 8,
    "cpu_base": 0.5,
    "dt": 1.0,
    "t_max": 48 * 3600,
    "screen_model": "lognormal",
}


class ScreenModelLognormal:
    """LOGNORMAL duration screen model"""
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


def run_single_simulation_scenario(config, seed=None):
    """Run one C1-C7 scenario"""
    if seed is not None:
        np.random.seed(seed)

    dt = BASELINE["dt"]
    t_max = BASELINE["t_max"]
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

    # SOC acceleration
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

        P_bg = background.generate_power(dt, BASELINE["M_bg"], lambda_bg_min, lambda_bg_max)

        P_gps = gps.generate_power(t_array[i]) if GPS_active else 0.0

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


def run_single_simulation_daynight(config, seed=None):
    """Run Daytime or Nighttime scenario"""
    if seed is not None:
        np.random.seed(seed)

    dt = config["dt"]
    t_max = config["t_max"]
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

    lambda_screen = config["lambda_screen"]
    brightness_mean = config["brightness_mean"]
    brightness_std = config["brightness_std"]
    lambda_bg_min = config["lambda_bg_min"]
    lambda_bg_max = config["lambda_bg_max"]
    cpu_base = config["cpu_base"]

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

        P_bg = background.generate_power(dt, config["M_bg"], lambda_bg_min, lambda_bg_max)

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


def monte_carlo_runs(config=None, is_daynight=False, n_runs=100):
    """Run n_runs simulations"""
    all_curves = []

    for run_id in range(n_runs):
        if is_daynight:
            t_h, soc = run_single_simulation_daynight(config, seed=run_id)
        else:
            t_h, soc = run_single_simulation_scenario(config, seed=run_id)

        all_curves.append((t_h, soc))

        if (run_id + 1) % 25 == 0:
            print(f"    Progress: {run_id + 1}/{n_runs}")

    return all_curves


def plot_gradient_fan(all_curves, ax, color, scenario_name):
    """
    Plot one gradient fan + median line
    Returns mean duration
    """
    durations = np.array([t_h[-1] for t_h, _ in all_curves])
    max_time = np.percentile(durations, 90) + 0.5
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

    # Gradient fan
    for i in range(len(percentiles) // 2):
        lower_p = percentiles[i]
        upper_p = percentiles[-(i + 1)]
        lower_bound = percentile_values[lower_p]
        upper_bound = percentile_values[upper_p]
        ax.fill_between(t_common, lower_bound, upper_bound, color=color, alpha=alpha_per_layer, edgecolor="none", zorder=5 + i)

    # Median line (darker version of same color)
    from matplotlib.colors import to_rgb
    rgb = to_rgb(color)
    dark_color = tuple([c * 0.6 for c in rgb])
    ax.plot(t_common, median_soc, color=dark_color, linewidth=2.5, zorder=50, linestyle="-")

    mean_duration = np.mean(durations)
    return mean_duration


def main():
    print("=" * 70)
    print("Running 9 Scenarios (Daytime + Nighttime + C1-C7)")
    print("=" * 70)

    # Gradient colormap: cool to hot (9 colors)
    cmap = plt.cm.get_cmap("coolwarm")
    colors = [cmap(i / 8.0) for i in range(9)]

    # Define 9 scenarios: Daytime, Nighttime, C1-C7
    scenario_list = [
        ("Daytime", DAYTIME_CONFIG, True),
        ("Nighttime", NIGHTTIME_CONFIG, True),
        ("C1_Deep_Sleep", scenarios_config["C1_Deep_Sleep"], False),
        ("C2_Background_Audio", scenarios_config["C2_Background_Audio"], False),
        ("C3_Offline_Reading", scenarios_config["C3_Offline_Reading"], False),
        ("C4_Video_Call", scenarios_config["C4_Video_Call"], False),
        ("C5_Local_Video", scenarios_config["C5_Local_Video"], False),
        ("C6_Live_Streaming", scenarios_config["C6_Live_Streaming"], False),
        ("C7_Hardcore_Gaming", scenarios_config["C7_Hardcore_Gaming"], False),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(16, 9))

    results = []

    for idx, (name, config, is_daynight) in enumerate(scenario_list):
        print(f"\n[{idx+1}/9] Running {name}...")

        all_curves = monte_carlo_runs(config=config, is_daynight=is_daynight, n_runs=100)

        mean_duration = plot_gradient_fan(all_curves, ax, colors[idx], name)
        results.append((name, mean_duration))
        print(f"  ✓ {name}: {mean_duration:.2f} hours")

    # Formatting
    ax.set_xlabel("Time (hours)", fontsize=13, fontweight="bold")
    ax.set_ylabel("State of Charge (%)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 12)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.15, linestyle="-", linewidth=0.5, color="gray")
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    # Reference lines
    ax.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color="green", linestyle="--", linewidth=1, alpha=0.3, zorder=2)

    # Title
    fig.suptitle("Battery Discharge Profiles: 9 Usage Scenarios", fontsize=16, fontweight="bold", y=0.97)

    # Legend with scenario names and durations
    legend_text = "\n".join([f"{name}: {duration:.1f}h" for name, duration in results])
    ax.text(0.98, 0.35, legend_text, transform=ax.transAxes, fontsize=10, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="white", alpha=0.85, edgecolor="gray", linewidth=1.5))

    plt.tight_layout()

    output_path = "d:/AAAStudying/2025-2026/MCM/MCM_programs/battery_9_scenarios_gradient.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.show()

    print(f"\n✓ Plot saved: {output_path}")
    print(f"\nSummary:")
    print("-" * 50)
    for name, duration in results:
        print(f"  {name:<25} {duration:>6.2f} hours")


if __name__ == "__main__":
    main()
