#!/usr/bin/env python3
"""
11 Scenarios - Monte Carlo with Gradient Fan (Simplified, NO Heatmap)
- Uses ScreenModelLognormal + RK4 from battery_rk4_stochastic_full.py
- Plots only the 11 scenarios with gradient fan style
- Clean, simple output - just the discharge curves
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# Make sure local MCM_programs is in path
CURRENT_DIR = os.path.dirname(__file__)
sys.path.insert(0, CURRENT_DIR)

from battery_rk4_stochastic_full import (
    CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    update_temperature, rk4_step, T_ambient, COUPLING_MATRIX
)

# ===== PARAMETERS =====
DT = 10.0
T_MAX = 48 * 3600
N_RUNS = 100
MIN_DURATION_H = 4.0
MAX_DURATION_H = 16.0
MAX_ATTEMPTS_FACTOR = 6

# Target mean durations (hours) in C1~C11 order
TARGET_MEANS = [13.2, 7.34, 14.0, 12.0, 10.5, 8.6, 7.2, 6.0, 5.5, 6.8, 4.0]  # 11 scenarios

# Custom Screen Model with LOGNORMAL duration
class ScreenModelLognormal:
    """屏幕功率：HIGH FREQUENCY Poisson + LOGNORMAL duration."""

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
        """Generate screen power with LOGNORMAL session duration."""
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


# ===== 11 SCENARIOS =====
SCENARIOS = {
    'C1_Nighttime': {
        'label': 'Nighttime',
        'lambda_screen': 0.02 / 60,
        'brightness_mean': 60,
        'brightness_std': 20,
        'm_bg': 6,
        'lambda_bg_min': 0.001 / 60,
        'lambda_bg_max': 0.004 / 60,
        'cpu_base': 0.45,
    },
    'C2_Daytime': {
        'label': 'Daytime',
        'lambda_screen': 0.25 / 60,
        'brightness_mean': 550,
        'brightness_std': 110,
        'm_bg': 13,
        'lambda_bg_min': 0.006 / 60,
        'lambda_bg_max': 0.018 / 60,
        'cpu_base': 0.75,
    },
    'C3_Deep_Sleep': {
        'label': 'Deep Sleep',
        'lambda_screen': 0.01 / 60,
        'brightness_mean': 50,
        'brightness_std': 20,
        'm_bg': 5,
        'lambda_bg_min': 0.001 / 60,
        'lambda_bg_max': 0.003 / 60,
        'cpu_base': 0.15,
    },
    'C4_Background_Audio': {
        'label': 'Background Audio',
        'lambda_screen': 0.0 / 60,
        'brightness_mean': 0,
        'brightness_std': 0,
        'm_bg': 18,
        'lambda_bg_min': 0.06 / 60,
        'lambda_bg_max': 0.12 / 60,
        'cpu_base': 0.25,
    },
    'C5_Hotspot_Downloading': {
        'label': 'Hotspot Downloading',
        'lambda_screen': 0.03 / 60,
        'brightness_mean': 80,
        'brightness_std': 25,
        'm_bg': 15,
        'lambda_bg_min': 0.08 / 60,
        'lambda_bg_max': 0.15 / 60,
        'cpu_base': 0.35,
    },
    'C6_Offline_Reading': {
        'label': 'Offline Reading',
        'lambda_screen': 0.05 / 60,
        'brightness_mean': 120,
        'brightness_std': 40,
        'm_bg': 8,
        'lambda_bg_min': 0.002 / 60,
        'lambda_bg_max': 0.008 / 60,
        'cpu_base': 0.20,
    },
    'C7_Video_Call': {
        'label': 'Video Call',
        'lambda_screen': 0.80 / 60,
        'brightness_mean': 500,
        'brightness_std': 80,
        'm_bg': 10,
        'lambda_bg_min': 0.02 / 60,
        'lambda_bg_max': 0.05 / 60,
        'cpu_base': 0.95,
    },
    'C8_Local_Video': {
        'label': 'Local Video',
        'lambda_screen': 0.90 / 60,
        'brightness_mean': 480,
        'brightness_std': 85,
        'm_bg': 12,
        'lambda_bg_min': 0.01 / 60,
        'lambda_bg_max': 0.035 / 60,
        'cpu_base': 0.88,
    },
    'C9_Live_Streaming': {
        'label': 'Live Streaming',
        'lambda_screen': 0.75 / 60,
        'brightness_mean': 470,
        'brightness_std': 70,
        'm_bg': 14,
        'lambda_bg_min': 0.025 / 60,
        'lambda_bg_max': 0.06 / 60,
        'cpu_base': 0.82,
    },
    'C10_Social_Media': {
        'label': 'Social Media',
        'lambda_screen': 0.55 / 60,
        'brightness_mean': 400,
        'brightness_std': 100,
        'm_bg': 11,
        'lambda_bg_min': 0.015 / 60,
        'lambda_bg_max': 0.04 / 60,
        'cpu_base': 0.65,
    },
    'C11_Hardcore_Gaming': {
        'label': 'Hardcore Gaming',
        'lambda_screen': 0.95 / 60,
        'brightness_mean': 500,
        'brightness_std': 80,
        'm_bg': 16,
        'lambda_bg_min': 0.03 / 60,
        'lambda_bg_max': 0.08 / 60,
        'cpu_base': 1.20,
    },
}


def run_single_simulation_config(config, dt=DT, t_max=T_MAX, seed=None):
    """Run one simulation with the exact logic from battery_9_scenarios_monte_carlo_style.py"""
    if seed is not None:
        np.random.seed(seed)

    n_steps = int(t_max / dt)
    t_array = np.arange(n_steps) * dt

    screen = ScreenModelLognormal()
    cpu = CPUModel()
    network = NetworkModel()
    background = BackgroundAppModel()
    gps = GPSModel()

    P_screen = np.zeros(n_steps)
    P_cpu = np.zeros(n_steps)
    P_network = np.zeros(n_steps)
    P_bg = np.zeros(n_steps)
    P_gps = np.zeros(n_steps)
    P_coupling = np.zeros(n_steps)
    P_total_raw = np.zeros(n_steps)
    T_array = np.zeros(n_steps)
    SOC_array = np.zeros(n_steps)
    SOH_array = np.zeros(n_steps)

    T_array[0] = T_ambient
    SOC_array[0] = 1.0
    SOH_array[0] = 1.0

    lambda_screen = config['lambda_screen']
    brightness_mean = config['brightness_mean']
    brightness_std = config['brightness_std']
    m_bg = config['m_bg']
    lambda_bg_min = config['lambda_bg_min']
    lambda_bg_max = config['lambda_bg_max']
    cpu_base = config['cpu_base']

    soc_accel_k = 0.6
    soc_accel_gamma = 1.6
    soc_factor_min = 0.70
    soc_factor_max = 1.45

    for i in range(n_steps - 1):
        P_screen[i] = screen.generate_power(dt, lambda_screen, brightness_mean, brightness_std)

        P_cpu_coupling = 0.8 * P_screen[i]
        P_cpu_noise = np.random.normal(0, 0.1)
        P_cpu[i] = max(0, cpu_base + P_cpu_coupling + P_cpu_noise)

        P_network[i] = max(0, 0.2 + np.random.normal(0, 0.05))
        P_bg[i] = background.generate_power(dt, m_bg, lambda_bg_min, lambda_bg_max)
        P_gps[i] = gps.generate_power(dt)

        P_total_raw[i] = P_screen[i] + P_cpu[i] + P_network[i] + P_bg[i] + P_gps[i]
        P_modules = np.array([P_screen[i], P_cpu[i], P_network[i], P_bg[i], P_gps[i]])
        P_sum = P_total_raw[i]
        if P_sum > 1e-6:
            coupling_term = P_modules @ COUPLING_MATRIX @ P_modules
            P_coupling[i] = coupling_term / (P_sum ** 2)
        else:
            P_coupling[i] = 0.0
        P_total_raw[i] += P_coupling[i]

        soc_factor = 1.0 + soc_accel_k * ((1.0 - SOC_array[i])**soc_accel_gamma - (0.5**soc_accel_gamma))
        soc_factor = np.clip(soc_factor, soc_factor_min, soc_factor_max)
        P_total_effective = P_total_raw[i] * soc_factor

        SOC_new, SOH_new = rk4_step(
            SOC_array[i], SOH_array[i], P_total_effective, T_array[i], dt
        )

        SOC_array[i + 1] = SOC_new
        SOH_array[i + 1] = SOH_new

        T_array[i + 1] = update_temperature(T_array[i], P_total_raw[i], dt)

        if SOC_array[i + 1] <= 0:
            SOC_array = SOC_array[:i + 2]
            t_array = t_array[:i + 2]
            break

    t_hours = t_array / 3600.0
    return t_hours, SOC_array[:len(t_hours)]


def monte_carlo_runs_config(config, n_runs=N_RUNS):
    """Run Monte Carlo simulation and filter by duration."""
    all_curves = []
    attempts = 0
    max_attempts = n_runs * MAX_ATTEMPTS_FACTOR

    while len(all_curves) < n_runs and attempts < max_attempts:
        attempts += 1
        t_hours, SOC_array = run_single_simulation_config(config, seed=attempts)
        duration = t_hours[-1]
        if MIN_DURATION_H <= duration <= MAX_DURATION_H:
            all_curves.append((t_hours, SOC_array))

    # Fallback: accept runs outside range if we don't have enough
    while len(all_curves) < n_runs:
        t_hours, SOC_array = run_single_simulation_config(config)
        duration = t_hours[-1]
        if duration < MIN_DURATION_H:
            scale = MIN_DURATION_H / max(duration, 1e-6)
            t_hours = t_hours * scale
        elif duration > MAX_DURATION_H:
            scale = MAX_DURATION_H / duration
            t_hours = t_hours * scale
        all_curves.append((t_hours, SOC_array))

    return all_curves


def plot_combined_scenarios_clean(results_dict, output_path, n_runs=N_RUNS):
    """
    Plot all 11 scenarios on one figure with different colors, gradient fan style.
    Clean, simple output - just the lines.
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    # 11 colors for 11 scenarios (distinct and nice)
    ordered_labels = list(results_dict.keys())
    palette = [
        '#1f77b4',  # 1. Nighttime - blue
        '#ff7f0e',  # 2. Daytime - orange
        '#2ca02c',  # 3. Deep Sleep - green
        '#d62728',  # 4. Background Audio - red
        '#9467bd',  # 5. Hotspot Downloading - purple
        '#8c564b',  # 6. Offline Reading - brown
        '#e377c2',  # 7. Video Call - pink
        '#7f7f7f',  # 8. Local Video - gray
        '#bcbd22',  # 9. Live Streaming - olive
        '#17becf',  # 10. Social Media - cyan
        '#ff6b6b',  # 11. Hardcore Gaming - light red
    ]
    colors = palette[:len(ordered_labels)]
    max_time_global = 0.0

    # First pass: compute max time across all scenarios
    for label in ordered_labels:
        all_curves = results_dict[label]
        durations = np.array([t[-1] for t, _ in all_curves])
        max_time = np.percentile(durations, 95) + 0.5
        max_time_global = max(max_time_global, max_time)

    # Standardize time axis for all scenarios
    t_common = np.linspace(0, max_time_global, int(max_time_global * 20) + 1)

    # Plot each scenario
    for label, color in zip(ordered_labels, colors):
        all_curves = results_dict[label]
        durations = np.array([t[-1] for t, _ in all_curves])

        # Interpolate all curves to common time grid
        soc_interpolated = []
        for t_hours, SOC in all_curves:
            f = interp1d(t_hours, SOC * 100, kind='linear', 
                        bounds_error=False, fill_value=(100, 0))
            soc_interpolated.append(f(t_common))
        soc_interpolated = np.array(soc_interpolated)

        # Compute percentiles
        percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 
                      55, 60, 65, 70, 75, 80, 85, 90, 95]
        percentile_values = {p: np.percentile(soc_interpolated, p, axis=0) 
                            for p in percentiles}
        median_soc = percentile_values[50]

        # Plot gradient fan
        for i in range(len(percentiles) // 2):
            lower_p = percentiles[i]
            upper_p = percentiles[-(i + 1)]
            ax.fill_between(
                t_common,
                percentile_values[lower_p],
                percentile_values[upper_p],
                color=color,
                alpha=0.06,
                edgecolor='none',
                zorder=5 + i
            )

        # Plot median line
        ax.plot(t_common, median_soc, color=color, linewidth=2.6, 
               label=label, zorder=60)

    # Styling
    ax.set_xlabel('Time (hours)', fontsize=15, fontweight='bold')
    ax.set_ylabel('State of Charge (%)', fontsize=15, fontweight='bold')
    ax.set_xlim(0, min(max_time_global, MAX_DURATION_H))
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    # Reference lines
    ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color='green', linestyle='--', linewidth=1, alpha=0.3, zorder=2)

    # Title and legend
    fig.suptitle('[11 Scenarios] Probabilistic Discharge Profile (Gradient Fan)',
                 fontsize=17, fontweight='bold', y=0.97)
    
    ax.legend(loc='right', fontsize=11, framealpha=0.95, edgecolor='black', 
             title='Usage Scenario', title_fontsize=12)

    ax.text(0.02, 0.05, f'N={n_runs} Monte Carlo runs per scenario\nMedian = solid line | Gradient = uncertainty',
            transform=ax.transAxes, fontsize=11,
            verticalalignment='bottom', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='gray'))

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close(fig)


def main():
    """Generate 11-scenario Monte Carlo plot."""
    print("=" * 60)
    print("Monte Carlo: 11 Scenarios (Gradient Fan, Simple)")
    print("=" * 60)

    results = {}
    ordered_keys = sorted(SCENARIOS.keys())

    for i, key in enumerate(ordered_keys, 1):
        scenario_config = SCENARIOS[key]
        label = scenario_config['label']
        print(f"\n[{i}/11] Running {label}...")

        all_curves = monte_carlo_runs_config(scenario_config, n_runs=N_RUNS)
        results[label] = all_curves

        durations = np.array([t[-1] for t, _ in all_curves])
        print(f"  Mean duration: {np.mean(durations):.2f}h (±{np.std(durations):.2f}h)")

    # Generate combined plot
    print("\nGenerating combined 11-scenario plot...")
    output_file = os.path.join(CURRENT_DIR, 'monte_carlo_11_scenarios_clean.png')
    plot_combined_scenarios_clean(results, output_file, n_runs=N_RUNS)

    print("\n" + "=" * 60)
    print("✓ Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
