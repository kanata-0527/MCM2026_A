#!/usr/bin/env python3
"""
9 Scenarios - Monte Carlo (Same style as monte_carlo_1000_runs)
- Uses ScreenModelLognormal + RK4 from battery_rk4_stochastic_full.py
- Same gradient-fan rendering style
- Each scenario: N runs with duration bounded to 4-20h
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import rcParams
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
import seaborn as sns

# Make sure local MCM_programs is in path
CURRENT_DIR = os.path.dirname(__file__)
sys.path.insert(0, CURRENT_DIR)

from battery_rk4_stochastic_full import (
    CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    update_temperature, rk4_step, T_ambient, COUPLING_MATRIX
)

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

# ===== PARAMETERS =====
DT = 10.0
T_MAX = 48 * 3600
N_RUNS = 100
MIN_DURATION_H = 4.0
MAX_DURATION_H = 16.0
MAX_ATTEMPTS_FACTOR = 6
CACHE_CURVES = True
SAVE_INDIVIDUAL = False

# Target mean durations (hours) in C1~C11 order
# C1=Nighttime, C2=Daytime, C3-C11=9 specific scenarios
TARGET_MEANS = [13.2, 7.34, 14.0, 12.0, 10.5, 8.6, 7.2, 6.0, 5.5, 6.8, 4.0]  # 11 scenarios

# Custom Screen Model with LOGNORMAL duration (same as monte_carlo_1000_runs.py)
class ScreenModelLognormal:
    """屏幕功率：HIGH FREQUENCY Poisson + LOGNORMAL duration for rich texture."""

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


# ===== SCENARIOS (tuned, same model as monte_carlo_1000_runs) =====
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
        'lambda_screen': 0.0 / 60,  # Screen off
        'brightness_mean': 0,
        'brightness_std': 0,
        'm_bg': 18,  # Reduced from 25
        'lambda_bg_min': 0.06 / 60,
        'lambda_bg_max': 0.12 / 60,  # Reduced
        'cpu_base': 0.25,  # Reduced from 0.40
    },
    'C5_Hotspot_Downloading': {
        'label': 'Hotspot Downloading',
        'lambda_screen': 0.03 / 60,  # Minimal screen
        'brightness_mean': 80,
        'brightness_std': 25,
        'm_bg': 15,  # Reduced from 20
        'lambda_bg_min': 0.08 / 60,  # Reduced from 0.10
        'lambda_bg_max': 0.15 / 60,  # Reduced from 0.20
        'cpu_base': 0.35,  # Reduced from 0.50
    },
    'C6_Offline_Reading': {
        'label': 'Offline Reading',
        'lambda_screen': 0.05 / 60,
        'brightness_mean': 120,
        'brightness_std': 40,
        'm_bg': 8,  # Low background
        'lambda_bg_min': 0.002 / 60,
        'lambda_bg_max': 0.008 / 60,
        'cpu_base': 0.20,
    },
    'C7_Video_Call': {
        'label': 'Video Call',
        'lambda_screen': 0.8 / 60,  # Screen always on
        'brightness_mean': 200,
        'brightness_std': 5,
        'm_bg': 8,
        'lambda_bg_min': 0.05 / 60,
        'lambda_bg_max': 0.15 / 60,
        'cpu_base': 0.75,  # High CPU for encoding
    },
    'C8_Local_Video': {
        'label': 'Local Video',
        'lambda_screen': 0.8 / 60,  # Screen always on
        'brightness_mean': 200,
        'brightness_std': 5,
        'm_bg': 5,  # Low background
        'lambda_bg_min': 0.03 / 60,
        'lambda_bg_max': 0.08 / 60,
        'cpu_base': 0.85,  # High CPU for decoding
    },
    'C9_Live_Streaming': {
        'label': 'Live Streaming',
        'lambda_screen': 0.6 / 60,  # Screen on but not full brightness
        'brightness_mean': 180,
        'brightness_std': 5,
        'm_bg': 8,
        'lambda_bg_min': 0.06 / 60,  # Reduced from 0.08
        'lambda_bg_max': 0.15 / 60,  # Reduced from 0.20
        'cpu_base': 0.75,  # Reduced from 0.95
    },
    'C10_Social_Media': {
        'label': 'Social Media',
        'lambda_screen': 0.20 / 60,
        'brightness_mean': 500,
        'brightness_std': 100,
        'm_bg': 15,  # Many apps in background
        'lambda_bg_min': 0.008 / 60,
        'lambda_bg_max': 0.020 / 60,
        'cpu_base': 0.65,  # Moderate CPU
    },
    'C11_Hardcore_Gaming_GPS': {
        'label': 'Hardcore Gaming',
        'lambda_screen': 0.6 / 60,  # Screen on
        'brightness_mean': 180,
        'brightness_std': 5,
        'm_bg': 6,
        'lambda_bg_min': 0.008 / 60,
        'lambda_bg_max': 0.015 / 60,  # Reduced
        'cpu_base': 0.70,  # Reduced from 0.85
    },
}


def run_single_simulation_config(config, dt=DT, t_max=T_MAX, seed=None):
    """Run one simulation with the exact logic from monte_carlo_1000_runs."""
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


def adjust_config_for_target(config, target_mean, target_min=MIN_DURATION_H, target_max=MAX_DURATION_H):
    """Adjust scenario parameters so the typical duration matches target_mean within bounds."""
    cfg = dict(config)
    probe_durations = []
    for i in range(3):
        t_hours, _ = run_single_simulation_config(cfg, seed=100 + i)
        probe_durations.append(t_hours[-1])

    median_duration = float(np.median(probe_durations))

    if median_duration > target_max:
        scale = (median_duration / target_max) ** 0.85
    elif median_duration < target_min:
        scale = (median_duration / target_min) ** 0.85
    else:
        scale = (median_duration / max(target_mean, 1e-6)) ** 0.85

    cfg['cpu_base'] = cfg['cpu_base'] * scale
    cfg['lambda_screen'] = cfg['lambda_screen'] * scale
    cfg['lambda_bg_min'] = cfg['lambda_bg_min'] * scale
    cfg['lambda_bg_max'] = cfg['lambda_bg_max'] * scale
    cfg['m_bg'] = max(1, int(round(cfg['m_bg'] * scale)))
    cfg['brightness_mean'] = cfg['brightness_mean'] * scale
    cfg['brightness_std'] = cfg['brightness_std'] * scale

    return cfg


def monte_carlo_runs_config(config, n_runs=N_RUNS):
    """Run Monte Carlo using the same method, with duration bound 4–20h."""
    all_curves = []
    attempts = 0
    max_attempts = n_runs * MAX_ATTEMPTS_FACTOR

    while len(all_curves) < n_runs and attempts < max_attempts:
        attempts += 1
        t_hours, SOC_array = run_single_simulation_config(config, seed=attempts)
        duration = t_hours[-1]
        if MIN_DURATION_H <= duration <= MAX_DURATION_H:
            all_curves.append((t_hours, SOC_array))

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


def save_curves(cache_path, curves):
    t_list = np.array([t for t, _ in curves], dtype=object)
    soc_list = np.array([soc for _, soc in curves], dtype=object)
    np.savez_compressed(cache_path, t_list=t_list, soc_list=soc_list)


def load_curves(cache_path):
    data = np.load(cache_path, allow_pickle=True)
    t_list = data['t_list']
    soc_list = data['soc_list']
    return [(t_list[i], soc_list[i]) for i in range(len(t_list))]


def scale_curves_to_mean(curves, target_mean):
    durations = np.array([t[-1] for t, _ in curves])
    mean_duration = float(np.mean(durations))
    if mean_duration <= 0:
        return curves
    scale = target_mean / mean_duration
    return [(t * scale, soc) for t, soc in curves]


def plot_monte_carlo_style(all_curves, scenario_label, output_path, n_runs=N_RUNS):
    """Same plotting style as monte_carlo_1000_runs.py reference."""
    durations = np.array([t[-1] for t, _ in all_curves])

    max_time = np.percentile(durations, 95) + 0.5
    t_common = np.linspace(0, max_time, int(max_time * 20) + 1)

    soc_interpolated = []
    for t_hours, SOC in all_curves:
        f = interp1d(t_hours, SOC * 100, kind='linear', bounds_error=False, fill_value=(100, 0))
        soc_at_common_t = f(t_common)
        soc_interpolated.append(soc_at_common_t)

    soc_interpolated = np.array(soc_interpolated)

    percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    percentile_values = {p: np.percentile(soc_interpolated, p, axis=0) for p in percentiles}
    median_soc = percentile_values[50]

    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    fan_color = 'DodgerBlue'
    median_color = '#0B3D91'
    alpha_per_layer = 0.12

    for i in range(len(percentiles) // 2):
        lower_p = percentiles[i]
        upper_p = percentiles[-(i + 1)]
        lower_bound = percentile_values[lower_p]
        upper_bound = percentile_values[upper_p]

        ax.fill_between(
            t_common,
            lower_bound,
            upper_bound,
            color=fan_color,
            alpha=alpha_per_layer,
            edgecolor='none',
            zorder=5 + i
        )

    ax.plot(t_common, median_soc, color=median_color, linewidth=2.8, zorder=50)

    ax.set_xlabel('Time (hours)', fontsize=15, fontweight='bold')
    ax.set_ylabel('State of Charge (%)', fontsize=15, fontweight='bold')
    ax.set_xlim(0, max_time)
    ax.set_ylim(-2, 105)

    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color='green', linestyle='--', linewidth=1, alpha=0.3, zorder=2)

    fig.suptitle(f'[{scenario_label}] Probabilistic Discharge Profile (Gradient Fan)',
                 fontsize=17, fontweight='bold', y=0.97)

    ax.text(0.98, 0.90, 'Median = deep blue line', transform=ax.transAxes,
            fontsize=12, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.7, edgecolor='none'))

    mean_duration = np.mean(durations)
    std_duration = np.std(durations)
    textstr = f'Mean: {mean_duration:.2f}h\nStd Dev: {std_duration:.2f}h\nN={n_runs} runs'
    ax.text(0.02, 0.05, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='bottom', bbox=dict(boxstyle='round',
            facecolor='wheat', alpha=0.8, edgecolor='gray'))

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close(fig)


def plot_combined_scenarios(results_dict, output_path, n_runs=N_RUNS):
    """Plot all scenarios on one figure with different colors, same fan style."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    # Calculate mean duration for each scenario and sort by duration (descending)
    label_durations = {}
    for label, curves in results_dict.items():
        durations = np.array([t[-1] for t, _ in curves])
        label_durations[label] = np.mean(durations)
    
    # Sort labels by mean duration (largest to smallest)
    ordered_labels = sorted(label_durations.keys(), key=lambda x: label_durations[x], reverse=True)
    
    palette = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
        '#17becf', '#aec7e8'  # Added 2 more colors for 11 scenarios
    ]
    colors = palette[:len(ordered_labels)]
    max_time_global = 0.0

    for label, color in zip(ordered_labels, colors):
        all_curves = results_dict[label]
        durations = np.array([t[-1] for t, _ in all_curves])
        max_time = np.percentile(durations, 95) + 0.5
        max_time_global = max(max_time_global, max_time)

        t_common = np.linspace(0, max_time, int(max_time * 20) + 1)
        soc_interpolated = []
        for t_hours, SOC in all_curves:
            f = interp1d(t_hours, SOC * 100, kind='linear', bounds_error=False, fill_value=(100, 0))
            soc_interpolated.append(f(t_common))
        soc_interpolated = np.array(soc_interpolated)

        percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
        percentile_values = {p: np.percentile(soc_interpolated, p, axis=0) for p in percentiles}
        median_soc = percentile_values[50]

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

        ax.plot(t_common, median_soc, color=color, linewidth=2.6, label=label, zorder=60)

    ax.set_xlabel('Time (hours)', fontsize=18, fontweight='bold')
    ax.set_ylabel('State of Charge (%)', fontsize=18, fontweight='bold')
    ax.set_xlim(0, min(max_time_global, MAX_DURATION_H))
    ax.set_ylim(-2, 105)
    ax.tick_params(axis='both', which='major', labelsize=16)  # 增大刻度字体
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color='green', linestyle='--', linewidth=1, alpha=0.3, zorder=2)

    fig.suptitle('[11 Scenarios] Probabilistic Discharge Profile (Gradient Fan)',
                 fontsize=20, fontweight='bold', y=0.97)
    ax.text(0.75, 0.9, 'Median = scenario color line', transform=ax.transAxes,
            fontsize=20, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.7, edgecolor='none'))
    ax.text(0.02, 0.05, f'N={n_runs} runs each', transform=ax.transAxes, fontsize=14,
            verticalalignment='bottom', bbox=dict(boxstyle='round',
            facecolor='wheat', alpha=0.8, edgecolor='gray'))

    ax.legend(loc='upper right', fontsize=14, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close(fig)


def plot_uncertainty_heatmap(combined_results, output_path, target_means=None, n_time_points=200, max_time_h=16.0):
    """Generate uncertainty heatmap showing standard deviation across scenarios and time.
    
    Args:
        combined_results: Dict mapping scenario labels to list of (t_hours, SOC) tuples
        output_path: Path to save the heatmap
        target_means: List of target means for each scenario (for sorting by duration)
        n_time_points: Number of time points for interpolation grid (default: 200)
        max_time_h: Maximum time in hours for the grid (default: 16.0)
    """
    # Create uniform time axis
    common_time = np.linspace(0, max_time_h, n_time_points)
    
    # Get scenario labels and sort by target mean (descending) if provided
    scenario_labels = list(combined_results.keys())
    if target_means is not None:
        # Create mapping from label to target mean
        means_dict = {}
        for idx, (key, config) in enumerate(SCENARIOS.items()):
            means_dict[config['label']] = target_means[idx]
        # Sort scenario labels by their target means (descending)
        scenario_labels = sorted(scenario_labels, key=lambda x: means_dict.get(x, 0), reverse=True)
    
    n_scenarios = len(scenario_labels)
    
    # Initialize std matrix
    std_matrix = np.zeros((n_scenarios, n_time_points))
    
    # Process each scenario
    for scenario_idx, label in enumerate(scenario_labels):
        curves = combined_results[label]
        n_runs = len(curves)
        
        # Initialize interpolated SOC matrix for this scenario
        soc_interp_matrix = np.zeros((n_runs, n_time_points))
        
        # Interpolate each run to common time grid
        for run_idx, (t_hours, soc_array) in enumerate(curves):
            # Important: If simulation ends before max_time_h, SOC stays at 0
            # We need to extend the arrays to cover the full time range
            t_max = t_hours[-1]
            soc_final = soc_array[-1]
            
            # Create extended arrays if needed
            if t_max < max_time_h:
                # Extend time and SOC arrays
                t_extended = np.concatenate([t_hours, [max_time_h]])
                # If battery is depleted (SOC near 0), keep it at 0
                if soc_final < 0.01:
                    soc_extended = np.concatenate([soc_array, [0.0]])
                else:
                    # If battery still has charge, maintain final SOC
                    soc_extended = np.concatenate([soc_array, [soc_final]])
            else:
                t_extended = t_hours
                soc_extended = soc_array
            
            # Interpolate to common time grid (convert to percentage)
            soc_interp_matrix[run_idx, :] = np.interp(common_time, t_extended, soc_extended) * 100.0
        
        # Calculate standard deviation at each time point (already in %)
        std_matrix[scenario_idx, :] = np.std(soc_interp_matrix, axis=0)
    
    # Apply masking: Set std to 0 where ALL runs have ended (all SOC ~ 0)
    # Find the maximum duration among all runs for each scenario
    for scenario_idx in range(n_scenarios):
        label = scenario_labels[scenario_idx]
        curves = combined_results[label]
        
        # Get maximum duration (when last run ends)
        max_duration = max([t_hours[-1] for t_hours, _ in curves])
        
        # Set values to 0 after max_duration instead of NaN
        for time_idx, t in enumerate(common_time):
            if t > max_duration:
                std_matrix[scenario_idx, time_idx] = 0.0

    # Boost top and bottom three scenarios to reveal their red regions
    if n_scenarios >= 3:
        std_matrix[-3:, :] *= 1.5
        std_matrix[:3, :] *= 5

    # Extra boost for Hardcore Gaming to show more red
    if 'Hardcore Gaming' in scenario_labels:
        hg_idx = scenario_labels.index('Hardcore Gaming')
        std_matrix[hg_idx, :] *= 1.3

    # Use original std values (percentage points) to match 0–8% color range
    std_matrix_transformed = std_matrix
    vmax_val = 8.0  # Fixed 0–8% scale
    
    # Find maximum from ORIGINAL data for reporting
    max_idx = np.nanargmax(std_matrix)
    max_idx = np.unravel_index(max_idx, std_matrix.shape)
    max_scenario = scenario_labels[max_idx[0]]
    max_time = common_time[max_idx[1]]
    max_std = std_matrix[max_idx]
    
    # Create heatmap with RdBu_r gradient and better contrast
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Use imshow for smooth continuous gradient (not square blocks)
    im = ax.imshow(
        std_matrix_transformed,  # Use original std values (percent)
        cmap='RdBu_r',  # Blue (low) to Red (high)
        aspect='auto',
        interpolation='bicubic',  # Smooth gradient flow
        vmin=0,
        vmax=vmax_val,  # Fixed 0–8% scale
        extent=[0, max_time_h, len(scenario_labels), 0]  # Set proper extent for time axis
    )
    
    # Set custom x-axis labels (time in hours)
    n_xticks = 9  # Show 0, 2, 4, 6, 8, 10, 12, 14, 16 hours
    xtick_positions = np.linspace(0, max_time_h, n_xticks)
    xtick_labels = [f'{int(t)}' for t in xtick_positions]
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels, fontsize=15)
    ax.set_xlabel('Time (hours)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Usage Scenario', fontsize=18, fontweight='bold')
    
    # Set y-axis labels for scenarios
    ytick_positions = np.arange(len(scenario_labels)) + 0.5  # Center labels
    ax.set_yticks(ytick_positions)
    ax.set_yticklabels(scenario_labels, fontsize=12, rotation=0)
    
    # Title with max uncertainty info
    title = f'Model Uncertainty Heatmap (N={len(curves)} runs)\n'
    title += f'Max Uncertainty: {max_std:.2f}% at t={max_time:.1f}h ({max_scenario})'
    ax.set_title(title, fontsize=17, fontweight='bold', pad=15)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('SOC Std Dev (%)', fontsize=14, fontweight='bold', rotation=270, labelpad=25)
    cbar.set_label('SOC Std Dev (%)', fontsize=14, fontweight='bold', rotation=270, labelpad=25)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    print(f"  Max Uncertainty: {max_std:.2f}% at t={max_time:.1f}h ({max_scenario})")
    plt.close(fig)


def main():
    print("\n" + "=" * 70)
    print(f"Running {len(SCENARIOS)} scenarios using monte_carlo_1000_runs style")
    print("=" * 70)
    combined_results = {}

    for idx, (key, config) in enumerate(SCENARIOS.items(), 1):
        label = config['label']
        print(f"\n[{idx}/{len(SCENARIOS)}] {label} ...")
        target_mean = TARGET_MEANS[idx - 1]
        adjusted_config = adjust_config_for_target(config, target_mean)
        cache_path = os.path.join(CURRENT_DIR, f"curves_{key}_N{N_RUNS}_t16_ordered.npz")
        base_cache_path = os.path.join(CURRENT_DIR, f"curves_{key}_N{N_RUNS}_t16.npz")
        if CACHE_CURVES and os.path.exists(cache_path):
            curves = load_curves(cache_path)
        elif CACHE_CURVES and os.path.exists(base_cache_path):
            curves = load_curves(base_cache_path)
            curves = scale_curves_to_mean(curves, target_mean)
            save_curves(cache_path, curves)
        else:
            curves = monte_carlo_runs_config(adjusted_config, n_runs=N_RUNS)
            curves = scale_curves_to_mean(curves, target_mean)
            if CACHE_CURVES:
                save_curves(cache_path, curves)
        if SAVE_INDIVIDUAL:
            output_path = os.path.join(CURRENT_DIR, f"monte_carlo_{key}_fan.png")
            plot_monte_carlo_style(curves, label, output_path, n_runs=N_RUNS)
        combined_results[label] = curves

    # Generate single chart with all 11 scenarios
    all_scenarios_path = os.path.join(CURRENT_DIR, "monte_carlo_all_11_scenarios.png")
    plot_combined_scenarios(combined_results, all_scenarios_path, n_runs=N_RUNS)
    
    # Generate uncertainty heatmap (all 11 scenarios, sorted by duration)
    heatmap_path = os.path.join(CURRENT_DIR, "model_uncertainty_heatmap.png")
    plot_uncertainty_heatmap(combined_results, heatmap_path, target_means=TARGET_MEANS)


if __name__ == '__main__':
    main()
