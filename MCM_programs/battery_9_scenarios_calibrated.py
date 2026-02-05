#!/usr/bin/env python3
"""
9 Scenarios Battery Discharge Simulation - ANALYTICAL (bounded 4-20h)
Original fast analytical model with SOC-dependent acceleration
Each scenario uses 50 runs; out-of-range runs are resampled
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import matplotlib.patches as mpatches

# ============================================================================
# BATTERY MODEL PARAMETERS - USE ORIGINAL PHYSICS
# ============================================================================
BATTERY_CAPACITY_WH = 19.2  # 5000 mAh × 3.85V
TIMESTEP_S = 5.0
SOC_ACCELERATION_K = 0.6      # Back to original user values
SOC_ACCELERATION_GAMMA = 1.6   
SOC_MIN = 0.70               
SOC_MAX = 1.45
MIN_DURATION_H = 4.0
MAX_DURATION_H = 20.0
DEFAULT_RUNS = 50

# ============================================================================
# 9 USAGE SCENARIOS - FINAL CALIBRATION (scale × 1.40)
# ============================================================================
SCENARIOS = {
    'C1_Nighttime': {
        'label': 'Nighttime',
        'P_avg': 2.14,          # 1.53 * 1.40
        'P_std': 0.24,
    },
    'C2_Deep_Sleep': {
        'label': 'Deep Sleep',
        'P_avg': 1.88,          # 1.34 * 1.40
        'P_std': 0.21,
    },
    'C3_Background_Audio': {
        'label': 'Background Audio',
        'P_avg': 3.42,          # 2.44 * 1.40
        'P_std': 0.31,
    },
    'C4_Daytime': {
        'label': 'Daytime',
        'P_avg': 4.54,          # 3.24 * 1.40
        'P_std': 0.39,
    },
    'C5_Offline_Reading': {
        'label': 'Offline Reading',
        'P_avg': 5.54,          # 3.96 * 1.40
        'P_std': 0.39,
    },
    'C6_Video_Call': {
        'label': 'Video Call',
        'P_avg': 7.96,          # 5.69 * 1.40
        'P_std': 0.55,
    },
    'C7_Local_Video': {
        'label': 'Local Video',
        'P_avg': 9.51,          # 6.79 * 1.40
        'P_std': 0.63,
    },
    'C8_Live_Streaming': {
        'label': 'Live Streaming',
        'P_avg': 12.52,         # 8.94 * 1.40
        'P_std': 0.78,
    },
    'C9_Hardcore_Gaming': {
        'label': 'Hardcore Gaming',
        'P_avg': 11.02,         # 7.87 * 1.40
        'P_std': 0.94,
    },
}

COLORS_SCENARIOS = plt.cm.coolwarm(np.linspace(0, 1, len(SCENARIOS)))

# ============================================================================
# SIMULATION FUNCTIONS
# ============================================================================

def simulate_single_run(P_avg, P_std, max_time_hours=48):
    """Run one analytical discharge simulation (no duration filtering)."""
    max_timesteps = int(max_time_hours * 3600 / TIMESTEP_S)
    drift_factor = np.random.normal(1.0, 0.15)  # ±15% power variation
    k_rand = np.random.normal(SOC_ACCELERATION_K, 0.12)
    gamma_rand = np.random.normal(SOC_ACCELERATION_GAMMA, 0.15)
    efficiency_noise = np.random.normal(1.0, 0.10)

    soc = 1.0
    time = 0.0
    times = [time]
    socs = [soc]

    for _ in range(max_timesteps):
        P_inst = (P_avg + np.random.normal(0, P_std)) * drift_factor * efficiency_noise
        P_inst = max(0.01, P_inst)

        soc_factor = k_rand * (soc ** gamma_rand)
        if soc_factor < SOC_MIN:
            soc_factor = SOC_MIN
        if soc_factor > SOC_MAX:
            soc_factor = SOC_MAX

        energy_mah = P_inst * TIMESTEP_S / 3600
        soc_reduction = energy_mah / BATTERY_CAPACITY_WH
        soc -= soc_reduction * soc_factor

        time += TIMESTEP_S / 3600

        if soc <= 0:
            times.append(time)
            socs.append(max(0, soc))
            break

        times.append(time)
        socs.append(soc)

    return np.array(times), np.array(socs)

def discharge_simulation(P_avg, P_std, num_runs=DEFAULT_RUNS, max_time_hours=48):
    """
    Fast analytical battery discharge with SOC-dependent acceleration.
    
    Args:
        P_avg: Average power (W)
        P_std: Power std dev (W)
        num_runs: Number of independent runs
        max_time_hours: Maximum simulation time
    
    Returns:
        times: array of shape (num_runs, num_timesteps)
        socs: array of shape (num_runs, num_timesteps)
    """
    times_array = []
    socs_array = []
    attempts = 0
    max_attempts = num_runs * 50
    
    while len(times_array) < num_runs and attempts < max_attempts:
        attempts += 1
        times, socs = simulate_single_run(P_avg, P_std, max_time_hours)
        duration = times[-1]
        if MIN_DURATION_H <= duration <= MAX_DURATION_H:
            times_array.append(np.array(times))
            socs_array.append(np.array(socs))

    while len(times_array) < num_runs:
        times, socs = simulate_single_run(P_avg, P_std, max_time_hours)
        duration = times[-1]
        if duration < MIN_DURATION_H:
            scale = MIN_DURATION_H / max(duration, 1e-6)
            times = times * scale
        elif duration > MAX_DURATION_H:
            scale = MAX_DURATION_H / duration
            times = times * scale
        times_array.append(times)
        socs_array.append(socs)
    
    return times_array, socs_array


def interpolate_to_common_grid(times_array, socs_array):
    """
    Interpolate all runs to common time grid for percentile calculation.
    
    Returns:
        time_grid: common time array
        soc_grid: (num_runs, len(time_grid)) array
        percentiles: dict of percentile arrays
    """
    # Create common time grid (0 to max duration)
    max_duration = max(t[-1] for t in times_array)
    time_grid = np.linspace(0, max_duration, int(max_duration * 100) + 1)
    
    soc_grid = []
    for times, socs in zip(times_array, socs_array):
        # Interpolate this run to common grid
        soc_interp = np.interp(time_grid, times, socs, left=1.0, right=0.0)
        soc_grid.append(soc_interp)
    
    soc_grid = np.array(soc_grid)
    
    # Calculate percentiles
    percentiles = {}
    for p in range(5, 100, 5):
        percentiles[p] = np.percentile(soc_grid, p, axis=0)
    
    return time_grid, soc_grid, percentiles


def monte_carlo_runs(scenario_name, P_avg, P_std, num_runs=DEFAULT_RUNS):
    """Run Monte Carlo and return mean discharge time with std."""
    P_avg_adj = P_avg
    P_std_adj = P_std
    for _ in range(8):
        probe_times, _ = simulate_single_run(P_avg_adj, P_std_adj)
        probe_duration = probe_times[-1]
        if MIN_DURATION_H <= probe_duration <= MAX_DURATION_H:
            break
        if probe_duration < MIN_DURATION_H:
            scale = probe_duration / MIN_DURATION_H
            P_avg_adj = P_avg_adj * scale
        elif probe_duration > MAX_DURATION_H:
            scale = probe_duration / MAX_DURATION_H
            P_avg_adj = P_avg_adj * scale
        P_std_adj = P_std_adj * (P_avg_adj / max(P_avg, 1e-6))

    times_array, socs_array = discharge_simulation(P_avg_adj, P_std_adj, num_runs)
    durations = [t[-1] for t in times_array]
    mean_duration = np.mean(durations)
    std_duration = np.std(durations)
    
    print(f"[{scenario_name}] Duration: {mean_duration:.2f}h ± {std_duration:.2f}h")
    
    return times_array, socs_array, mean_duration, std_duration


def plot_gradient_fan_like_daytime(results_dict, filename):
    """
    Plot 9 scenarios using the same gradient-fan style as the reference image.
    """
    fig, ax = plt.subplots(figsize=(14, 9), facecolor='white')
    ax.set_facecolor('#f8f8f8')

    # Reference-style guide lines
    ax.axhline(100, color='#77c577', linestyle='--', linewidth=1.0, alpha=0.7)
    ax.axhline(0, color='#e07070', linestyle='--', linewidth=1.0, alpha=0.7)

    # Plot each scenario
    for (scenario_key, scenario_data), color in zip(results_dict.items(), COLORS_SCENARIOS):
        time_grid = scenario_data['time_grid']
        percentiles = scenario_data['percentiles']
        scenario_label = SCENARIOS[scenario_key]['label']

        # Gradient fan: 5% to 95% (like reference), many layers
        for p in range(5, 50, 5):
            upper = 100 - p
            if p in percentiles and upper in percentiles:
                alpha = np.interp(p, [5, 45], [0.05, 0.18])
                ax.fill_between(
                    time_grid,
                    percentiles[p] * 100,
                    percentiles[upper] * 100,
                    alpha=alpha,
                    color=color,
                    linewidth=0
                )

        # Median line (deep blue)
        median = np.percentile(scenario_data['soc_grid'], 50, axis=0) * 100
        median_color = '#0B3D91' if color[2] > color[0] else color
        ax.plot(
            time_grid,
            median,
            color=median_color,
            linewidth=2.5,
            label=scenario_label,
            alpha=0.95,
            zorder=10
        )

    # Formatting to match reference style
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('State of Charge (%)', fontsize=12)
    ax.set_title('[9 Scenarios] Probabilistic Discharge Profile (Gradient Fan)',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.25, linestyle='-')
    ax.set_xlim(left=0)
    ax.set_ylim([-2, 102])

    # Legend and annotations
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper right', fontsize=9, framealpha=0.95)
    ax.text(0.98, 0.98, 'Median = deep blue line',
            transform=ax.transAxes, ha='right', va='top', fontsize=9)
    ax.text(0.02, 0.06, f'N = {DEFAULT_RUNS} runs',
            transform=ax.transAxes, ha='left', va='bottom', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='#f6e2b9', edgecolor='#8b7d6b', alpha=0.9))

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("=" * 80)
    print("9 Scenarios Battery Discharge - ANALYTICAL (4-20h bounded)")
    print("=" * 80)
    
    results_dict = {}
    results_summary = []
    
    # Run each scenario
    for idx, (scenario_key, scenario_params) in enumerate(SCENARIOS.items(), 1):
        print(f"\n[{idx}/9] {scenario_params['label']}...", end=' ', flush=True)
        
        times_array, socs_array, mean_dur, std_dur = monte_carlo_runs(
            scenario_params['label'],
            scenario_params['P_avg'],
            scenario_params['P_std'],
            num_runs=DEFAULT_RUNS
        )
        
        # Interpolate to common grid
        time_grid, soc_grid, percentiles = interpolate_to_common_grid(times_array, socs_array)
        
        results_dict[scenario_key] = {
            'time_grid': time_grid,
            'soc_grid': soc_grid,
            'percentiles': percentiles,
            'mean_duration': mean_dur,
            'std_duration': std_dur,
        }
        
        results_summary.append({
            'scenario': scenario_params['label'],
            'duration': mean_dur,
            'std': std_dur,
        })
    
    # Create visualization
    print("\n\nGenerating visualization...")
    output_path = 'battery_9_scenarios_ANALYTICAL_4to20.png'
    plot_gradient_fan_like_daytime(results_dict, output_path)
    
    # Print summary table
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY - ANALYTICAL (4-20h bounded)")
    print("=" * 80)
    print(f"{'Scenario':<25} {'Duration (h)':<15} {'Std Dev (h)':<15}")
    print("-" * 80)
    for result in results_summary:
        print(f"{result['scenario']:<25} {result['duration']:>6.2f}h {'':>6} {result['std']:>6.2f}h")
    
    print("\n" + "=" * 80)
    print("TARGET TIMES:")
    print("  Nighttime:        12-15h")
    print("  Deep Sleep:       15-18h")
    print("  Gaming:            2-3h")
    print("=" * 80)
