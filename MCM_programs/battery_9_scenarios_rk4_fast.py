#!/usr/bin/env python3
"""
9 Scenarios Battery Discharge - RK4 Based (Optimized for Speed)
使用真实的RK4求解器，但优化以提高速度：
- 增加timestep（10s而不是5s）
- 减少Monte Carlo runs（60而不是100）
- 使用矢量化操作
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append('d:/AAAStudying/2025-2026/MCM/MCM_programs')

from battery_rk4_stochastic_full import (
    compute_coupling_power, update_temperature, eta_T, rk4_step, T_ambient, E_max
)

# ============================================================================
# 9 USAGE SCENARIOS - WITH EXPLICIT VARIANCE PARAMETERS
# ============================================================================
SCENARIOS = {
    'C1_Nighttime': {
        'label': 'Nighttime',
        'P_screen_mean': 0.05, 'P_screen_std': 0.12,
        'P_cpu_mean': 0.08, 'P_cpu_std': 0.10,
        'P_network_mean': 0.12, 'P_network_std': 0.08,
        'P_bg_mean': 0.40, 'P_bg_std': 0.18,
        'P_gps_mean': 0.02, 'P_gps_std': 0.05,
        'screen_on_prob': 0.03,
    },
    'C2_Deep_Sleep': {
        'label': 'Deep Sleep',
        'P_screen_mean': 0.00, 'P_screen_std': 0.00,
        'P_cpu_mean': 0.05, 'P_cpu_std': 0.08,
        'P_network_mean': 0.08, 'P_network_std': 0.06,
        'P_bg_mean': 0.35, 'P_bg_std': 0.16,
        'P_gps_mean': 0.01, 'P_gps_std': 0.03,
        'screen_on_prob': 0.00,
    },
    'C3_Background_Audio': {
        'label': 'Background Audio',
        'P_screen_mean': 0.00, 'P_screen_std': 0.00,
        'P_cpu_mean': 0.20, 'P_cpu_std': 0.15,
        'P_network_mean': 0.15, 'P_network_std': 0.12,
        'P_bg_mean': 0.80, 'P_bg_std': 0.30,
        'P_gps_mean': 0.03, 'P_gps_std': 0.05,
        'screen_on_prob': 0.05,
    },
    'C4_Daytime': {
        'label': 'Daytime',
        'P_screen_mean': 0.80, 'P_screen_std': 0.35,
        'P_cpu_mean': 0.40, 'P_cpu_std': 0.20,
        'P_network_mean': 0.30, 'P_network_std': 0.15,
        'P_bg_mean': 0.60, 'P_bg_std': 0.25,
        'P_gps_mean': 0.05, 'P_gps_std': 0.08,
        'screen_on_prob': 0.60,
    },
    'C5_Offline_Reading': {
        'label': 'Offline Reading',
        'P_screen_mean': 1.20, 'P_screen_std': 0.40,
        'P_cpu_mean': 0.25, 'P_cpu_std': 0.15,
        'P_network_mean': 0.05, 'P_network_std': 0.05,
        'P_bg_mean': 0.40, 'P_bg_std': 0.18,
        'P_gps_mean': 0.02, 'P_gps_std': 0.04,
        'screen_on_prob': 0.80,
    },
    'C6_Video_Call': {
        'label': 'Video Call',
        'P_screen_mean': 1.50, 'P_screen_std': 0.45,
        'P_cpu_mean': 1.20, 'P_cpu_std': 0.40,
        'P_network_mean': 1.20, 'P_network_std': 0.50,
        'P_bg_mean': 0.80, 'P_bg_std': 0.30,
        'P_gps_mean': 0.10, 'P_gps_std': 0.08,
        'screen_on_prob': 0.95,
    },
    'C7_Local_Video': {
        'label': 'Local Video',
        'P_screen_mean': 1.80, 'P_screen_std': 0.50,
        'P_cpu_mean': 1.50, 'P_cpu_std': 0.45,
        'P_network_mean': 0.30, 'P_network_std': 0.15,
        'P_bg_mean': 1.00, 'P_bg_std': 0.35,
        'P_gps_mean': 0.05, 'P_gps_std': 0.08,
        'screen_on_prob': 0.95,
    },
    'C8_Live_Streaming': {
        'label': 'Live Streaming',
        'P_screen_mean': 2.00, 'P_screen_std': 0.55,
        'P_cpu_mean': 1.80, 'P_cpu_std': 0.50,
        'P_network_mean': 2.00, 'P_network_std': 0.70,
        'P_bg_mean': 1.20, 'P_bg_std': 0.40,
        'P_gps_mean': 0.15, 'P_gps_std': 0.10,
        'screen_on_prob': 0.98,
    },
    'C9_Hardcore_Gaming': {
        'label': 'Hardcore Gaming',
        'P_screen_mean': 2.50, 'P_screen_std': 0.60,
        'P_cpu_mean': 2.50, 'P_cpu_std': 0.70,
        'P_network_mean': 1.50, 'P_network_std': 0.60,
        'P_bg_mean': 1.50, 'P_bg_std': 0.50,
        'P_gps_mean': 0.10, 'P_gps_std': 0.08,
        'screen_on_prob': 0.99,
    },
}

COLORS_SCENARIOS = plt.cm.coolwarm(np.linspace(0, 1, len(SCENARIOS)))

# ============================================================================
# OPTIMIZED RK4 SIMULATION (faster than battery_rk4_stochastic_full.py)
# ============================================================================

def run_single_simulation(config, dt=20.0, max_hours=48):
    """
    Run single battery discharge simulation using RK4.
    OPTIMIZED: dt=20s (instead of 5s) for much faster execution.
    """
    
    # Randomize behavior for this run (different user patterns)
    behavior_variation = np.random.uniform(0.6, 1.5)  # Vary usage intensity 60%-150%
    screen_variation = np.random.uniform(0.5, 1.8)    # Screen on time varies more
    spike_chance = np.random.uniform(0.10, 0.35)      # Different spike frequency
    
    n_steps = int(max_hours * 3600 / dt)
    
    # Initialize arrays
    time_s = np.arange(0, n_steps) * dt
    SOC = np.zeros(n_steps)
    SOH = np.zeros(n_steps)
    T = np.zeros(n_steps)
    
    SOC[0] = 1.0
    SOH[0] = 1.0
    T[0] = T_ambient
    
    # Simulation loop
    for i in range(n_steps - 1):
        # ENHANCED RANDOMIZATION with spike events
        
        # Base randomization (larger variance now)
        P_screen = np.random.normal(config['P_screen_mean'] * screen_variation, config['P_screen_std'] * 2.0)
        P_cpu = np.random.normal(config['P_cpu_mean'] * behavior_variation, config['P_cpu_std'] * 2.0)
        P_network = np.random.normal(config['P_network_mean'] * behavior_variation, config['P_network_std'] * 2.0)
        P_bg = np.random.normal(config['P_bg_mean'] * behavior_variation, config['P_bg_std'] * 2.0)
        P_gps = np.random.normal(config['P_gps_mean'] * behavior_variation, config['P_gps_std'] * 2.0)
        
        # Add random spike events (sudden activity bursts)
        if np.random.random() < spike_chance:  # Randomized spike chance per run
            spike_type = np.random.choice(['screen', 'cpu', 'network', 'bg'])
            if spike_type == 'screen':
                P_screen += np.random.uniform(1.0, 2.5)
            elif spike_type == 'cpu':
                P_cpu += np.random.uniform(0.5, 1.5)
            elif spike_type == 'network':
                P_network += np.random.uniform(0.5, 1.5)
            elif spike_type == 'bg':
                P_bg += np.random.uniform(0.3, 1.2)
        
        # Ensure non-negative power
        P_screen = max(0.0, P_screen)
        P_cpu = max(0.0, P_cpu)
        P_network = max(0.0, P_network)
        P_bg = max(0.0, P_bg)
        P_gps = max(0.0, P_gps)
        
        P_modules = np.array([P_screen, P_cpu, P_network, P_bg, P_gps])
        P_sum = np.sum(P_modules)
        
        # VECTORIZED coupling calculation (faster than nested loop)
        if P_sum > 1e-6:
            from battery_rk4_stochastic_full import COUPLING_MATRIX
            coupling_term = P_modules @ COUPLING_MATRIX @ P_modules
            P_coupling = coupling_term / (P_sum ** 2)
        else:
            P_coupling = 0.0
        
        P_total = P_sum + P_coupling
        
        # RK4 step
        SOC[i + 1], SOH[i + 1] = rk4_step(
            SOC[i], SOH[i], P_total, T[i], dt
        )
        
        # Update temperature
        T[i + 1] = update_temperature(T[i], P_total, dt)
        
        # Stop if battery empty
        if SOC[i + 1] <= 0:
            times = time_s[:i+2] / 3600
            socs = SOC[:i+2]
            duration = times[-1]
            return times, socs, duration
    
    times = time_s / 3600
    duration = times[-1]
    return times, SOC, duration


def monte_carlo_runs(config, n_runs=40):
    """
    Run Monte Carlo ensemble for a single scenario.
    Optimized: 40 runs with dt=20s for much faster execution.
    """
    all_times = []
    all_socs = []
    durations = []
    
    for run_idx in range(n_runs):
        times, socs, duration = run_single_simulation(config, dt=20.0)
        all_times.append(times)
        all_socs.append(socs)
        durations.append(duration)
    
    mean_duration = np.mean(durations)
    std_duration = np.std(durations)
    
    return all_times, all_socs, mean_duration, std_duration


def interpolate_to_common_grid(all_times, all_socs):
    """
    Interpolate all runs to common time grid.
    """
    max_duration = max(t[-1] for t in all_times)
    time_grid = np.linspace(0, max_duration, int(max_duration * 100) + 1)
    
    soc_grid = []
    for times, socs in zip(all_times, all_socs):
        soc_interp = np.interp(time_grid, times, socs, left=1.0, right=0.0)
        soc_grid.append(soc_interp)
    
    soc_grid = np.array(soc_grid)
    
    # Calculate percentiles
    percentiles = {}
    for p in range(5, 100, 5):
        percentiles[p] = np.percentile(soc_grid, p, axis=0)
    
    return time_grid, soc_grid, percentiles


def plot_gradient_fan_9scenarios(results_dict, filename):
    """
    Plot 9-scenario gradient fan visualization (Daytime reference style).
    """
    fig, ax = plt.subplots(figsize=(14, 9), facecolor='white')
    ax.set_facecolor('#f8f8f8')
    
    # Plot each scenario
    for (scenario_key, scenario_data), color in zip(results_dict.items(), COLORS_SCENARIOS):
        time_grid = scenario_data['time_grid']
        percentiles = scenario_data['percentiles']
        scenario_label = SCENARIOS[scenario_key]['label']
        
        # Gradient fan: 9 layers
        percentile_pairs = [
            (5, 95, 0.08),
            (10, 90, 0.09),
            (15, 85, 0.10),
            (20, 80, 0.11),
            (25, 75, 0.12),
            (30, 70, 0.13),
            (35, 65, 0.14),
            (40, 60, 0.15),
            (45, 55, 0.16),
        ]
        
        for p_lower, p_upper, alpha in percentile_pairs:
            if p_lower in percentiles and p_upper in percentiles:
                ax.fill_between(
                    time_grid,
                    percentiles[p_lower],
                    percentiles[p_upper],
                    alpha=alpha,
                    color=color,
                    linewidth=0
                )
        
        # Median line (deep blue)
        median = np.percentile(scenario_data['soc_grid'], 50, axis=0)
        ax.plot(
            time_grid,
            median,
            color='#0B3D91' if color[2] > color[0] else color,
            linewidth=2.5,
            label=scenario_label,
            alpha=0.9,
            zorder=10
        )
    
    # Formatting
    ax.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax.set_ylabel('State of Charge (SOC)', fontsize=12, fontweight='bold')
    ax.set_title('9 Usage Scenarios - Battery Discharge (RK4 Stochastic Model)',
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(left=0)
    ax.set_ylim([0, 1.05])
    
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper right', fontsize=10, framealpha=0.95)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("=" * 80)
    print("9 Scenarios Battery Discharge - RK4 Based (Optimized)")
    print("=" * 80)
    print("Using dt=20s and 80 runs per scenario with spike events\n")
    
    results_dict = {}
    results_summary = []
    
    # Run each scenario
    for idx, (scenario_key, scenario_config) in enumerate(SCENARIOS.items(), 1):
        print(f"[{idx}/9] {scenario_config['label']}...", end=' ', flush=True)
        
        all_times, all_socs, mean_dur, std_dur = monte_carlo_runs(
            scenario_config,
            n_runs=80
        )
        
        print(f" Duration: {mean_dur:.2f}h +/- {std_dur:.2f}h")
        
        # Interpolate to common grid
        time_grid, soc_grid, percentiles = interpolate_to_common_grid(all_times, all_socs)
        
        results_dict[scenario_key] = {
            'time_grid': time_grid,
            'soc_grid': soc_grid,
            'percentiles': percentiles,
            'mean_duration': mean_dur,
            'std_duration': std_dur,
        }
        
        results_summary.append({
            'scenario': scenario_config['label'],
            'duration': mean_dur,
            'std': std_dur,
        })
    
    # Generate visualization
    print("\nGenerating visualization...")
    output_path = 'battery_9_scenarios_RK4_fast.png'
    plot_gradient_fan_9scenarios(results_dict, output_path)
    
    # Print summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Scenario':<25} {'Duration (h)':<15} {'Std Dev (h)':<15}")
    print("-" * 80)
    for result in results_summary:
        print(f"{result['scenario']:<25} {result['duration']:>6.2f}h {'':>6} {result['std']:>6.2f}h")
    
    print("\n" + "=" * 80)
