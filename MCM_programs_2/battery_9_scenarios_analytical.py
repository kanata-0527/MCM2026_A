"""
Simple Battery Model: 9 Scenarios with Analytical Discharge Curves
No RK4 solver needed - use analytical exponential + SOC-dependent acceleration
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# ================================
# Scenario Configurations (Parameters to control discharge rate)
# ================================

scenarios_config = {
    "C1_Nighttime": {
        "P_avg": 2.15,      # Average power (W) → 目标 12-13h
        "P_peak": 3.6,      # Peak power
        "duty_cycle": 0.62, # How "bursty"
    },
    "C2_Deep_Sleep": {
        "P_avg": 2.50,
        "P_peak": 4.0,
        "duty_cycle": 0.66,
    },
    "C3_Background_Audio": {
        "P_avg": 2.90,
        "P_peak": 4.6,
        "duty_cycle": 0.71,
    },
    "C4_Daytime": {
        "P_avg": 3.35,
        "P_peak": 5.3,
        "duty_cycle": 0.75,
    },
    "C5_Offline_Reading": {
        "P_avg": 3.85,
        "P_peak": 6.0,
        "duty_cycle": 0.79,
    },
    "C6_Video_Call": {
        "P_avg": 4.50,
        "P_peak": 6.9,
        "duty_cycle": 0.83,
    },
    "C7_Local_Video": {
        "P_avg": 5.30,
        "P_peak": 7.9,
        "duty_cycle": 0.87,
    },
    "C8_Live_Streaming": {
        "P_avg": 5.85,      # 降低
        "P_peak": 8.6,
        "duty_cycle": 0.89,
    },
    "C9_Hardcore_Gaming": {
        "P_avg": 6.50,      # 提高 → 目标 3.5-4h
        "P_peak": 9.5,
        "duty_cycle": 0.93,
    },
}

# Battery specs
BATTERY_CAPACITY = 5000  # mAh
BATTERY_VOLTAGE = 3.85   # V
ENERGY_CAPACITY = BATTERY_CAPACITY * BATTERY_VOLTAGE / 1000  # Wh


def discharge_with_soc_acceleration(P_avg, P_peak, duty_cycle, seed=None):
    """
    Simulate battery discharge with SOC-dependent acceleration.
    增加随机性以产生明显的置信区间
    
    Returns: (t_array_hours, soc_array_percent)
    """
    if seed is not None:
        np.random.seed(seed)
    
    dt = 10  # 10-second steps
    t_current = 0
    soc = 1.0  # 100%
    energy = ENERGY_CAPACITY
    
    t_array = [0]
    soc_array = [100]
    
    # SOC acceleration parameters (增加随机波动)
    k = 0.6 + np.random.normal(0, 0.15)  # 随机化加速系数
    gamma = 1.6 + np.random.normal(0, 0.2)
    k = np.clip(k, 0.4, 0.8)
    gamma = np.clip(gamma, 1.3, 2.0)
    
    max_time = 48 * 3600  # 48 hours
    
    # 增加基础功率随机漂移
    P_drift = 1.0 + np.random.normal(0, 0.12)  # 每次模拟的功率漂移
    
    while soc > 0 and t_current < max_time:
        # 大幅增加功率随机性
        if np.random.rand() < duty_cycle:
            P = P_avg * P_drift + np.random.normal(0, P_peak * 0.35)  # 增加到35%波动
        else:
            P = P_avg * P_drift * 0.25 + np.random.normal(0, P_peak * 0.15)
        
        P = max(0.05, P)  # Minimum baseline
        
        # SOC-dependent acceleration factor
        soc_factor = 1.0 + k * ((1.0 - soc)**gamma - (0.5**gamma))
        soc_factor = np.clip(soc_factor, 0.70, 1.45)
        
        P_effective = P * soc_factor
        
        # 增加随机效率损失
        efficiency_noise = 1.0 + np.random.normal(0, 0.08)
        P_effective *= efficiency_noise
        
        # Update energy
        energy -= P_effective * (dt / 3600)
        soc = max(0, energy / ENERGY_CAPACITY)
        t_current += dt
        
        if t_current % 360 < dt:  # Log every 6 minutes
            t_array.append(t_current / 3600)
            soc_array.append(soc * 100)
    
    return np.array(t_array), np.array(soc_array)


def monte_carlo_scenario(config, n_runs=100):
    """Run MC simulations for one scenario"""
    curves = []
    for run_id in range(n_runs):
        t_h, soc = discharge_with_soc_acceleration(
            config["P_avg"], config["P_peak"], config["duty_cycle"], seed=run_id
        )
        curves.append((t_h, soc))
    return curves


def plot_gradient_fan(curves, ax, color, scenario_name):
    """Plot one scenario's gradient fan"""
    
    # Extract durations
    durations = np.array([t[-1] for t, _ in curves])
    max_time = np.percentile(durations, 90)
    
    # Interpolate to common time grid
    t_grid = np.linspace(0, min(max_time, 14), 500)
    
    soc_interp = []
    for t_h, soc in curves:
        from scipy.interpolate import interp1d
        f = interp1d(t_h, soc, kind='linear', bounds_error=False, fill_value=(100, 0))
        soc_interp.append(f(t_grid))
    
    soc_interp = np.array(soc_interp)
    
    # Compute percentiles
    percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    pval = {p: np.percentile(soc_interp, p, axis=0) for p in percentiles}
    
    # Draw gradient fan (symmetric around median)
    alpha_base = 0.08
    for i in range(9):
        p_low = percentiles[i]
        p_high = percentiles[18 - i]
        
        ax.fill_between(
            t_grid, pval[p_low], pval[p_high],
            color=color, alpha=alpha_base, edgecolor='none', zorder=5 + i
        )
    
    # Dark median line
    from matplotlib.colors import to_rgb
    rgb = to_rgb(color)
    dark_color = tuple([c * 0.65 for c in rgb])
    ax.plot(t_grid, pval[50], color=dark_color, linewidth=2.5, zorder=100, label=scenario_name)
    
    # Statistics
    mean_duration = np.mean(durations)
    std_duration = np.std(durations)
    
    return mean_duration, std_duration


def main():
    print("=" * 80)
    print("Battery Discharge: 9 Scenarios (Analytical Model)")
    print("=" * 80)
    print(f"Battery capacity: {BATTERY_CAPACITY} mAh = {ENERGY_CAPACITY:.1f} Wh\n")
    
    # Colormap
    cmap = plt.colormaps.get_cmap("coolwarm")
    colors = [cmap(i / 8.0) for i in range(9)]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 9))
    
    results = []
    param_log = []
    
    for idx, (scenario_name, config) in enumerate(scenarios_config.items()):
        print(f"[{idx+1}/9] {scenario_name}...", end=" ", flush=True)
        
        # Run MC simulations
        curves = monte_carlo_scenario(config, n_runs=100)
        
        # Plot
        mean_dur, std_dur = plot_gradient_fan(curves, ax, colors[idx], scenario_name)
        results.append((scenario_name, mean_dur, std_dur))
        
        # Parameter log
        param_str = (
            f"{scenario_name}: "
            f"P_avg={config['P_avg']:.2f}W, "
            f"P_peak={config['P_peak']:.2f}W, "
            f"duty_cycle={config['duty_cycle']:.2f}"
        )
        param_log.append(param_str)
        
        print(f"✓ {mean_dur:.2f}h ± {std_dur:.2f}h")
    
    # Format axes
    ax.set_xlabel("Time (hours)", fontsize=14, fontweight="bold")
    ax.set_ylabel("State of Charge (%)", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 14)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.15, linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    
    # Reference lines
    ax.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.4, zorder=1)
    ax.axhline(100, color="green", linestyle="--", linewidth=1, alpha=0.3, zorder=1)
    
    # Title
    fig.suptitle("Battery Discharge: 9 Usage Scenarios (Gradient Color Representation)", 
                 fontsize=16, fontweight="bold", y=0.97)
    
    # Legend with durations
    legend_text = "\n".join([f"{name}: {dur:.1f}h ± {std:.2f}h" 
                             for name, dur, std in results])
    ax.text(0.98, 0.40, legend_text, transform=ax.transAxes, fontsize=10, 
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.7", facecolor="white", alpha=0.88,
                     edgecolor="gray", linewidth=1.5))
    
    plt.tight_layout()
    
    # Save
    output_path = "d:/AAAStudying/2025-2026/MCM/MCM_programs/battery_9_scenarios_final.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n✓ Plot saved to: {output_path}")
    plt.close()
    
    # Print configuration
    print("\n" + "=" * 80)
    print("PARAMETER CONFIGURATION")
    print("=" * 80)
    for param in param_log:
        print(param)
    
    # Print results
    print("\n" + "=" * 80)
    print("DISCHARGE TIME SUMMARY")
    print("=" * 80)
    print(f"{'Scenario':<25} {'Duration (h)':<20} {'Std Dev (h)':<15}")
    print("-" * 60)
    for name, dur, std in results:
        print(f"{name:<25} {dur:>8.2f}h            {std:>8.2f}h")
    
    # Statistics
    durations = [d for _, d, _ in results]
    print("\n" + "=" * 80)
    print("STATISTICS")
    print("=" * 80)
    print(f"Shortest duration: {min(durations):.2f}h (C9_Hardcore_Gaming)")
    print(f"Longest duration:  {max(durations):.2f}h (C1_Nighttime)")
    print(f"Duration range:    {max(durations) - min(durations):.2f}h")
    print(f"Mean duration:     {np.mean(durations):.2f}h")
    print(f"Median duration:   {np.median(durations):.2f}h")
    
    # Slope analysis
    print("\n" + "=" * 80)
    print("SLOPE STEEPNESS ANALYSIS (Descent Rate)")
    print("=" * 80)
    for idx, (name, dur, _) in enumerate(results):
        avg_slope = 100 / max(dur, 0.1)  # % per hour
        print(f"{name:<25} {avg_slope:>6.1f}% per hour  [Scenario {idx+1}/9]")


if __name__ == "__main__":
    main()
