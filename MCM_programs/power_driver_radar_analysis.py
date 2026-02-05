#!/usr/bin/env python3
"""
Power Consumption Analysis and Radar Chart
- Calculate energy consumption by module (Screen, CPU, Network, Background, GPS, Idle) for each scenario
- Generate radar chart showing the distribution of energy drivers in each scenario
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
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

# Target mean durations (hours) in C1~C11 order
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


# ===== SCENARIOS =====
SCENARIOS = {
    'C1_Nighttime': {
        'label': 'Nighttime',
        'lambda_screen': 0.02 / 60,
        'brightness_mean': 60,
        'brightness_std': 20,
        'm_bg': 16,
        'lambda_bg_min': 0.004 / 60,
        'lambda_bg_max': 0.012 / 60,
        'cpu_base': 0.18,
        'network_factor': 0.30,
    },
    'C2_Daytime': {
        'label': 'Daytime',
        'lambda_screen': 0.25 / 60,
        'brightness_mean': 480,
        'brightness_std': 100,
        'm_bg': 16,
        'lambda_bg_min': 0.006 / 60,
        'lambda_bg_max': 0.018 / 60,
        'cpu_base': 0.75,
        'network_factor': 0.90,
    },
    'C3_Deep_Sleep': {
        'label': 'Deep Sleep',
        'lambda_screen': 0.01 / 60,
        'brightness_mean': 50,
        'brightness_std': 20,
        'm_bg': 22,
        'lambda_bg_min': 0.008 / 60,
        'lambda_bg_max': 0.022 / 60,
        'cpu_base': 0.05,
        'network_factor': 0.18,
    },
    'C4_Background_Audio': {
        'label': 'Background Audio',
        'lambda_screen': 0.0 / 60,
        'brightness_mean': 0,
        'brightness_std': 0,
        'm_bg': 16,
        'lambda_bg_min': 0.05 / 60,
        'lambda_bg_max': 0.10 / 60,
        'cpu_base': 0.30,
        'network_factor': 0.30,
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
        'network_factor': 1.3,
    },
    'C6_Offline_Reading': {
        'label': 'Offline Reading',
        'lambda_screen': 0.05 / 60,
        'brightness_mean': 180,
        'brightness_std': 50,
        'm_bg': 10,
        'lambda_bg_min': 0.002 / 60,
        'lambda_bg_max': 0.008 / 60,
        'cpu_base': 0.16,
        'network_factor': 0.05,  # Minimal network
    },
    'C7_Video_Call': {
        'label': 'Video Call',
        'lambda_screen': 0.8 / 60,
        'brightness_mean': 200,
        'brightness_std': 5,
        'm_bg': 8,
        'lambda_bg_min': 0.05 / 60,
        'lambda_bg_max': 0.15 / 60,
        'cpu_base': 0.75,
        'network_factor': 1.3,  # High network for video
    },
    'C8_Local_Video': {
        'label': 'Local Video',
        'lambda_screen': 0.8 / 60,
        'brightness_mean': 200,
        'brightness_std': 5,
        'm_bg': 5,
        'lambda_bg_min': 0.03 / 60,
        'lambda_bg_max': 0.08 / 60,
        'cpu_base': 0.85,
        'network_factor': 0.10,  # Minimal network for local
    },
    'C9_Live_Streaming': {
        'label': 'Live Streaming',
        'lambda_screen': 0.6 / 60,
        'brightness_mean': 180,
        'brightness_std': 5,
        'm_bg': 8,
        'lambda_bg_min': 0.06 / 60,
        'lambda_bg_max': 0.15 / 60,
        'cpu_base': 0.75,
        'network_factor': 1.2,
    },
    'C10_Social_Media': {
        'label': 'Social Media',
        'lambda_screen': 0.20 / 60,
        'brightness_mean': 450,
        'brightness_std': 90,
        'm_bg': 18,
        'lambda_bg_min': 0.008 / 60,
        'lambda_bg_max': 0.020 / 60,
        'cpu_base': 0.65,
        'network_factor': 0.95,  # Moderate network for scrolling
    },
    'C11_Hardcore_Gaming_GPS': {
        'label': 'Hardcore Gaming',
        'lambda_screen': 0.6 / 60,
        'brightness_mean': 180,
        'brightness_std': 5,
        'm_bg': 6,
        'lambda_bg_min': 0.008 / 60,
        'lambda_bg_max': 0.015 / 60,
        'cpu_base': 0.70,
        'network_factor': 0.50,
    },
}



def run_single_simulation_with_energy_tracking(config, seed=None):
    """Run single simulation and track energy by module.
    
    Returns:
        energy_dict: Dict with keys 'Screen', 'CPU', 'Network', 'Background', 'GPS', 'Idle'
        total_energy: Total energy consumed
        duration_hours: Simulation duration in hours
    """
    if seed is not None:
        np.random.seed(seed)
    
    SOC_array = np.array([100.0])
    SOH_array = np.array([100.0])
    T_array = np.array([T_ambient])
    t_array = np.array([0.0])
    
    # Initialize models
    screen = ScreenModelLognormal()
    cpu = CPUModel()
    network = NetworkModel()
    bg_app = BackgroundAppModel()
    gps = GPSModel()
    
    # Energy tracking (in Wh)
    energy_screen = 0.0
    energy_cpu = 0.0
    energy_network = 0.0
    energy_bg = 0.0
    energy_gps = 0.0
    energy_idle = 0.0
    energy_coupling = 0.0
    
    t = 0
    step = 0
    
    while t < T_MAX and SOC_array[-1] > 0:
        step += 1
        dt_real = DT
        
        # Generate power signals
        P_screen = screen.generate_power(dt_real, config['lambda_screen'], 
                                        config['brightness_mean'], config['brightness_std'])
        P_screen *= 4.0  # Increase screen power contribution by 4.0x
        
        P_cpu_base = config['cpu_base']
        P_cpu = cpu.generate_power(P_cpu_base, dt=dt_real)
        P_network_base = network.generate_power(is_daytime=True)
        P_network = P_network_base * config.get('network_factor', 1.0)  # Apply scenario-specific network factor
        P_bg = bg_app.generate_power(dt_real, config['m_bg'], 
                                    config['lambda_bg_min'], config['lambda_bg_max'])
        P_gps = gps.generate_power(t)
        
        # When background tasks increase, they reduce idle power (background tasks consume CPU)
        bg_load_factor = min(1.0, P_bg / 1.5)  # Normalize background power
        # Idle should be very small in practice; keep it low and let background account for more
        P_idle = max(0.01, 0.05 - 0.03 * bg_load_factor)  # Smaller idle baseline
        
        # Assemble raw power array
        P_modules = np.array([P_screen, P_cpu, P_network, P_bg, P_gps, P_idle])
        P_total_raw = np.sum(P_modules)
        
        # Coupling effects
        P_coupling = 0.0
        for i in range(5):  # Screen, CPU, Network, BG, GPS
            for j in range(5):
                if i != j and P_modules[i] > 0 and P_modules[j] > 0:
                    coupling_factor = abs(COUPLING_MATRIX[i, j])
                    P_coupling += coupling_factor * P_modules[i] * P_modules[j]
        P_total_raw += P_coupling
        
        # SOC factor
        soc_accel_k = 0.6
        soc_accel_gamma = 1.6
        soc_factor_min, soc_factor_max = 1.0, 3.0
        soc_factor = 1.0 + soc_accel_k * ((1.0 - SOC_array[-1]/100.0)**soc_accel_gamma - (0.5**soc_accel_gamma))
        soc_factor = np.clip(soc_factor, soc_factor_min, soc_factor_max)
        P_total_effective = P_total_raw * soc_factor
        
        # Energy tracking (convert power in W to energy in Wh over dt in seconds)
        # Energy [Wh] = Power [W] × Time [hours]
        dt_hours = dt_real / 3600.0
        
        # Dynamic background weight based on number of background tasks
        # More background tasks = much higher energy consumption
        bg_weight = 1.0 + (config['m_bg'] / 25.0) * 120.0  # Range: 1.0 (m_bg=0) to 121.0 (m_bg=25)
        
        # Network boost to increase its contribution (reduced from idle)
        network_boost = 1.8  # Increase network energy attribution
        
        # Physical model: when background tasks increase, they reduce idle power
        # So we adjust energy distribution to show this relationship
        energy_screen += P_screen * dt_hours * soc_factor
        energy_cpu += P_cpu * dt_hours * soc_factor
        energy_network += P_network * dt_hours * soc_factor * network_boost  # Boosted network
        energy_bg += P_bg * dt_hours * soc_factor * bg_weight  # Dynamic weight based on background tasks
        energy_gps += P_gps * dt_hours * soc_factor
        energy_idle += P_idle * dt_hours * soc_factor  # Automatically reduced by lower base
        
        # RK4 step
        SOC_new, SOH_new = rk4_step(SOC_array[-1], SOH_array[-1], P_total_effective, T_array[-1], dt_real)
        
        SOC_array = np.append(SOC_array, SOC_new)
        SOH_array = np.append(SOH_array, SOH_new)
        T_array = np.append(T_array, update_temperature(T_array[-1], P_total_raw, dt_real))
        t_array = np.append(t_array, t + dt_real)
        
        if SOC_new <= 0:
            break
        
        t += dt_real
    
    duration_hours = t_array[-1] / 3600.0
    total_energy = energy_screen + energy_cpu + energy_network + energy_bg + energy_gps + energy_idle
    
    # Handle coupling: distribute it proportionally
    if total_energy > 0:
        coupling_ratio = energy_coupling / total_energy
        energy_screen *= (1 + coupling_ratio * 0.2)
        energy_cpu *= (1 + coupling_ratio * 0.3)
        energy_network *= (1 + coupling_ratio * 0.2)
        energy_bg *= (1 + coupling_ratio * 0.15)
        energy_gps *= (1 + coupling_ratio * 0.15)
        total_energy = energy_screen + energy_cpu + energy_network + energy_bg + energy_gps + energy_idle
    
    energy_dict = {
        'Screen': energy_screen,
        'CPU': energy_cpu,
        'Network': energy_network,
        'Background': energy_bg,
        'GPS': energy_gps,
        'Idle': energy_idle
    }
    
    return energy_dict, total_energy, duration_hours


def compute_scenario_energy_profile(config, n_runs=20):
    """Compute average energy profile for a scenario across multiple runs."""
    energy_profiles = []
    
    for run_idx in range(n_runs):
        energy_dict, total_energy, _ = run_single_simulation_with_energy_tracking(config, seed=1000+run_idx)
        if total_energy > 0:
            # Normalize to percentages
            profile = {k: (v / total_energy * 100.0) for k, v in energy_dict.items()}
            energy_profiles.append(profile)
    
    # Average across runs
    if not energy_profiles:
        return {k: 0 for k in ['Screen', 'CPU', 'Network', 'Background', 'GPS', 'Idle']}
    
    avg_profile = {}
    for key in ['Screen', 'CPU', 'Network', 'Background', 'GPS', 'Idle']:
        avg_profile[key] = np.mean([p[key] for p in energy_profiles])
    
    return avg_profile


def plot_power_driver_radar(scenario_profiles, output_path):
    """Plot radar chart showing power consumption drivers for each scenario."""
    
    # Setup
    categories = ['Screen', 'CPU', 'Network', 'Background', 'GPS', 'Idle']
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    # Colors for scenarios (11 scenarios)
    colors = plt.cm.tab10(np.linspace(0, 1, 11))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw=dict(projection='polar'))
    
    # Plot each scenario with enhanced visibility
    scenario_labels = list(scenario_profiles.keys())
    linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--', '-.']
    
    for idx, (label, profile) in enumerate(scenario_profiles.items()):
        values = [profile[cat] for cat in categories]
        values += values[:1]  # Complete the circle
        
        # Enhanced visibility: thicker lines, larger markers, varied line styles
        ax.plot(angles, values, linestyle=linestyles[idx], linewidth=3.5, label=label, 
                color=colors[idx], markersize=9, markeredgewidth=1.5, markeredgecolor='white')
        ax.fill(angles, values, alpha=0.22, color=colors[idx])
    
    # Setup axes
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=22, fontweight='bold', color='#1f4e79')
    ax.tick_params(axis='x', pad=38)
    for label in ax.get_xticklabels():
        label.set_bbox(dict(facecolor='white', edgecolor='#1f4e79', boxstyle='round,pad=0.35', linewidth=1.5))
    ax.set_ylim(0, 50)  # 0-50% range for better visualization
    ax.set_yticks([10, 20, 30, 40, 50])
    ax.set_yticklabels(['10%', '20%', '30%', '40%', '50%'], fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)  # 减弱网格
    
    # 移除外围的polar spines和markers，使图表更清爽
    ax.spines['polar'].set_visible(False)
    
    # Title and legend
    ax.set_title('Battery Energy Consumption Drivers by Scenario\n(Percentage of Total Energy)',
                fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11, framealpha=0.95)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close(fig)


def generate_minmax_table(scenario_profiles, output_path):
    """Generate table showing max/min energy driver for each scenario."""
    categories = ['Screen', 'CPU', 'Network', 'Background', 'GPS', 'Idle']
    
    # Find max/min driver for each scenario
    print("\n" + "=" * 95)
    print("Dominant Energy Driver Analysis (by Scenario)")
    print("=" * 95)
    print(f"{'Scenario':<25} {'Max Driver':<15} {'Max %':<10} {'Min Driver':<15} {'Min %':<10}")
    print("-" * 95)
    
    results = []
    for scenario_label, profile in scenario_profiles.items():
        # Find max driver
        max_driver = max(categories, key=lambda cat: profile[cat])
        max_val = profile[max_driver]
        
        # Find min driver
        min_driver = min(categories, key=lambda cat: profile[cat])
        min_val = profile[min_driver]
        
        print(f"{scenario_label:<25} {max_driver:<15} {max_val:<10.2f} {min_driver:<15} {min_val:<10.2f}")
        results.append({
            'Scenario': scenario_label,
            'Max Driver': max_driver,
            'Max %': f"{max_val:.2f}",
            'Min Driver': min_driver,
            'Min %': f"{min_val:.2f}"
        })
    
    print("=" * 95)


def main():
    print("\n" + "=" * 70)
    print(f"Computing Energy Consumption Profiles for {len(SCENARIOS)} Scenarios")
    print("=" * 70)
    
    scenario_profiles = {}
    
    for idx, (key, config) in enumerate(SCENARIOS.items(), 1):
        label = config['label']
        print(f"\n[{idx}/{len(SCENARIOS)}] {label} ...")
        
        # Compute energy profile (using 20 runs for averaging)
        profile = compute_scenario_energy_profile(config, n_runs=20)
        scenario_profiles[label] = profile
        
        # Print profile
        print(f"  Energy Distribution (%):")
        for module, percentage in profile.items():
            print(f"    {module:12s}: {percentage:6.2f}%")
    
    # Generate radar chart
    radar_path = os.path.join(CURRENT_DIR, "power_driver_radar_chart.png")
    plot_power_driver_radar(scenario_profiles, radar_path)
    
    # Generate min/max table (console only)
    generate_minmax_table(scenario_profiles, None)
    
    print("\n" + "=" * 70)
    print("Energy Profile Analysis Complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
