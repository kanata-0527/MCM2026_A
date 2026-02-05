"""
Monte Carlo Simulation: 100 Runs with Ensemble Density Visualization
=====================================================================
Publication-quality visualization showing all 100 stochastic trajectories
with median trend and a representative single run.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.interpolate import interp1d
from scipy.stats import gaussian_kde
import seaborn as sns
import sys
sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    ScreenModel, CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, eta_T, rk4_step,
    smooth_signal, E_max, T_ambient, P_idle
)

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

# Custom Screen Model with LOGNORMAL duration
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


def run_single_simulation(scenario='day', dt=1.0, t_max=48*3600, seed=None):
    """
    运行单次模拟，返回实际时间和SOC数组（不归一化）。
    
    Returns:
        t_hours: 实际时间（小时）
        SOC_array: SOC值 [0, 1]
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_steps = int(t_max / dt)
    t_array = np.arange(n_steps) * dt
    
    # 初始化模块
    screen = ScreenModelLognormal()
    cpu = CPUModel()
    network = NetworkModel()
    background = BackgroundAppModel()
    gps = GPSModel()
    
    # 初始化存储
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
    
    # 模拟参数（场景只影响功率参数，不限制时间）
    if scenario == 'day':
        lambda_screen = 0.2 / 60  # 每秒0.2/60
        brightness_mean = 500
        brightness_std = 100
        m_bg = 12
        lambda_bg_min = 0.005 / 60
        lambda_bg_max = 0.015 / 60
        # 调整白天功率：降低CPU基功率以延长放电时间到~7小时
        cpu_base = 0.65  # 从0.8降低到0.65（减少约18%）
    else:  # night
        lambda_screen = 0.05 / 60
        brightness_mean = 100
        brightness_std = 30
        m_bg = 8
        lambda_bg_min = 0.002 / 60
        lambda_bg_max = 0.008 / 60
        cpu_base = 0.5  # 夜间更低
    
    # SOC 相关的放电加速系数（SOC越低，放电速率越快）
    # 以0.5为中心，SOC=0.5时系数=1；低SOC更明显加速
    soc_accel_k = 0.6
    soc_accel_gamma = 1.6
    soc_factor_min = 0.70
    soc_factor_max = 1.45

    # 循环模拟：一直运行直到SOC=0（不受场景时间限制）
    for i in range(n_steps - 1):
        # 1. 生成各模块功率
        P_screen[i] = screen.generate_power(dt, lambda_screen, brightness_mean, brightness_std)
        
        # CPU: cpu_base W + 0.8*P_screen coupling + noise
        P_cpu_coupling = 0.8 * P_screen[i]
        P_cpu_noise = np.random.normal(0, 0.1)
        P_cpu[i] = max(0, cpu_base + P_cpu_coupling + P_cpu_noise)
        
        # Network: 0.2W + noise
        P_network[i] = max(0, 0.2 + np.random.normal(0, 0.05))
        
        # Background: Poisson tasks
        P_bg[i] = background.generate_power(dt, m_bg, lambda_bg_min, lambda_bg_max)
        
        # GPS: 周期性开启
        P_gps[i] = gps.generate_power(dt)
        
        # 2. 计算耦合功率
        P_total_raw[i] = P_screen[i] + P_cpu[i] + P_network[i] + P_bg[i] + P_gps[i]
        P_coupling[i] = compute_coupling_power(
            np.array([P_screen[i], P_cpu[i], P_network[i], P_bg[i], P_gps[i]])
        )
        P_total_raw[i] += P_coupling[i]
        
        # 3. RK4步进
        # SOC越低，有效放电越快（模拟内阻上升/效率下降）
        soc_factor = 1.0 + soc_accel_k * ((1.0 - SOC_array[i])**soc_accel_gamma - (0.5**soc_accel_gamma))
        soc_factor = np.clip(soc_factor, soc_factor_min, soc_factor_max)
        P_total_effective = P_total_raw[i] * soc_factor

        SOC_new, SOH_new = rk4_step(
            SOC_array[i], SOH_array[i], P_total_effective, T_array[i], dt
        )
        
        SOC_array[i+1] = SOC_new
        SOH_array[i+1] = SOH_new
        
        # 4. 温度更新
        T_array[i+1] = update_temperature(T_array[i], P_total_raw[i], dt)
        
        # 5. 检查是否放电完成
        if SOC_array[i+1] <= 0:
            SOC_array = SOC_array[:i+2]
            t_array = t_array[:i+2]
            break
    
    # 转换为小时
    t_hours = t_array / 3600.0
    
    return t_hours, SOC_array[:len(t_hours)]


def monte_carlo_1000_runs(scenario='day', n_runs=100):
    """
    运行蒙特卡洛模拟n_runs次。
    
    Returns:
        all_curves: list of (t_hours, SOC_array) tuples
    """
    print(f"\n{'='*70}")
    print(f"Monte Carlo Simulation: {n_runs} Runs ({scenario.capitalize()}time)")
    print(f"{'='*70}")
    
    all_curves = []
    
    for run_id in range(n_runs):
        t_hours, SOC_array = run_single_simulation(scenario=scenario, seed=run_id)
        all_curves.append((t_hours, SOC_array))
        
        if (run_id + 1) % 10 == 0:
            print(f"  Progress: {run_id + 1}/{n_runs} runs completed...")
    
    print(f"  ✓ All {n_runs} runs completed!\n")
    return all_curves


def plot_monte_carlo_scenario(all_curves, scenario='day'):
    """
    Gradient Fan Chart (Confidence Band):
    - Layered fill_between from widest (5%-95%) to narrowest (45%-55%)
    - Creates a "glowing tube" effect with natural opacity stacking
    - Overlaid with median (white) and one random trace (golden dashed)
    """
    scenario_name = 'Daytime' if scenario == 'day' else 'Nighttime'
    
    # ===== DATA PREPARATION =====
    # 1. Calculate all discharge durations
    durations = []
    for t_hours, SOC in all_curves:
        durations.append(t_hours[-1])
    durations = np.array(durations)
    
    # 2. Determine time grid (based on 95th percentile)
    max_time = np.percentile(durations, 95) + 0.5
    t_common = np.linspace(0, max_time, int(max_time * 20) + 1)  # Higher resolution
    
    # 3. Interpolate all curves to common time grid
    soc_interpolated = []
    for t_hours, SOC in all_curves:
        try:
            f = interp1d(t_hours, SOC*100, kind='linear', bounds_error=False, 
                        fill_value=(100, 0))
            soc_at_common_t = f(t_common)
            soc_interpolated.append(soc_at_common_t)
        except:
            pass
    
    soc_interpolated = np.array(soc_interpolated)
    
    # 4. Calculate percentiles (every 5%)
    percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    percentile_values = {}
    for p in percentiles:
        percentile_values[p] = np.percentile(soc_interpolated, p, axis=0)
    
    median_soc = percentile_values[50]
    
    # ===== PLOTTING =====
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    
    # Use a professional blue color for the fan
    fan_color = 'DodgerBlue'
    median_color = '#0B3D91'  # Deep blue in same color family for emphasis
    alpha_per_layer = 0.12
    
    # Layer 1: Widest bands first (5%-95%, 10%-90%, etc.)
    # This creates the "outer glow" effect
    for i in range(len(percentiles) // 2):
        lower_p = percentiles[i]
        upper_p = percentiles[-(i+1)]
        
        lower_bound = percentile_values[lower_p]
        upper_bound = percentile_values[upper_p]
        
        ax.fill_between(t_common, lower_bound, upper_bound, 
                        color=fan_color, alpha=alpha_per_layer, 
                        edgecolor='none', zorder=5+i)
    
        # Layer 2: Median line (deep blue, same color family)
        ax.plot(t_common, median_soc, color=median_color, linewidth=2.8, 
            label='Median (50th Percentile)', zorder=50, linestyle='-')
    
    # ===== FORMATTING =====
    ax.set_xlabel('Time (hours)', fontsize=13, fontweight='bold')
    ax.set_ylabel('State of Charge (%)', fontsize=13, fontweight='bold')
    ax.set_xlim(0, max_time)
    ax.set_ylim(-2, 105)
    
    # Clean grid
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    
    # White background
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Reference lines
    ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color='green', linestyle='--', linewidth=1, alpha=0.3, zorder=2)
    
    # Title and legend
    fig.suptitle(f'[{scenario_name}] Probabilistic Discharge Profile (Gradient Fan)', 
                 fontsize=15, fontweight='bold', y=0.97)
    
    # Minimal note (replace legend)
    ax.text(0.98, 0.98, 'Median = deep blue line', transform=ax.transAxes,
            fontsize=10, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.7, edgecolor='none'))
    
    # Add statistics text box
    mean_duration = np.mean(durations)
    std_duration = np.std(durations)
    textstr = f'Mean: {mean_duration:.2f}h\nStd Dev: {std_duration:.2f}h\nN=100 runs'
    ax.text(0.02, 0.05, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', bbox=dict(boxstyle='round', 
            facecolor='wheat', alpha=0.8, edgecolor='gray'))
    
    plt.tight_layout()
    
    # ===== SAVE =====
    output_path = f'd:/AAAStudying/2025-2026/MCM/MCM_programs/monte_carlo_{scenario}_fan.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"\n{'='*70}")
    print(f"✓ [{scenario_name}] Gradient Fan Chart saved: {output_path}")
    print(f"  - Mean discharge time: {mean_duration:.2f} hours")
    print(f"  - Std deviation: {std_duration:.2f} hours")
    print(f"  - Min duration: {durations.min():.2f} hours")
    print(f"  - Max duration: {durations.max():.2f} hours")
    print(f"{'='*70}")
    
    # Open
    import subprocess
    import os
    if os.path.exists(output_path):
        try:
            subprocess.Popen(['start', '', output_path], shell=True)
        except:
            pass
    
    plt.close(fig)


if __name__ == "__main__":
    # Run 100 simulations for both scenarios
    print("\n" + "="*70)
    print("Starting Monte Carlo Analysis: 100 runs × 2 scenarios")
    print("="*70)
    
    # Daytime scenario
    all_curves_day = monte_carlo_1000_runs(scenario='day', n_runs=100)
    plot_monte_carlo_scenario(all_curves_day, scenario='day')
    
    # Nighttime scenario
    all_curves_night = monte_carlo_1000_runs(scenario='night', n_runs=100)
    plot_monte_carlo_scenario(all_curves_night, scenario='night')
