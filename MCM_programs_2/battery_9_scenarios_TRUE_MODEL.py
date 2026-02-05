"""
9 Scenarios Battery Discharge - 使用你的真实RK4模型
===================================================
基于 battery_rk4_stochastic_full.py 和 monte_carlo_1000_runs.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import sys

sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, rk4_step, T_ambient
)

class ScreenModelLognormal:
    """你原来的屏幕模型：对数正态分布持续时间"""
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


# ==========================================
# 9个场景配置（基于你的真实参数）
# ==========================================
scenarios_config = {
    "C1_Nighttime": {
        "lambda_screen": 0.05 / 60,
        "brightness_mean": 100,
        "brightness_std": 30,
        "m_bg": 8,
        "lambda_bg_min": 0.002 / 60,
        "lambda_bg_max": 0.008 / 60,
        "cpu_base": 0.50,
        "gps_active": False,
    },
    "C2_Deep_Sleep": {
        "lambda_screen": 0.02 / 60,
        "brightness_mean": 50,
        "brightness_std": 20,
        "m_bg": 5,
        "lambda_bg_min": 0.001 / 60,
        "lambda_bg_max": 0.005 / 60,
        "cpu_base": 0.42,
        "gps_active": False,
    },
    "C3_Background_Audio": {
        "lambda_screen": 0.08 / 60,
        "brightness_mean": 0,
        "brightness_std": 0,
        "m_bg": 10,
        "lambda_bg_min": 0.008 / 60,
        "lambda_bg_max": 0.025 / 60,
        "cpu_base": 0.78,
        "gps_active": False,
    },
    "C4_Daytime": {
        "lambda_screen": 0.2 / 60,
        "brightness_mean": 500,
        "brightness_std": 100,
        "m_bg": 12,
        "lambda_bg_min": 0.005 / 60,
        "lambda_bg_max": 0.015 / 60,
        "cpu_base": 0.65,
        "gps_active": False,
    },
    "C5_Offline_Reading": {
        "lambda_screen": 0.0 / 60,  # Always on
        "brightness_mean": 300,
        "brightness_std": 50,
        "m_bg": 4,
        "lambda_bg_min": 0.0005 / 60,
        "lambda_bg_max": 0.002 / 60,
        "cpu_base": 0.68,
        "gps_active": False,
        "screen_always_on": True,
    },
    "C6_Video_Call": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 500,
        "brightness_std": 80,
        "m_bg": 14,
        "lambda_bg_min": 0.01 / 60,
        "lambda_bg_max": 0.04 / 60,
        "cpu_base": 1.35,
        "gps_active": False,
        "screen_always_on": True,
    },
    "C7_Local_Video": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 520,
        "brightness_std": 80,
        "m_bg": 8,
        "lambda_bg_min": 0.004 / 60,
        "lambda_bg_max": 0.012 / 60,
        "cpu_base": 0.95,
        "gps_active": False,
        "screen_always_on": True,
    },
    "C8_Live_Streaming": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 520,
        "brightness_std": 80,
        "m_bg": 16,
        "lambda_bg_min": 0.018 / 60,
        "lambda_bg_max": 0.055 / 60,
        "cpu_base": 1.65,
        "gps_active": False,
        "screen_always_on": True,
    },
    "C9_Hardcore_Gaming": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 580,
        "brightness_std": 80,
        "m_bg": 18,
        "lambda_bg_min": 0.025 / 60,
        "lambda_bg_max": 0.075 / 60,
        "cpu_base": 2.85,
        "gps_active": True,
        "screen_always_on": True,
    },
}


def run_single_simulation(config, dt=1.0, t_max=48*3600, seed=None):
    """你的原始RK4模拟"""
    if seed is not None:
        np.random.seed(seed)
    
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
    
    T_array[0] = T_ambient
    SOC_array[0] = 1.0
    SOH_array[0] = 1.0
    
    # SOC加速参数（你的原始设定）
    soc_accel_k = 0.6
    soc_accel_gamma = 1.6
    soc_factor_min = 0.70
    soc_factor_max = 1.45
    
    screen_always_on = config.get("screen_always_on", False)
    
    for i in range(n_steps - 1):
        # 屏幕功率
        if screen_always_on:
            P_screen = screen.alpha_s * screen.area * max(0, config["brightness_mean"])
        else:
            P_screen = screen.generate_power(
                dt, config["lambda_screen"], 
                config["brightness_mean"], config["brightness_std"]
            )
        
        # CPU功率（你的原始公式）
        P_cpu_coupling = 0.8 * P_screen
        P_cpu_noise = np.random.normal(0, 0.1)
        P_cpu = max(0, config["cpu_base"] + P_cpu_coupling + P_cpu_noise)
        
        # 网络
        P_network = max(0, 0.2 + np.random.normal(0, 0.05))
        
        # 后台任务
        P_bg = background.generate_power(
            dt, config["m_bg"], 
            config["lambda_bg_min"], config["lambda_bg_max"]
        )
        
        # GPS
        P_gps = gps.generate_power(dt) if config["gps_active"] else 0.0
        
        # 总功率 + 耦合
        P_total_raw = P_screen + P_cpu + P_network + P_bg + P_gps
        P_coupling = compute_coupling_power(
            np.array([P_screen, P_cpu, P_network, P_bg, P_gps])
        )
        P_total_raw += P_coupling
        
        # SOC加速因子
        soc_factor = 1.0 + soc_accel_k * (
            (1.0 - SOC_array[i])**soc_accel_gamma - (0.5**soc_accel_gamma)
        )
        soc_factor = np.clip(soc_factor, soc_factor_min, soc_factor_max)
        P_total_effective = P_total_raw * soc_factor
        
        # RK4步进
        SOC_new, SOH_new = rk4_step(
            SOC_array[i], SOH_array[i], P_total_effective, T_array[i], dt
        )
        
        SOC_array[i+1] = SOC_new
        SOH_array[i+1] = SOH_new
        T_array[i+1] = update_temperature(T_array[i], P_total_raw, dt)
        
        if SOC_array[i+1] <= 0:
            SOC_array = SOC_array[:i+2]
            t_array = t_array[:i+2]
            break
    
    t_hours = t_array / 3600.0
    return t_hours, SOC_array[:len(t_hours)]


def monte_carlo_runs(config, n_runs=100):
    """100次蒙特卡洛模拟"""
    all_curves = []
    for run_id in range(n_runs):
        t_h, soc = run_single_simulation(config, seed=run_id)
        all_curves.append((t_h, soc))
        if (run_id + 1) % 20 == 0:
            print(f"    {run_id + 1}/{n_runs}", flush=True)
    return all_curves


def plot_gradient_fan(all_curves, ax, color, scenario_name):
    """绘制渐变扇形图"""
    durations = np.array([t_h[-1] for t_h, _ in all_curves])
    max_time = np.percentile(durations, 90) + 0.5
    t_common = np.linspace(0, max_time, int(max_time * 20) + 1)
    
    soc_interp = []
    for t_h, soc in all_curves:
        try:
            f = interp1d(t_h, soc * 100, kind='linear', bounds_error=False, fill_value=(100, 0))
            soc_interp.append(f(t_common))
        except:
            pass
    
    soc_interp = np.array(soc_interp)
    
    # 百分位数
    percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    pval = {p: np.percentile(soc_interp, p, axis=0) for p in percentiles}
    
    # 绘制渐变带
    alpha_base = 0.08
    for i in range(9):
        p_low = percentiles[i]
        p_high = percentiles[18 - i]
        ax.fill_between(
            t_common, pval[p_low], pval[p_high],
            color=color, alpha=alpha_base, edgecolor='none', zorder=5 + i
        )
    
    # 中位数线（深色）
    from matplotlib.colors import to_rgb
    rgb = to_rgb(color)
    dark_color = tuple([c * 0.65 for c in rgb])
    ax.plot(t_common, pval[50], color=dark_color, linewidth=2.5, zorder=100)
    
    mean_duration = np.mean(durations)
    std_duration = np.std(durations)
    return mean_duration, std_duration


def main():
    print("=" * 80)
    print("9 Scenarios Battery Discharge - TRUE RK4 MODEL")
    print("=" * 80)
    
    cmap = plt.colormaps.get_cmap("coolwarm")
    colors = [cmap(i / 8.0) for i in range(9)]
    
    fig, ax = plt.subplots(figsize=(16, 9))
    
    results = []
    param_log = []
    
    for idx, (scenario_name, config) in enumerate(scenarios_config.items()):
        print(f"\n[{idx+1}/9] {scenario_name}...")
        
        all_curves = monte_carlo_runs(config, n_runs=100)
        mean_dur, std_dur = plot_gradient_fan(all_curves, ax, colors[idx], scenario_name)
        results.append((scenario_name, mean_dur, std_dur))
        
        param_str = (
            f"{scenario_name}: "
            f"λ_screen={config['lambda_screen']*60:.4f}/min, "
            f"brightness={config['brightness_mean']:.0f}, "
            f"cpu_base={config['cpu_base']:.2f}W, "
            f"m_bg={config['m_bg']}, "
            f"λ_bg=[{config['lambda_bg_min']*60:.5f}, {config['lambda_bg_max']*60:.5f}]/min"
        )
        param_log.append(param_str)
        print(f"  ✓ {mean_dur:.2f}h ± {std_dur:.2f}h")
    
    # 格式化
    ax.set_xlabel("Time (hours)", fontsize=14, fontweight="bold")
    ax.set_ylabel("State of Charge (%)", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 14)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.15, linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    
    ax.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.4, zorder=1)
    ax.axhline(100, color="green", linestyle="--", linewidth=1, alpha=0.3, zorder=1)
    
    fig.suptitle("9 Usage Scenarios: Battery Discharge (RK4 Stochastic Model)", 
                 fontsize=16, fontweight="bold", y=0.97)
    
    # 图例
    legend_text = "\n".join([f"{name}: {dur:.1f}h ± {std:.2f}h" 
                             for name, dur, std in results])
    ax.text(0.98, 0.40, legend_text, transform=ax.transAxes, fontsize=10, 
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.7", facecolor="white", alpha=0.88,
                     edgecolor="gray", linewidth=1.5))
    
    plt.tight_layout()
    
    output_path = "d:/AAAStudying/2025-2026/MCM/MCM_programs/battery_9_scenarios_TRUE_MODEL.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n✓ Saved: {output_path}")
    plt.close()
    
    # 打印参数
    print("\n" + "=" * 80)
    print("PARAMETER CONFIGURATION (YOUR TRUE MODEL)")
    print("=" * 80)
    for param in param_log:
        print(param)
    
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Scenario':<25} {'Duration (h)':<20} {'Std Dev (h)':<15}")
    print("-" * 60)
    for name, dur, std in results:
        print(f"{name:<25} {dur:>8.2f}h            {std:>8.2f}h")
    
    durations = [d for _, d, _ in results]
    print(f"\nMin: {min(durations):.2f}h, Max: {max(durations):.2f}h")
    print(f"Range: {max(durations) - min(durations):.2f}h")


if __name__ == "__main__":
    main()
