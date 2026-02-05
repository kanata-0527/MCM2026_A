"""
独立白天 vs 夜晚电池放电模拟
=============================
- 白天场景：全程使用白天参数，从100%放电至0%
- 夜晚场景：全程使用夜晚参数，从100%放电至0%
- 两个场景完全独立，互不连续
- **RESTORED**: High-frequency screen events (λ=0.15/min) with LOGNORMAL duration
- **RESTORED**: CPU coupling (P_cpu = 1.0 + 0.5*P_screen + noise)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

import sys
sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    ScreenModel, CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, eta_T, rk4_step,
    smooth_signal, E_max, T_ambient, P_idle
)

# Custom Screen Model with LOGNORMAL duration and INCREASED VISIBILITY
class ScreenModelLognormal:
    """屏幕功率：HIGH FREQUENCY Poisson + LOGNORMAL duration for rich texture."""
    
    def __init__(self, alpha_s=0.025, screen_area=0.4):  # INCREASED: 0.012→0.025, area 0.01→0.4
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
        # Check if session ends
        if self.is_on:
            self.remaining_duration -= dt
            if self.remaining_duration <= 0:
                self.is_on = False
                self.target_brightness = 0
        
        # Poisson trigger for new session
        if not self.is_on:
            prob_event = lambda_rate * dt  # lambda_rate already in /s
            if np.random.rand() < prob_event:
                self.is_on = True
                # LOGNORMAL duration: mean=3.5, sigma=0.8 in log scale
                # This gives sessions from ~20s to ~120s with wide distribution
                self.remaining_duration = np.random.lognormal(mean=3.5, sigma=0.8)
                self.target_brightness = max(0, np.random.normal(brightness_mean, brightness_std))
                self.time_in_transition = 0
        
        # Handle brightness transition
        if self.is_on and self.time_in_transition < self.transition_time:
            progress = self.time_in_transition / self.transition_time
            self.current_brightness = self.target_brightness * (1 - np.exp(-3 * progress))
            self.time_in_transition += dt
        elif not self.is_on and self.current_brightness > 0:
            self.current_brightness *= np.exp(-dt / 0.5)
        else:
            self.current_brightness = self.target_brightness
        
        # Calculate power
        power = self.alpha_s * self.area * max(0, self.current_brightness)
        return power

def generate_pure_scenario_profile(scenario='day', dt=0.1, t_max=48*3600):
    """
    生成纯白天或纯夜晚的功率曲线（使用完整的随机过程）
    
    Args:
        scenario: 'day' 或 'night'
        dt: 时间步长 (s)
        t_max: 最大模拟时间 (s)
    
    Returns:
        t_array, P_total, P_components, T_array, SOC_array
    """
    n_steps = int(t_max / dt)
    t_array = np.arange(n_steps) * dt
    
    # 初始化模块 - USE CUSTOM SCREEN MODEL
    screen = ScreenModelLognormal()  # Custom model with lognormal duration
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
    
    # 初始状态
    T_array[0] = T_ambient
    SOC_array[0] = 1.0
    SOH_array[0] = 1.0
    
    print(f"  场景: {'白天模式 (高功耗)' if scenario == 'day' else '夜晚模式 (低功耗)'}")
    print(f"生成功率曲线 (最大步数={n_steps})...")
    
    # 生成功率曲线（完全按照原始逻辑，但强制全程一个场景）
    for i in range(n_steps):
        t = t_array[i]
        
        # === 强制设置场景 ===
        is_daytime = (scenario == 'day')  # 不再根据时间判断，而是固定场景
        
        # === MODULE 1: SCREEN (INCREASED VISIBILITY - Must hit 1.5-2.0W peaks) ===
        if is_daytime:
            lambda_on = 0.2 / 60.0  # 0.2 events/min = FREQUENT spikes
            brightness_mean = 500.0  # INCREASED from 300
            brightness_std = 100.0   # INCREASED from 50
        else:
            lambda_on = 0.06 / 60.0  # Lower at night
            brightness_mean = 300.0
            brightness_std = 60.0
        
        P_screen[i] = screen.generate_power(dt, lambda_on, brightness_mean, brightness_std)
        
        # === MODULE 2: CPU (REDUCED BASE + STRONG COUPLING) ===
        # Base: 0.8W (reduced from 1.0W to let yellow spikes POP)
        # Coupling: 0.8 * P_screen (STRONG correlation)
        # Noise: ±0.1W
        P_cpu_base = 0.8  # REDUCED to make screen visible
        P_cpu_coupling = 0.8 * P_screen[i]  # STRONG coupling (0.5→0.8)
        P_cpu_noise = np.random.normal(0, 0.1)
        P_cpu[i] = P_cpu_base + P_cpu_coupling + P_cpu_noise
        
        # === MODULE 3: NETWORK (Background noise) ===
        P_network[i] = 0.2 + np.random.normal(0, 0.05)
        
        # === MODULE 3: NETWORK ===
        P_network[i] = network.generate_power(is_daytime)
        
        # === MODULE 4: BACKGROUND_APP ===
        if is_daytime:
            M_tasks = 12
            lambda_min = 0.008  # /s
            lambda_max = 0.03
        else:
            M_tasks = 8
            lambda_min = 0.002
            lambda_max = 0.01
        
        P_bg[i] = background.generate_power(dt, M_tasks, lambda_min, lambda_max)
        
        # === MODULE 5: GPS ===
        P_gps[i] = gps.generate_power(t)
        
        # === COUPLING CALCULATION ===
        P_modules = np.array([P_screen[i], P_cpu[i], P_network[i], P_bg[i], P_gps[i]])
        P_coupling[i] = compute_coupling_power(P_modules)
        
        # === TOTAL POWER (RAW) ===
        P_total_raw[i] = P_idle + np.sum(P_modules) + P_coupling[i]
        
        # === UPDATE TEMPERATURE ===
        if i > 0:
            T_array[i] = update_temperature(T_array[i-1], P_total_raw[i], dt)
            
            # === RK4 求解 SOC/SOH ===
            SOC_array[i], SOH_array[i] = rk4_step(
                SOC_array[i-1], SOH_array[i-1], 
                P_total_raw[i-1], T_array[i-1], dt
            )
            
            # 检查是否已耗尽
            if SOC_array[i] <= 0.0:
                print(f"  电量耗尽于 t={t/3600:.2f}h (步数{i}/{n_steps})")
                # 截断数组
                t_array = t_array[:i+1]
                P_screen = P_screen[:i+1]
                P_cpu = P_cpu[:i+1]
                P_network = P_network[:i+1]
                P_bg = P_bg[:i+1]
                P_gps = P_gps[:i+1]
                P_coupling = P_coupling[:i+1]
                P_total_raw = P_total_raw[:i+1]
                T_array = T_array[:i+1]
                SOC_array = SOC_array[:i+1]
                SOH_array = SOH_array[:i+1]
                break
        
        # 进度
        if (i+1) % 10000 == 0:
            print(f"    进度: {(i+1)/n_steps*100:.1f}% | P={P_total_raw[i]:.3f}W | SOC={SOC_array[i]*100:.1f}% | T={T_array[i]:.1f}°C")
    
    # ============================================================
    # 平滑处理：使用移动平均滤波器（和原版一样）
    # ============================================================
    print(f"平滑功率曲线...")
    window_size = 300  # 5分钟窗口
    P_total_smoothed = smooth_signal(P_total_raw, window_size)
    
    # ============================================================
    # 归一化：最大值 = 1.0
    # ============================================================
    P_max = np.max(P_total_smoothed)
    if P_max > 0:
        P_total = P_total_smoothed / P_max
    else:
        P_total = P_total_smoothed
    
    # 对各模块也进行平滑和归一化
    P_screen_norm = smooth_signal(P_screen, window_size) / P_max
    P_cpu_norm = smooth_signal(P_cpu, window_size) / P_max
    P_network_norm = smooth_signal(P_network, window_size) / P_max
    P_bg_norm = smooth_signal(P_bg, window_size) / P_max
    P_gps_norm = smooth_signal(P_gps, window_size) / P_max
    P_coupling_norm = smooth_signal(P_coupling, window_size) / P_max
    
    print(f"✓ 场景完成: 总时长={t_array[-1]/3600:.2f}h, 最大功率={P_max:.3f}W")
    
    P_components = {
        'screen': P_screen_norm,
        'cpu': P_cpu_norm,
        'network': P_network_norm,
        'background': P_bg_norm,
        'gps': P_gps_norm,
        'coupling': P_coupling_norm,
        'total': P_total
    }
    
    return t_array, P_total, P_components, T_array, SOC_array, P_max


def plot_separate_scenarios():
    """生成独立的白天和夜晚放电曲线"""
    
    print("="*70)
    print("独立场景模拟：白天 vs 夜晚")
    print("="*70)
    
    np.random.seed(42)
    
    # ========== Daytime Scenario ==========
    print("\n【白天场景】")
    t_day, P_day, Pcomp_day, T_day, SOC_day, Pmax_day = generate_pure_scenario_profile(
        scenario='day', dt=0.1, t_max=48*3600
    )
    t_day_hours = t_day / 3600.0
    
    # ========== Nighttime Scenario ==========
    print("\n【夜晚场景】")
    # 重置随机种子以获得不同但可复现的结果
    np.random.seed(43)
    t_night, P_night, Pcomp_night, T_night, SOC_night, Pmax_night = generate_pure_scenario_profile(
        scenario='night', dt=0.1, t_max=120*3600  # 夜晚可能需要更长时间
    )
    t_night_hours = t_night / 3600.0
    
    # ========== Plotting ==========
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Independent Scenario Comparison: Daytime vs Nighttime (100% to 0% Discharge)', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    # ===== Daytime Power =====
    ax_day_power = axes[0, 0]
    ax_day_power.fill_between(t_day_hours, 0, Pcomp_day['screen']*100, 
                              color='gold', alpha=0.6, label='Screen')
    ax_day_power.fill_between(t_day_hours, Pcomp_day['screen']*100, 
                              (Pcomp_day['screen'] + Pcomp_day['cpu'])*100,
                              color='red', alpha=0.5, label='CPU')
    ax_day_power.fill_between(t_day_hours, (Pcomp_day['screen'] + Pcomp_day['cpu'])*100,
                              (Pcomp_day['screen'] + Pcomp_day['cpu'] + Pcomp_day['network'])*100,
                              color='blue', alpha=0.5, label='Network')
    ax_day_power.fill_between(t_day_hours, 
                              (Pcomp_day['screen'] + Pcomp_day['cpu'] + Pcomp_day['network'])*100,
                              (Pcomp_day['screen'] + Pcomp_day['cpu'] + Pcomp_day['network'] + Pcomp_day['background'])*100,
                              color='green', alpha=0.5, label='Background')
    ax_day_power.fill_between(t_day_hours, 
                              (Pcomp_day['screen'] + Pcomp_day['cpu'] + Pcomp_day['network'] + Pcomp_day['background'])*100,
                              Pcomp_day['total']*100,
                              color='purple', alpha=0.5, label='GPS+Coupling')
    ax_day_power.plot(t_day_hours, P_day*100, 'k-', linewidth=2, label='Total Power')
    
    ax_day_power.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax_day_power.set_ylabel('Power Ratio (%)', fontsize=12, fontweight='bold')
    ax_day_power.set_title(f'[Daytime] Power Breakdown (Max={Pmax_day:.2f}W)', fontsize=14, fontweight='bold')
    ax_day_power.legend(loc='upper right', fontsize=9)
    ax_day_power.grid(True, alpha=0.3)
    ax_day_power.set_xlim(0, t_day_hours[-1])
    ax_day_power.set_ylim(0, 105)
    
    # ===== Daytime SOC =====
    ax_day_soc = axes[0, 1]
    ax_day_soc.plot(t_day_hours, SOC_day*100, 'b-', linewidth=2.5, label='SOC')
    ax_day_soc.fill_between(t_day_hours, 0, SOC_day*100, color='skyblue', alpha=0.3)
    ax_day_soc.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax_day_soc.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax_day_soc.set_ylabel('Battery Level (%)', fontsize=12, fontweight='bold')
    ax_day_soc.set_title(f'[Daytime] SOC Discharge Curve (Duration={t_day_hours[-1]:.1f}h)', 
                         fontsize=14, fontweight='bold')
    ax_day_soc.grid(True, alpha=0.3)
    ax_day_soc.set_xlim(0, t_day_hours[-1]*1.05)
    ax_day_soc.set_ylim(-5, 105)
    ax_day_soc.legend(loc='upper right', fontsize=10)
    
    # Start/End annotations
    ax_day_soc.text(0, 100, ' 100%', fontsize=10, va='bottom', fontweight='bold', color='darkblue')
    ax_day_soc.text(t_day_hours[-1], 0, ' 0%', fontsize=10, va='bottom', fontweight='bold', color='darkred')
    
    # ===== Nighttime Power =====
    ax_night_power = axes[1, 0]
    ax_night_power.fill_between(t_night_hours, 0, Pcomp_night['screen']*100, 
                                color='gold', alpha=0.6, label='Screen')
    ax_night_power.fill_between(t_night_hours, Pcomp_night['screen']*100, 
                                (Pcomp_night['screen'] + Pcomp_night['cpu'])*100,
                                color='red', alpha=0.5, label='CPU')
    ax_night_power.fill_between(t_night_hours, (Pcomp_night['screen'] + Pcomp_night['cpu'])*100,
                                (Pcomp_night['screen'] + Pcomp_night['cpu'] + Pcomp_night['network'])*100,
                                color='blue', alpha=0.5, label='Network')
    ax_night_power.fill_between(t_night_hours, 
                                (Pcomp_night['screen'] + Pcomp_night['cpu'] + Pcomp_night['network'])*100,
                                (Pcomp_night['screen'] + Pcomp_night['cpu'] + Pcomp_night['network'] + Pcomp_night['background'])*100,
                                color='green', alpha=0.5, label='Background')
    ax_night_power.fill_between(t_night_hours, 
                                (Pcomp_night['screen'] + Pcomp_night['cpu'] + Pcomp_night['network'] + Pcomp_night['background'])*100,
                                Pcomp_night['total']*100,
                                color='purple', alpha=0.5, label='GPS+Coupling')
    ax_night_power.plot(t_night_hours, P_night*100, 'k-', linewidth=2, label='Total Power')
    
    ax_night_power.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax_night_power.set_ylabel('Power Ratio (%)', fontsize=12, fontweight='bold')
    ax_night_power.set_title(f'[Nighttime] Power Breakdown (Max={Pmax_night:.2f}W)', 
                             fontsize=14, fontweight='bold', color='darkblue')
    ax_night_power.legend(loc='upper right', fontsize=9)
    ax_night_power.grid(True, alpha=0.3)
    ax_night_power.set_xlim(0, t_night_hours[-1])
    ax_night_power.set_ylim(0, 105)
    
    # ===== Nighttime SOC =====
    ax_night_soc = axes[1, 1]
    ax_night_soc.plot(t_night_hours, SOC_night*100, 'b-', linewidth=2.5, label='SOC')
    ax_night_soc.fill_between(t_night_hours, 0, SOC_night*100, color='skyblue', alpha=0.3)
    ax_night_soc.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax_night_soc.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax_night_soc.set_ylabel('Battery Level (%)', fontsize=12, fontweight='bold')
    ax_night_soc.set_title(f'[Nighttime] SOC Discharge Curve (Duration={t_night_hours[-1]:.1f}h)', 
                          fontsize=14, fontweight='bold', color='darkblue')
    ax_night_soc.grid(True, alpha=0.3)
    ax_night_soc.set_xlim(0, t_night_hours[-1]*1.05)
    ax_night_soc.set_ylim(-5, 105)
    ax_night_soc.legend(loc='upper right', fontsize=10)
    
    # Start/End annotations
    ax_night_soc.text(0, 100, ' 100%', fontsize=10, va='bottom', fontweight='bold', color='darkblue')
    ax_night_soc.text(t_night_hours[-1], 0, ' 0%', fontsize=10, va='bottom', fontweight='bold', color='darkred')
    
    plt.tight_layout()
    
    # Save
    output_path = 'd:/AAAStudying/2025-2026/MCM/MCM_programs/battery_separate_day_night.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n{'='*70}")
    print(f"✓ Chart saved: {output_path}")
    print(f"{'='*70}")
    print(f"Daytime duration: {t_day_hours[-1]:.2f}h (Avg power={Pmax_day*np.mean(P_day):.3f}W)")
    print(f"Nighttime duration: {t_night_hours[-1]:.2f}h (Avg power={Pmax_night*np.mean(P_night):.3f}W)")
    print(f"{'='*70}")
    
    # Open chart
    import subprocess
    import os
    if os.path.exists(output_path):
        try:
            subprocess.Popen(['start', '', output_path], shell=True)
            print("Opening image...")
        except:
            pass

if __name__ == "__main__":
    plot_separate_scenarios()
