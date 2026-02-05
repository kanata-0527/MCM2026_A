"""
9 Scenarios Battery Discharge - 用那张Daytime图的绘图风格
快速分析模型 + 高质量梯度扇形可视化
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import sys

sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')

# ==========================================
# 快速分析模型（不用RK4，但保留参数逻辑）
# ==========================================

BATTERY_CAPACITY = 5000  # mAh
BATTERY_VOLTAGE = 3.85   # V
ENERGY_CAPACITY = BATTERY_CAPACITY * BATTERY_VOLTAGE / 1000  # Wh

scenarios_config = {
    "C1_Nighttime": {"P_avg": 0.65, "P_std": 0.15},
    "C2_Deep_Sleep": {"P_avg": 0.55, "P_std": 0.12},
    "C3_Background_Audio": {"P_avg": 1.10, "P_std": 0.20},
    "C4_Daytime": {"P_avg": 1.45, "P_std": 0.25},
    "C5_Offline_Reading": {"P_avg": 1.75, "P_std": 0.25},
    "C6_Video_Call": {"P_avg": 2.40, "P_std": 0.35},
    "C7_Local_Video": {"P_avg": 2.85, "P_std": 0.40},
    "C8_Live_Streaming": {"P_avg": 3.65, "P_std": 0.50},
    "C9_Hardcore_Gaming": {"P_avg": 4.80, "P_std": 0.60},
}


def discharge_simulation(P_avg, P_std, seed=None):
    """快速放电模拟（保留SOC加速逻辑）"""
    if seed is not None:
        np.random.seed(seed)
    
    dt = 5  # 5秒步长
    t_current = 0
    soc = 1.0
    energy = ENERGY_CAPACITY
    
    t_array = [0]
    soc_array = [100]
    
    # SOC加速参数（你的模型）
    k = 0.6 + np.random.normal(0, 0.12)
    gamma = 1.6 + np.random.normal(0, 0.15)
    k = np.clip(k, 0.45, 0.75)
    gamma = np.clip(gamma, 1.4, 1.9)
    
    # 功率漂移（每次模拟随机）
    P_drift = 1.0 + np.random.normal(0, 0.15)
    
    max_time = 48 * 3600
    
    while soc > 0 and t_current < max_time:
        # 随机功率（高斯分布）
        P = P_avg * P_drift + np.random.normal(0, P_std)
        P = max(0.05, P)
        
        # SOC加速（优化版，避免numpy开销）
        soc_factor = 1.0 + k * ((1.0 - soc)**gamma - (0.5**gamma))
        if soc_factor < 0.70:
            soc_factor = 0.70
        elif soc_factor > 1.45:
            soc_factor = 1.45
        
        # 效率噪声
        efficiency_noise = 1.0 + np.random.normal(0, 0.10)
        P_effective = P * soc_factor * efficiency_noise
        
        energy -= P_effective * (dt / 3600)
        soc = max(0, energy / ENERGY_CAPACITY)
        t_current += dt
        
        if t_current % 300 < dt:  # 每5分钟记录一次
            t_array.append(t_current / 3600)
            soc_array.append(soc * 100)
    
    return np.array(t_array), np.array(soc_array)


def monte_carlo_runs(P_avg, P_std, n_runs=100):
    """100次蒙特卡洛"""
    all_curves = []
    for run_id in range(n_runs):
        t_h, soc = discharge_simulation(P_avg, P_std, seed=run_id)
        all_curves.append((t_h, soc))
    return all_curves


def plot_gradient_fan_like_daytime(all_curves, ax, color, scenario_name):
    """
    完全按照那张Daytime图的风格绘制：
    - 多层渐变透明填充（从5% to 95%的百分位数）
    - 深蓝色中位数线
    - 清晰的置信区间带
    """
    
    durations = np.array([t_h[-1] for t_h, _ in all_curves])
    max_time = np.percentile(durations, 90)
    
    # 插值到公共时间网格
    t_common = np.linspace(0, max_time, int(max_time * 60) + 1)
    
    soc_interp = []
    for t_h, soc in all_curves:
        try:
            f = interp1d(t_h, soc, kind='linear', bounds_error=False, fill_value=(100, 0))
            soc_interp.append(f(t_common))
        except:
            pass
    
    soc_interp = np.array(soc_interp)
    
    # 关键：使用多个百分位数层来创建"羽毛"效果（像那张图）
    percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
    pval = {p: np.percentile(soc_interp, p, axis=0) for p in percentiles}
    
    # 绘制渐变带：使用对称的百分位数对，从外向内
    # 这样会产生那种"羽毛"般的多层透明效果
    alpha_values = np.linspace(0.12, 0.02, 10)  # 从外层到内层，alpha递减
    
    for i in range(9):
        p_low = percentiles[i]
        p_high = percentiles[18 - i]
        
        ax.fill_between(
            t_common, 
            pval[p_low], 
            pval[p_high],
            color=color, 
            alpha=alpha_values[i],
            edgecolor='none', 
            zorder=5 + i
        )
    
    # 深蓝色中位数线（完全按照参考图）
    from matplotlib.colors import to_rgb
    rgb = to_rgb(color)
    
    # 对于蓝色系，深化中位数线
    if 'blue' in str(color) or color[2] > 0.5:  # 偏蓝
        dark_color = (0.05, 0.24, 0.57)  # 深蓝 #0B3D91
    else:
        dark_color = tuple([c * 0.6 for c in rgb])
    
    ax.plot(t_common, pval[50], color=dark_color, linewidth=2.8, zorder=100, label=scenario_name)
    
    mean_duration = np.mean(durations)
    std_duration = np.std(durations)
    
    return mean_duration, std_duration


def main():
    print("=" * 80)
    print("9 Scenarios Battery Discharge - HIGH QUALITY GRADIENT FAN")
    print("=" * 80)
    
    # Coolwarm colormap
    cmap = plt.colormaps.get_cmap("coolwarm")
    colors = [cmap(i / 8.0) for i in range(9)]
    
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    
    results = []
    
    for idx, (scenario_name, config) in enumerate(scenarios_config.items()):
        print(f"\n[{idx+1}/9] {scenario_name}...", end=" ", flush=True)
        
        all_curves = monte_carlo_runs(config["P_avg"], config["P_std"], n_runs=100)
        mean_dur, std_dur = plot_gradient_fan_like_daytime(all_curves, ax, colors[idx], scenario_name)
        results.append((scenario_name, mean_dur, std_dur))
        
        print(f"✓ {mean_dur:.2f}h ± {std_dur:.2f}h")
    
    # 格式化 - 完全按照参考图
    ax.set_xlabel("Time (hours)", fontsize=14, fontweight="bold")
    ax.set_ylabel("State of Charge (%)", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 14)
    ax.set_ylim(-2, 105)
    
    # 网格线（参考图风格）
    ax.grid(True, alpha=0.2, linestyle="-", linewidth=0.5, color="gray")
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    
    # 参考线
    ax.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color="green", linestyle="--", linewidth=1, alpha=0.3, zorder=2)
    
    # 标题
    fig.suptitle("9 Usage Scenarios: Battery Discharge Profiles (Gradient Fan Visualization)", 
                 fontsize=16, fontweight="bold", y=0.97)
    
    # 图例（参考图风格）
    legend_text = "\n".join([f"{name}: {dur:.1f}h ± {std:.2f}h" 
                             for name, dur, std in results])
    ax.text(0.98, 0.38, legend_text, transform=ax.transAxes, fontsize=10, 
            ha="right", va="top", family='monospace',
            bbox=dict(boxstyle="round,pad=0.8", facecolor="white", alpha=0.9,
                     edgecolor="gray", linewidth=1.5))
    
    # 添加模拟信息（像参考图一样）
    info_text = "N=100 runs\nGradient Fan: 5%-95% percentile"
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=9,
            ha="left", va="bottom", family='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
    
    plt.tight_layout()
    
    output_path = "d:/AAAStudying/2025-2026/MCM/MCM_programs/battery_9_scenarios_FINAL.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n✓ Saved: {output_path}")
    plt.close()
    
    # 打印结果
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Scenario':<25} {'Duration (h)':<20} {'Std Dev (h)':<15}")
    print("-" * 60)
    for name, dur, std in results:
        print(f"{name:<25} {dur:>8.2f}h            {std:>8.2f}h")
    
    durations = [d for _, d, _ in results]
    print(f"\nMin: {min(durations):.2f}h (Gaming)")
    print(f"Max: {max(durations):.2f}h (Nighttime)")
    print(f"Range: {max(durations) - min(durations):.2f}h")


if __name__ == "__main__":
    main()
