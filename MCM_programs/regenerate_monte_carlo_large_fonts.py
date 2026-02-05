#!/usr/bin/env python3
"""
生成增大字体的蒙特卡洛图表
- monte_carlo_daytime_nighttime.png (两个场景合一起)
- monte_carlo_all_11_scenarios.png (修改现有)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.interpolate import interp1d

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

CURRENT_DIR = os.path.dirname(__file__)

# ===== 函数1: 生成 Daytime+Nighttime 合并图 =====
def plot_daytime_nighttime_combined():
    """
    加载两个缓存文件，生成Daytime和Nighttime的合并对比图
    """
    # 加载数据
    c1_file = os.path.join(CURRENT_DIR, 'curves_C1_Nighttime_N100_t16_ordered.npz')
    c2_file = os.path.join(CURRENT_DIR, 'curves_C2_Daytime_N100_t16_ordered.npz')
    
    if not os.path.exists(c1_file) or not os.path.exists(c2_file):
        print(f"⚠ Warning: 缺少缓存文件！")
        print(f"  需要: {c1_file}")
        print(f"  需要: {c2_file}")
        return
    
    # 加载curves
    data_night = np.load(c1_file, allow_pickle=True)
    data_day = np.load(c2_file, allow_pickle=True)
    
    curves_night = list(zip(data_night['t_hours'], data_night['SOC_array']))
    curves_day = list(zip(data_day['t_hours'], data_day['SOC_array']))
    
    print(f"✓ Loaded {len(curves_night)} Nighttime curves")
    print(f"✓ Loaded {len(curves_day)} Daytime curves")
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    
    # 绘制两个场景
    scenarios = [
        (curves_night, 'Nighttime', '#1f77b4'),  # 蓝色
        (curves_day, 'Daytime', '#ff7f0e')       # 橙色
    ]
    
    for all_curves, label, color in scenarios:
        durations = np.array([t[-1] for t, _ in all_curves])
        max_time = np.percentile(durations, 95) + 0.5
        t_common = np.linspace(0, max_time, int(max_time * 20) + 1)
        
        soc_interpolated = []
        for t_hours, SOC in all_curves:
            f = interp1d(t_hours, SOC * 100, kind='linear', 
                        bounds_error=False, fill_value=(100, 0))
            soc_interpolated.append(f(t_common))
        soc_interpolated = np.array(soc_interpolated)
        
        percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
        percentile_values = {p: np.percentile(soc_interpolated, p, axis=0) for p in percentiles}
        median_soc = percentile_values[50]
        
        # 渐变扇形
        for i in range(len(percentiles) // 2):
            lower_p = percentiles[i]
            upper_p = percentiles[-(i + 1)]
            ax.fill_between(t_common, percentile_values[lower_p], percentile_values[upper_p],
                           color=color, alpha=0.08, edgecolor='none', zorder=5+i)
        
        # 中位数线
        ax.plot(t_common, median_soc, color=color, linewidth=3.0, 
               label=label, zorder=60)
    
    # ===== 格式设置（增大字体） =====
    ax.set_xlabel('Time (hours)', fontsize=18, fontweight='bold')
    ax.set_ylabel('State of Charge (%)', fontsize=18, fontweight='bold')
    ax.set_xlim(0, 16)
    ax.set_ylim(-2, 105)
    
    # 刻度字体增大
    ax.tick_params(axis='both', which='major', labelsize=16)
    
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color='green', linestyle='--', linewidth=1, alpha=0.3, zorder=2)
    
    # 标题增大
    fig.suptitle('[Daytime vs Nighttime] Probabilistic Discharge Profile (Gradient Fan)',
                 fontsize=20, fontweight='bold', y=0.97)
    
    # 图例增大
    ax.legend(loc='upper right', fontsize=16, framealpha=0.95)
    
    plt.tight_layout()
    
    output_path = os.path.join(CURRENT_DIR, 'monte_carlo_daytime_nighttime.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close(fig)


# ===== 函数2: 重新生成 11 scenarios 图（增大字体） =====
def plot_all_11_scenarios_large_font():
    """
    重新生成 monte_carlo_all_11_scenarios.png，增大所有字体
    """
    # 场景映射
    SCENARIO_MAPPING = {
        'Nighttime': 'curves_C1_Nighttime_N100_t16_ordered.npz',
        'Daytime': 'curves_C2_Daytime_N100_t16_ordered.npz',
        'Deep Sleep': 'curves_C3_Deep_Sleep_N100_t16_ordered.npz',
        'Background Audio': 'curves_C4_Background_Audio_N100_t16_ordered.npz',
        'Hotspot Downloading': 'curves_C5_Hotspot_Downloading_N100_t16_ordered.npz',
        'Offline Reading': 'curves_C6_Offline_Reading_N100_t16_ordered.npz',
        'Video Call': 'curves_C7_Video_Call_N100_t16_ordered.npz',
        'Local Video': 'curves_C8_Local_Video_N100_t16_ordered.npz',
        'Live Streaming': 'curves_C9_Live_Streaming_N100_t16_ordered.npz',
        'Social Media': 'curves_C10_Social_Media_N100_t16_ordered.npz',
        'Hardcore Gaming': 'curves_C11_Hardcore_Gaming_GPS_N100_t16_ordered.npz'
    }
    
    # 加载所有场景
    results_dict = {}
    for label, filename in SCENARIO_MAPPING.items():
        filepath = os.path.join(CURRENT_DIR, filename)
        if os.path.exists(filepath):
            data = np.load(filepath, allow_pickle=True)
            curves = list(zip(data['t_hours'], data['SOC_array']))
            results_dict[label] = curves
            print(f"✓ Loaded {label}: {len(curves)} curves")
        else:
            print(f"⚠ Missing: {filename}")
    
    if len(results_dict) == 0:
        print("✗ 没有找到任何缓存文件！")
        return
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    
    ordered_labels = list(results_dict.keys())
    palette = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
        '#17becf', '#aec7e8'
    ]
    colors = palette[:len(ordered_labels)]
    
    for label, color in zip(ordered_labels, colors):
        all_curves = results_dict[label]
        durations = np.array([t[-1] for t, _ in all_curves])
        max_time = np.percentile(durations, 95) + 0.5
        t_common = np.linspace(0, max_time, int(max_time * 20) + 1)
        
        soc_interpolated = []
        for t_hours, SOC in all_curves:
            f = interp1d(t_hours, SOC * 100, kind='linear', 
                        bounds_error=False, fill_value=(100, 0))
            soc_interpolated.append(f(t_common))
        soc_interpolated = np.array(soc_interpolated)
        
        percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
        percentile_values = {p: np.percentile(soc_interpolated, p, axis=0) for p in percentiles}
        median_soc = percentile_values[50]
        
        for i in range(len(percentiles) // 2):
            lower_p = percentiles[i]
            upper_p = percentiles[-(i + 1)]
            ax.fill_between(t_common, percentile_values[lower_p], 
                           percentile_values[upper_p],
                           color=color, alpha=0.06, edgecolor='none', zorder=5+i)
        
        ax.plot(t_common, median_soc, color=color, linewidth=2.6, 
               label=label, zorder=60)
    
    # ===== 格式设置（增大字体） =====
    ax.set_xlabel('Time (hours)', fontsize=18, fontweight='bold')
    ax.set_ylabel('State of Charge (%)', fontsize=18, fontweight='bold')
    ax.set_xlim(0, 16)
    ax.set_ylim(-2, 105)
    
    # 刻度字体增大
    ax.tick_params(axis='both', which='major', labelsize=16)
    
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color='green', linestyle='--', linewidth=1, alpha=0.3, zorder=2)
    
    # 标题增大
    fig.suptitle('[11 Scenarios] Probabilistic Discharge Profile (Gradient Fan)',
                 fontsize=20, fontweight='bold', y=0.97)
    
    # 图例增大
    ax.legend(loc='upper right', fontsize=14, framealpha=0.95)
    
    plt.tight_layout()
    
    output_path = os.path.join(CURRENT_DIR, 'monte_carlo_all_11_scenarios.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close(fig)


if __name__ == '__main__':
    print("=" * 70)
    print("生成增大字体的蒙特卡洛图表")
    print("=" * 70)
    
    print("\n[1/2] 生成 Daytime vs Nighttime 合并图...")
    plot_daytime_nighttime_combined()
    
    print("\n[2/2] 重新生成 11 Scenarios 图（增大字体）...")
    plot_all_11_scenarios_large_font()
    
    print("\n" + "=" * 70)
    print("✓ 完成！")
    print("=" * 70)
