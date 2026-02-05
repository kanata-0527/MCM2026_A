"""
电池功率分析：白天 vs 夜晚分离视图
===================================
- 白天（06:00-22:00）: 16小时
- 夜晚（22:00-06:00）: 8小时
- 生成两张图，x轴为相对持续时间（h）
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

import sys
sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import generate_stochastic_profile, run_simulation

def split_daytime_nighttime():
    """
    分离白天和夜晚数据，生成两张独立的图（包含功率和SOC曲线）。
    """
    
    print("生成24小时功率+SOC数据...")
    np.random.seed(42)
    
    # 运行完整仿真（包含RK4求解器）
    t_array, SOC_array, SOH_array, P_components, T_array, P_total = run_simulation()
    
    # 时间分界点
    t_day_start = 6 * 3600      # 06:00
    t_day_end = 22 * 3600       # 22:00
    
    # 提取白天数据 (06:00-22:00, 16小时)
    daytime_mask = (t_array >= t_day_start) & (t_array < t_day_end)
    t_daytime = t_array[daytime_mask]
    t_daytime_hours = (t_daytime - t_day_start) / 3600.0  # 相对时间（小时）
    
    P_total_day = P_total[daytime_mask]
    P_screen_day = P_components['screen'][daytime_mask]
    P_cpu_day = P_components['cpu'][daytime_mask]
    P_network_day = P_components['network'][daytime_mask]
    P_bg_day = P_components['background'][daytime_mask]
    P_gps_day = P_components['gps'][daytime_mask]
    P_coupling_day = P_components['coupling'][daytime_mask]
    SOC_day = SOC_array[daytime_mask]
    
    # 提取夜晚数据 (22:00-06:00, 8小时)
    # 分为两部分：22:00-24:00 和 00:00-06:00
    nighttime_mask = (t_array >= t_day_end) | (t_array < t_day_start)
    t_nighttime = t_array[nighttime_mask]
    
    # 转换为相对时间（0-8小时）
    t_nighttime_hours = np.zeros_like(t_nighttime, dtype=float)
    for i, t in enumerate(t_nighttime):
        if t >= t_day_end:  # 22:00-24:00
            t_nighttime_hours[i] = (t - t_day_end) / 3600.0
        else:  # 00:00-06:00
            t_nighttime_hours[i] = ((24*3600 - t_day_end) + t) / 3600.0
    
    P_total_night = P_total[nighttime_mask]
    P_screen_night = P_components['screen'][nighttime_mask]
    P_cpu_night = P_components['cpu'][nighttime_mask]
    P_network_night = P_components['network'][nighttime_mask]
    P_bg_night = P_components['background'][nighttime_mask]
    P_gps_night = P_components['gps'][nighttime_mask]
    P_coupling_night = P_components['coupling'][nighttime_mask]
    SOC_night = SOC_array[nighttime_mask]
    
    # ============================================================
    # 生成两张分离的图（每张2×2布局：功率+SOC）
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('白天 vs 夜晚：功率与SOC放电对比（x轴为持续时间）', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    # ========== 第一行：白天 ==========
    # 白天功率堆叠图
    ax_day_power = axes[0, 0]
    ax_day_power.fill_between(t_daytime_hours, 0, P_screen_day*100, 
                              color='gold', alpha=0.6, label='屏幕')
    ax_day_power.fill_between(t_daytime_hours, P_screen_day*100, 
                              (P_screen_day + P_cpu_day)*100,
                              color='red', alpha=0.5, label='CPU')
    ax_day_power.fill_between(t_daytime_hours, (P_screen_day + P_cpu_day)*100,
                              (P_screen_day + P_cpu_day + P_network_day)*100,
                              color='blue', alpha=0.5, label='网络')
    ax_day_power.fill_between(t_daytime_hours, 
                              (P_screen_day + P_cpu_day + P_network_day)*100,
                              (P_screen_day + P_cpu_day + P_network_day + P_bg_day)*100,
                              color='green', alpha=0.5, label='后台任务')
    ax_day_power.fill_between(t_daytime_hours, 
                              (P_screen_day + P_cpu_day + P_network_day + P_bg_day)*100,
                              (P_screen_day + P_cpu_day + P_network_day + P_bg_day + P_gps_day)*100,
                              color='purple', alpha=0.5, label='GPS')
    
    ax_day_power.plot(t_daytime_hours, P_total_day*100, 'k-', linewidth=2.5, 
                      alpha=0.9, label='总功率')
    
    ax_day_power.set_xlabel('持续时间 (小时)', fontsize=12, fontweight='bold')
    ax_day_power.set_ylabel('功率占比 (%)', fontsize=12, fontweight='bold')
    ax_day_power.set_title('【白天】功率分解 (06:00-22:00, 16h)', fontsize=14, fontweight='bold')
    ax_day_power.legend(loc='upper right', fontsize=9, ncol=2)
    ax_day_power.grid(True, alpha=0.3)
    ax_day_power.set_xlim(0, 16)
    ax_day_power.set_ylim(0, 105)
    
    # 白天SOC放电曲线
    ax_day_soc = axes[0, 1]
    ax_day_soc.plot(t_daytime_hours, SOC_day*100, 'b-', linewidth=2.5, label='SOC')
    ax_day_soc.fill_between(t_daytime_hours, 0, SOC_day*100, color='skyblue', alpha=0.3)
    ax_day_soc.set_xlabel('持续时间 (小时)', fontsize=12, fontweight='bold')
    ax_day_soc.set_ylabel('电池电量 (%)', fontsize=12, fontweight='bold')
    ax_day_soc.set_title('【白天】SOC放电曲线 (06:00-22:00, 16h)', fontsize=14, fontweight='bold')
    ax_day_soc.grid(True, alpha=0.3)
    ax_day_soc.set_xlim(0, 16)
    ax_day_soc.set_ylim(0, 105)
    ax_day_soc.legend(loc='upper right', fontsize=10)
    
    # 添加起止点标注
    ax_day_soc.text(0, SOC_day[0]*100, f' {SOC_day[0]*100:.1f}%', 
                   fontsize=10, verticalalignment='bottom', fontweight='bold', color='darkblue')
    ax_day_soc.text(16, SOC_day[-1]*100, f' {SOC_day[-1]*100:.1f}%', 
                   fontsize=10, verticalalignment='bottom', fontweight='bold', color='darkred')
    
    # ========== 第二行：夜晚 ==========
    # 夜晚功率堆叠图
    ax_night_power = axes[1, 0]
    ax_night_power.fill_between(t_nighttime_hours, 0, P_screen_night*100, 
                                color='gold', alpha=0.6, label='屏幕')
    ax_night_power.fill_between(t_nighttime_hours, P_screen_night*100, 
                                (P_screen_night + P_cpu_night)*100,
                                color='red', alpha=0.5, label='CPU')
    ax_night_power.fill_between(t_nighttime_hours, (P_screen_night + P_cpu_night)*100,
                                (P_screen_night + P_cpu_night + P_network_night)*100,
                                color='blue', alpha=0.5, label='网络')
    ax_night_power.fill_between(t_nighttime_hours, 
                                (P_screen_night + P_cpu_night + P_network_night)*100,
                                (P_screen_night + P_cpu_night + P_network_night + P_bg_night)*100,
                                color='green', alpha=0.5, label='后台任务')
    ax_night_power.fill_between(t_nighttime_hours, 
                                (P_screen_night + P_cpu_night + P_network_night + P_bg_night)*100,
                                (P_screen_night + P_cpu_night + P_network_night + P_bg_night + P_gps_night)*100,
                                color='purple', alpha=0.5, label='GPS')
    
    ax_night_power.plot(t_nighttime_hours, P_total_night*100, 'k-', linewidth=2.5, 
                        alpha=0.9, label='总功率')
    
    ax_night_power.set_xlabel('持续时间 (小时)', fontsize=12, fontweight='bold')
    ax_night_power.set_ylabel('功率占比 (%)', fontsize=12, fontweight='bold')
    ax_night_power.set_title('【夜晚】功率分解 (22:00-06:00, 8h)', fontsize=14, fontweight='bold', color='darkblue')
    ax_night_power.legend(loc='upper right', fontsize=9, ncol=2)
    ax_night_power.grid(True, alpha=0.3)
    ax_night_power.set_xlim(0, 8)
    ax_night_power.set_ylim(0, 15)  # 夜晚功率本身就很低
    
    # 夜晚SOC放电曲线
    ax_night_soc = axes[1, 1]
    ax_night_soc.plot(t_nighttime_hours, SOC_night*100, 'b-', linewidth=2.5, label='SOC')
    ax_night_soc.fill_between(t_nighttime_hours, 0, SOC_night*100, color='skyblue', alpha=0.3)
    ax_night_soc.set_xlabel('持续时间 (小时)', fontsize=12, fontweight='bold')
    ax_night_soc.set_ylabel('电池电量 (%)', fontsize=12, fontweight='bold')
    ax_night_soc.set_title('【夜晚】SOC放电曲线 (22:00-06:00, 8h)', fontsize=14, fontweight='bold', color='darkblue')
    ax_night_soc.grid(True, alpha=0.3)
    ax_night_soc.set_xlim(0, 8)
    ax_night_soc.set_ylim(0, 105)
    ax_night_soc.legend(loc='upper right', fontsize=10)
    
    # 添加起止点标注
    ax_night_soc.text(0, SOC_night[0]*100, f' {SOC_night[0]*100:.1f}%', 
                     fontsize=10, verticalalignment='bottom', fontweight='bold', color='darkblue')
    ax_night_soc.text(8, SOC_night[-1]*100, f' {SOC_night[-1]*100:.1f}%', 
                     fontsize=10, verticalalignment='bottom', fontweight='bold', color='darkred')
    
    plt.tight_layout()
    
    # 保存
    output_path = 'd:/AAAStudying/2025-2026/MCM/MCM_programs/battery_daytime_nighttime_split.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ 分离图已保存: {output_path}")
    
    # 打开图表
    import subprocess
    import os
    if os.path.exists(output_path):
        try:
            subprocess.Popen(['start', '', output_path], shell=True)
            print(f"  正在用默认程序打开图片...")
        except:
            pass

if __name__ == "__main__":
    print("="*70)
    print("白天 vs 夜晚功率+SOC分析 (分离视图)")
    print("="*70)
    print(f"白天: 06:00-22:00 (16小时)")
    print(f"夜晚: 22:00-06:00 (8小时)")
    print("="*70)
    
    split_daytime_nighttime()
