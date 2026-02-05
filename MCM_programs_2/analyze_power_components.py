"""
功率模块分解分析
显示每个模块对总功率的详细贡献
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

# 从battery_rk4_stochastic_full导入相关配置
import sys
sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    generate_stochastic_profile, 
    COUPLING_MATRIX,
    P_idle
)

def analyze_power_breakdown():
    """生成功率分解分析图。"""
    
    print("生成功率分解分析...")
    np.random.seed(42)
    
    # 运行仿真，获取功率数据
    dt = 1.0
    t_total = 24 * 3600
    t_array, P_total, P_components, T_array = generate_stochastic_profile(dt, t_total)
    
    t_hours = t_array / 3600.0
    
    # ============================================================
    # 生成详细分解图（6 subplots）
    # ============================================================
    fig, axes = plt.subplots(6, 1, figsize=(15, 14))
    fig.suptitle('功率模块详细分解分析（6-Panel Breakdown）', 
                 fontsize=16, fontweight='bold')
    
    # Panel 1: 屏幕功率
    ax = axes[0]
    ax.fill_between(t_hours, 0, P_components['screen']*1000, 
                    color='gold', alpha=0.7)
    ax.plot(t_hours, P_components['screen']*1000, 'orange', linewidth=1.0)
    ax.axvline(6, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(22, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('屏幕 (mW)', fontsize=11, fontweight='bold')
    ax.set_title('模块1: 屏幕 (Poisson λ=0.08/min白天, 0.02/min夜间)', 
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    
    # Panel 2: CPU功率
    ax = axes[1]
    ax.fill_between(t_hours, 0, P_components['cpu']*1000, 
                    color='red', alpha=0.7)
    ax.plot(t_hours, P_components['cpu']*1000, 'darkred', linewidth=1.0)
    ax.axvline(6, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(22, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('CPU (mW)', fontsize=11, fontweight='bold')
    ax.set_title('模块2: CPU (α_p×[load]^1.5, 基于屏幕状态)', 
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    
    # Panel 3: 网络功率
    ax = axes[2]
    ax.fill_between(t_hours, 0, P_components['network']*1000, 
                    color='blue', alpha=0.7)
    ax.plot(t_hours, P_components['network']*1000, 'darkblue', linewidth=1.0)
    ax.axvline(6, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(22, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('网络 (mW)', fontsize=11, fontweight='bold')
    ax.set_title('模块3: 网络 (昼间60mW, 夜间15mW, 恒定)', 
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    
    # Panel 4: 后台任务功率
    ax = axes[3]
    ax.fill_between(t_hours, 0, P_components['background']*1000, 
                    color='green', alpha=0.7)
    ax.plot(t_hours, P_components['background']*1000, 'darkgreen', linewidth=1.0)
    ax.axvline(6, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(22, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('后台 (mW)', fontsize=11, fontweight='bold')
    ax.set_title('模块4: 后台任务 (Poisson脉冲 ← 这里产生凸起!)', 
                 fontsize=12, fontweight='bold', color='red')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    
    # Panel 5: GPS功率
    ax = axes[4]
    ax.fill_between(t_hours, 0, P_components['gps']*1000, 
                    color='purple', alpha=0.7)
    ax.plot(t_hours, P_components['gps']*1000, 'darkviolet', linewidth=1.0)
    ax.axvline(6, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(22, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('GPS (mW)', fontsize=11, fontweight='bold')
    ax.set_title('模块5: GPS (周期性 T=60s, 开启5s)', 
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    
    # Panel 6: 耦合项 + 总功率
    ax = axes[5]
    P_sum_modules = (P_components['screen'] + P_components['cpu'] + 
                     P_components['network'] + P_components['background'] + 
                     P_components['gps'])
    ax.fill_between(t_hours, 0, P_components['coupling']*1000, 
                    color='cyan', alpha=0.7, label='耦合项')
    ax.plot(t_hours, P_components['coupling']*1000, 'darkcyan', linewidth=1.0)
    ax.plot(t_hours, P_components['total']*1000, 'k-', linewidth=1.5, 
            label='总功率（含耦合）', alpha=0.8)
    ax.axvline(6, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(22, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('功率 (mW)', fontsize=11, fontweight='bold')
    ax.set_xlabel('时间 (小时)', fontsize=11, fontweight='bold')
    ax.set_title('耦合项 + 总功率 (P_idle=50mW 已包含)', 
                 fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)
    
    plt.tight_layout()
    
    # 保存
    output_path = 'd:/AAAStudying/2025-2026/MCM/MCM_programs/power_breakdown_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 分解图已保存: {output_path}")
    
    # ============================================================
    # 统计分析
    # ============================================================
    print(f"\n{'='*70}")
    print(f"功率模块统计分析")
    print(f"{'='*70}")
    print(f"{'模块':<20} {'平均(mW)':<15} {'峰值(mW)':<15} {'占比(%)':<15}")
    print(f"{'-'*70}")
    
    P_avg_total = np.mean(P_components['total'])
    
    modules = {
        '屏幕': P_components['screen'],
        'CPU': P_components['cpu'],
        '网络': P_components['network'],
        '后台任务': P_components['background'],
        'GPS': P_components['gps'],
        '耦合项': P_components['coupling'],
        'Idle': np.full(len(t_array), P_idle),
    }
    
    for name, power in modules.items():
        avg = np.mean(power) * 1000  # Convert to mW
        peak = np.max(power) * 1000
        ratio = avg / (P_avg_total * 1000) * 100 if P_avg_total > 0 else 0
        print(f"{name:<20} {avg:>12.2f}   {peak:>12.2f}   {ratio:>12.1f}%")
    
    print(f"{'-'*70}")
    print(f"{'总计':<20} {np.mean(P_components['total'])*1000:>12.2f}   "
          f"{np.max(P_components['total'])*1000:>12.2f}   {100:>12.1f}%")
    
    # ============================================================
    # 异常分析：查找功率尖峰
    # ============================================================
    print(f"\n{'='*70}")
    print(f"功率尖峰分析（Top 10 Peak Events）")
    print(f"{'='*70}")
    print(f"{'时间':<12} {'总功率(mW)':<15} {'屏幕':<10} {'CPU':<10} {'网络':<10} {'后台':<10}")
    print(f"{'-'*70}")
    
    # 找到最大的10个功率值
    top_indices = np.argsort(P_components['total'])[-10:][::-1]
    for idx in top_indices:
        t_hour = t_hours[idx]
        P_tot = P_components['total'][idx] * 1000
        P_scr = P_components['screen'][idx] * 1000
        P_cp = P_components['cpu'][idx] * 1000
        P_net = P_components['network'][idx] * 1000
        P_bg = P_components['background'][idx] * 1000
        
        print(f"{t_hour:>6.2f}h  {P_tot:>12.1f}   "
              f"{P_scr:>8.1f}  {P_cp:>8.1f}  {P_net:>8.1f}  {P_bg:>8.1f}")
    
    print(f"\n{'='*70}")
    print(f"关键发现：")
    print(f"  • CPU 平稳是因为它基于屏幕状态（有限的离散值）")
    print(f"  • 凸起主要来自于 Background_App 的 Poisson 任务脉冲")
    print(f"  • 耦合项 (δ_ij 矩阵) 约占总功率的 {np.mean(P_components['coupling'])/P_avg_total*100:.1f}%")
    print(f"  • 屏幕和后台任务的叠加 + 耦合放大 = 最大的功率峰值")
    print(f"{'='*70}\n")
    
    return fig, output_path

if __name__ == "__main__":
    fig, path = analyze_power_breakdown()
    
    # 打开图表
    import subprocess
    import os
    if os.path.exists(path):
        try:
            subprocess.Popen(['start', '', path], shell=True)
        except:
            pass
