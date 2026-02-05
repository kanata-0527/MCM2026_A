"""
Battery RK4 Solver - Phase 1: Baseline Model Verification
==========================================================
Fixed parameters for numerical stability testing:
- Temperature: 29.0°C (η(T) = 1.0)
- Initial SOC: 1.0 (100%)
- P_idle: 0.05 W
- dt: 1.0 second
- Duration: 24 hours (86400s)

Power Profile:
- Network: Constant P_avg_net = 0.060 W
- Screen/CPU Bursts: 2.0 W for 300s every 3600s (hourly 5-min bursts)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. BATTERY PARAMETERS
# ============================================================
E_max = 15.0  # Wh, battery capacity
lambda_aging = 8.18e-5  # Wh^-1, aging coefficient
T_fixed = 29.0  # °C, fixed temperature

# Efficiency function (constant at T=29°C)
def eta_T(T):
    """Temperature efficiency: η(T) = 1 - 1.04e-4*(T-29)^2, bounded ≥0.5"""
    eta = 1.0 - 1.04e-4 * (T - 29.0)**2
    return max(0.5, eta)

eta_const = eta_T(T_fixed)  # Should be exactly 1.0
print(f"Temperature Efficiency η({T_fixed}°C) = {eta_const:.6f}")

# ============================================================
# 2. POWER PROFILE GENERATOR
# ============================================================
P_idle = 0.05  # W, standby power
P_avg_net = 0.060  # W, network average power (constant)
P_burst = 2.0  # W, burst power during active periods
burst_duration = 300  # seconds, 5 minutes
burst_interval = 3600  # seconds, every 1 hour

def generate_power_profile(t_array):
    """
    Generate power profile for 24h simulation.
    
    Returns:
        P_total: Total power at each time step (W)
        P_components: Dict with component breakdown
    """
    n_steps = len(t_array)
    P_total = np.zeros(n_steps)
    P_screen_cpu = np.zeros(n_steps)
    
    # Network: constant throughout
    P_network = np.full(n_steps, P_avg_net)
    
    # Screen/CPU: hourly bursts
    for i, t in enumerate(t_array):
        # Check if within burst window (every hour, for 5 minutes)
        hour_position = t % burst_interval
        if hour_position < burst_duration:
            P_screen_cpu[i] = P_burst
    
    # Total power = idle + network + screen/cpu
    P_total = P_idle + P_network + P_screen_cpu
    
    components = {
        'idle': np.full(n_steps, P_idle),
        'network': P_network,
        'screen_cpu': P_screen_cpu,
        'total': P_total
    }
    
    return P_total, components

# ============================================================
# 3. ODE SYSTEM
# ============================================================
def battery_derivatives(SOC, SOH, P_total):
    """
    Compute derivatives for battery discharge ODE system.
    
    dSOC/dt = -P_total / (E_max * η(T) * SOH) / 3600
    dSOH/dt = -λ_aging * P_total / 3600
    
    Args:
        SOC: State of Charge [0, 1]
        SOH: State of Health [0, 1]
        P_total: Total power consumption (W)
    
    Returns:
        (dSOC_dt, dSOH_dt)
    """
    # Prevent division by zero
    SOH_safe = max(SOH, 0.01)
    
    dSOC_dt = -P_total / (E_max * eta_const * SOH_safe) / 3600.0
    dSOH_dt = -lambda_aging * P_total / 3600.0
    
    return dSOC_dt, dSOH_dt

# ============================================================
# 4. RK4 SOLVER
# ============================================================
def rk4_step(SOC, SOH, P_total, dt):
    """
    Single step of 4th-order Runge-Kutta method.
    
    Args:
        SOC, SOH: Current state
        P_total: Power at current time step (W)
        dt: Time step (seconds)
    
    Returns:
        (SOC_new, SOH_new)
    """
    # k1
    dSOC_k1, dSOH_k1 = battery_derivatives(SOC, SOH, P_total)
    
    # k2
    SOC_k2 = SOC + 0.5 * dt * dSOC_k1
    SOH_k2 = SOH + 0.5 * dt * dSOH_k1
    dSOC_k2, dSOH_k2 = battery_derivatives(SOC_k2, SOH_k2, P_total)
    
    # k3
    SOC_k3 = SOC + 0.5 * dt * dSOC_k2
    SOH_k3 = SOH + 0.5 * dt * dSOH_k2
    dSOC_k3, dSOH_k3 = battery_derivatives(SOC_k3, SOH_k3, P_total)
    
    # k4
    SOC_k4 = SOC + dt * dSOC_k3
    SOH_k4 = SOH + dt * dSOH_k3
    dSOC_k4, dSOH_k4 = battery_derivatives(SOC_k4, SOH_k4, P_total)
    
    # Weighted average
    SOC_new = SOC + (dt / 6.0) * (dSOC_k1 + 2*dSOC_k2 + 2*dSOC_k3 + dSOC_k4)
    SOH_new = SOH + (dt / 6.0) * (dSOH_k1 + 2*dSOH_k2 + 2*dSOH_k3 + dSOH_k4)
    
    # Enforce bounds
    SOC_new = max(0.0, min(1.0, SOC_new))
    SOH_new = max(0.0, min(1.0, SOH_new))
    
    return SOC_new, SOH_new

# ============================================================
# 5. MAIN SIMULATION
# ============================================================
def run_simulation():
    """Run 24-hour battery discharge simulation."""
    
    # Simulation parameters
    dt = 1.0  # seconds
    t_total = 24 * 3600  # 24 hours in seconds
    t_array = np.arange(0, t_total, dt)
    n_steps = len(t_array)
    
    # Generate power profile
    print(f"\nGenerating power profile for {t_total/3600:.1f} hours...")
    P_total, P_components = generate_power_profile(t_array)
    
    # Initialize state arrays
    SOC = np.zeros(n_steps)
    SOH = np.zeros(n_steps)
    SOC[0] = 1.0  # Start at 100%
    SOH[0] = 1.0  # Start at perfect health
    
    # Run RK4 integration
    print(f"Running RK4 solver (dt={dt}s, n_steps={n_steps})...")
    for i in range(n_steps - 1):
        SOC[i+1], SOH[i+1] = rk4_step(SOC[i], SOH[i], P_total[i], dt)
        
        # Progress indicator
        if (i+1) % 10000 == 0:
            progress = (i+1) / n_steps * 100
            print(f"  Progress: {progress:.1f}% | SOC={SOC[i+1]:.4f} | SOH={SOH[i+1]:.8f}")
    
    # Final statistics
    print(f"\n{'='*60}")
    print(f"SIMULATION COMPLETE")
    print(f"{'='*60}")
    print(f"Duration: {t_total/3600:.1f} hours")
    print(f"Final SOC: {SOC[-1]:.4f} ({SOC[-1]*100:.2f}%)")
    print(f"Final SOH: {SOH[-1]:.8f}")
    print(f"SOH Degradation: {(1-SOH[-1])*1e6:.2f} ppm")
    print(f"Average Power: {np.mean(P_total):.4f} W")
    print(f"Peak Power: {np.max(P_total):.4f} W")
    print(f"Total Energy Consumed: {np.trapz(P_total, t_array)/3600:.4f} Wh")
    print(f"Expected SOC from Energy: {1 - np.trapz(P_total, t_array)/3600/E_max:.4f}")
    
    return t_array, SOC, SOH, P_components

# ============================================================
# 6. VISUALIZATION
# ============================================================
def plot_results(t_array, SOC, SOH, P_components):
    """Generate 3-panel verification plot."""
    
    t_hours = t_array / 3600.0
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle('Battery RK4 Baseline Verification (T=29°C, dt=1s, 24h)', 
                 fontsize=16, fontweight='bold')
    
    # ---- Panel 1: Power Profile ----
    ax1 = axes[0]
    ax1.plot(t_hours, P_components['total'], 'k-', linewidth=1.5, label='总功率')
    ax1.plot(t_hours, P_components['screen_cpu'], 'r-', linewidth=1.0, 
             label='屏幕/CPU脉冲 (2W×5min/h)', alpha=0.7)
    ax1.axhline(P_idle + P_components['network'][0], color='blue', 
                linestyle='--', linewidth=1.0, label=f'基础功率 (Idle+Net={P_idle+P_components["network"][0]:.3f}W)')
    ax1.set_xlabel('时间 (小时)', fontsize=11)
    ax1.set_ylabel('功率 (W)', fontsize=11)
    ax1.set_title('功率曲线 (阶梯状脉冲)', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 24)
    
    # ---- Panel 2: SOC (Battery Discharge) ----
    ax2 = axes[1]
    ax2.plot(t_hours, SOC * 100, 'b-', linewidth=2.0, label='SOC')
    ax2.set_xlabel('时间 (小时)', fontsize=11)
    ax2.set_ylabel('电量 (%)', fontsize=11)
    ax2.set_title('SOC 曲线 (阶梯状下降)', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, 105)
    
    # ---- Panel 3: SOH (Battery Aging) ----
    ax3 = axes[2]
    SOH_deviation = (1.0 - SOH) * 1e6  # Convert to ppm for visibility
    ax3.plot(t_hours, SOH_deviation, 'g-', linewidth=2.0, label='SOH偏离')
    ax3.set_xlabel('时间 (小时)', fontsize=11)
    ax3.set_ylabel('SOH 退化 (ppm)', fontsize=11)
    ax3.set_title('SOH 曲线 (线性退化，微小变化)', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 24)
    ax3.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
    
    plt.tight_layout()
    
    # Save figure
    output_path = 'd:/AAAStudying/2025-2026/MCM/MCM_programs/battery_rk4_baseline_verification.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved: {output_path}")
    
    plt.show()

# ============================================================
# 7. EXECUTION
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("BATTERY RK4 BASELINE VERIFICATION")
    print("="*60)
    print(f"Parameters:")
    print(f"  T = {T_fixed}°C (η = {eta_const:.6f})")
    print(f"  SOC(0) = 1.0 (100%)")
    print(f"  P_idle = {P_idle} W")
    print(f"  P_avg_net = {P_avg_net} W")
    print(f"  Burst: {P_burst}W × {burst_duration}s every {burst_interval}s")
    print(f"  dt = 1.0s, Duration = 24h")
    print("="*60)
    
    # Run simulation
    t_array, SOC, SOH, P_components = run_simulation()
    
    # Plot results
    plot_results(t_array, SOC, SOH, P_components)
