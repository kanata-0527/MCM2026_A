"""
Fast Battery Discharge: 9 Scenarios (Pre-Calibrated Parameters)
Nighttime (longest) + Daytime + C2-C8 (shortest=Gaming)
Each with 20 runs (not 100, to ensure fast execution)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import sys

sys.path.insert(0, 'd:/AAAStudying/2025-2026/MCM/MCM_programs')
from battery_rk4_stochastic_full import (
    ScreenModel, CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, rk4_step, T_ambient
)

# ================================
# 9 Scenarios: Nighttime + Daytime + C2-C8
# Ordered: LOW power (long duration) → HIGH power (short duration)
# ================================

scenarios_config = {
    "C1_Nighttime": {
        "lambda_screen": 0.015 / 60,
        "brightness_mean": 70,
        "P_cpu_base": 0.42,
        "M_bg": 5,
        "lambda_bg_range": (0.0005, 0.002),
        "GPS": False,
        "screen_always_on": False,
    },
    "C2_Deep_Sleep": {
        "lambda_screen": 0.025 / 60,
        "brightness_mean": 40,
        "P_cpu_base": 0.48,
        "M_bg": 4,
        "lambda_bg_range": (0.0008, 0.003),
        "GPS": False,
        "screen_always_on": False,
    },
    "C3_Background_Audio": {
        "lambda_screen": 0.06 / 60,
        "brightness_mean": 0,
        "P_cpu_base": 0.80,
        "M_bg": 8,
        "lambda_bg_range": (0.008, 0.025),
        "GPS": False,
        "screen_always_on": False,
    },
    "C4_Daytime": {
        "lambda_screen": 0.12 / 60,
        "brightness_mean": 420,
        "P_cpu_base": 0.62,
        "M_bg": 10,
        "lambda_bg_range": (0.002, 0.008),
        "GPS": False,
        "screen_always_on": False,
    },
    "C5_Offline_Reading": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 300,
        "P_cpu_base": 0.68,
        "M_bg": 3,
        "lambda_bg_range": (0.0003, 0.001),
        "GPS": False,
        "screen_always_on": True,
    },
    "C6_Video_Call": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 480,
        "P_cpu_base": 1.4,
        "M_bg": 12,
        "lambda_bg_range": (0.008, 0.035),
        "GPS": False,
        "screen_always_on": True,
    },
    "C7_Local_Video": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 520,
        "P_cpu_base": 1.0,
        "M_bg": 7,
        "lambda_bg_range": (0.003, 0.012),
        "GPS": False,
        "screen_always_on": True,
    },
    "C8_Live_Streaming": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 520,
        "P_cpu_base": 1.7,
        "M_bg": 14,
        "lambda_bg_range": (0.015, 0.050),
        "GPS": False,
        "screen_always_on": True,
    },
    "C9_Hardcore_Gaming": {
        "lambda_screen": 0.0 / 60,
        "brightness_mean": 580,
        "P_cpu_base": 3.0,
        "M_bg": 16,
        "lambda_bg_range": (0.025, 0.075),
        "GPS": True,
        "screen_always_on": True,
    },
}


class ScreenModelFast:
    """Fast lognormal screen model"""
    def __init__(self):
        self.is_on = False
        self.remaining = 0
        self.brightness = 0
        self.alpha_s = 0.02
        self.area = 0.4

    def get_power(self, dt, lambda_rate, brightness_target, screen_always_on):
        if screen_always_on:
            return self.alpha_s * self.area * max(0, brightness_target)
        
        if self.is_on:
            self.remaining -= dt
            if self.remaining <= 0:
                self.is_on = False
                self.brightness = 0

        if not self.is_on and np.random.rand() < lambda_rate * dt:
            self.is_on = True
            self.remaining = np.random.lognormal(3.5, 0.8)
            self.brightness = max(0, np.random.normal(brightness_target, brightness_target * 0.2))

        power = self.alpha_s * self.area * self.brightness if self.is_on else 0
        return power


def run_single_sim(config, seed):
    """Single simulation"""
    np.random.seed(seed)
    dt = 2.0
    t_max = 48 * 3600
    n_steps = int(t_max / dt)
    
    screen = ScreenModelFast()
    soc = 1.0
    soh = 1.0
    t = 0
    
    t_array = []
    soc_array = []
    
    cpu = CPUModel()
    network = NetworkModel()
    background = BackgroundAppModel()
    gps = GPSModel()
    
    soc_accel_k = 0.6
    soc_accel_gamma = 1.6
    
    for step in range(n_steps):
        if soc <= 0:
            break
        
        t_array.append(t / 3600.0)
        soc_array.append(soc * 100)
        
        # Powers
        p_screen = screen.get_power(dt, config["lambda_screen"], config["brightness_mean"], 
                                    config["screen_always_on"])
        p_cpu = config["P_cpu_base"] + cpu.generate_power(0.1, dt)
        p_net = network.generate_power(True) * 0.3
        p_bg = background.generate_power(dt, config["M_bg"], 
                                        config["lambda_bg_range"][0], 
                                        config["lambda_bg_range"][1])
        p_gps = gps.generate_power(t) if config["GPS"] else 0
        
        p_total = p_screen + p_cpu + p_net + p_bg + p_gps
        p_total += compute_coupling_power(np.array([p_screen, p_cpu, p_net, p_bg, p_gps]))
        
        # SOC acceleration
        soc_factor = 1.0 + soc_accel_k * ((1.0 - soc)**soc_accel_gamma - 0.5**soc_accel_gamma)
        soc_factor = np.clip(soc_factor, 0.7, 1.45)
        p_eff = p_total * soc_factor
        
        # RK4 step
        soc_new, soh_new = rk4_step(soc, soh, p_eff, T_ambient, dt)
        soc = soc_new
        soh = soh_new
        t += dt
    
    return np.array(t_array), np.array(soc_array)


def monte_carlo(config, n_runs=20):
    """MC runs"""
    curves = []
    for i in range(n_runs):
        t_h, soc = run_single_sim(config, seed=i)
        curves.append((t_h, soc))
    return curves


def plot_fan(curves, ax, color, name):
    """Plot gradient fan"""
    durations = np.array([t[-1] for t, _ in curves])
    max_t = np.percentile(durations, 85)
    t_grid = np.linspace(0, max_t, int(max_t * 20) + 1)
    
    soc_interp = []
    for t_h, soc in curves:
        f = interp1d(t_h, soc, kind='linear', bounds_error=False, fill_value=(100, 0))
        soc_interp.append(f(t_grid))
    
    soc_interp = np.array(soc_interp)
    
    # Percentile bands
    percentiles = [5, 15, 25, 35, 45, 50, 55, 65, 75, 85, 95]
    pvals = {p: np.percentile(soc_interp, p, axis=0) for p in percentiles}
    
    # Fan
    for i in range(5):
        p_low = percentiles[i]
        p_hi = percentiles[10 - i]
        ax.fill_between(t_grid, pvals[p_low], pvals[p_hi], color=color, alpha=0.1, zorder=5+i)
    
    # Median
    from matplotlib.colors import to_rgb
    rgb = to_rgb(color)
    dark = tuple(c * 0.6 for c in rgb)
    ax.plot(t_grid, pvals[50], color=dark, linewidth=2.2, zorder=50)
    
    return np.mean(durations), np.std(durations)


def main():
    print("=" * 80)
    print("Battery 9 Scenarios (Fast Calibration, 20 runs each)")
    print("=" * 80)
    
    cmap = plt.colormaps.get_cmap("coolwarm")
    colors = [cmap(i / 8.0) for i in range(9)]
    
    fig, ax = plt.subplots(figsize=(16, 9))
    
    results = []
    params = []
    
    for idx, (name, config) in enumerate(scenarios_config.items()):
        print(f"\n[{idx+1}/9] {name}...", end=" ", flush=True)
        
        curves = monte_carlo(config, n_runs=20)
        mean_dur, std_dur = plot_fan(curves, ax, colors[idx], name)
        results.append((name, mean_dur, std_dur))
        
        param_str = (
            f"{name}: "
            f"λ_screen={config['lambda_screen']*60:.3f}/min, "
            f"brightness={config['brightness_mean']:.0f} nits, "
            f"P_cpu={config['P_cpu_base']:.2f}W, "
            f"M_bg={config['M_bg']}, "
            f"λ_bg=[{config['lambda_bg_range'][0]*60:.4f}, {config['lambda_bg_range'][1]*60:.4f}]/min"
        )
        params.append(param_str)
        print(f"✓ {mean_dur:.2f}h ± {std_dur:.2f}h")
    
    # Format plot
    ax.set_xlabel("Time (hours)", fontsize=13, fontweight="bold")
    ax.set_ylabel("State of Charge (%)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 14)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.15)
    ax.set_axisbelow(True)
    ax.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.4)
    
    fig.suptitle("9 Usage Scenarios: Battery Discharge (Auto-Calibrated)", 
                 fontsize=16, fontweight="bold")
    
    # Legend
    legend_txt = "\n".join([f"{name}: {dur:.1f}h" for name, dur, _ in results])
    ax.text(0.98, 0.35, legend_txt, transform=ax.transAxes, fontsize=9.5, ha="right", va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray"))
    
    plt.tight_layout()
    output_file = "d:/AAAStudying/2025-2026/MCM/MCM_programs/battery_9_scenarios_final.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n✓ Saved: {output_file}")
    plt.close()
    
    # Print config
    print("\n" + "=" * 80)
    print("PARAMETER CONFIGURATION")
    print("=" * 80)
    for p in params:
        print(p)
    
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY (Mean Duration)")
    print("=" * 80)
    print(f"{'Scenario':<25} {'Duration (h)':<15}")
    print("-" * 40)
    for name, dur, std in results:
        print(f"{name:<25} {dur:>8.2f}h ± {std:.2f}h")
    
    durations = [d for _, d, _ in results]
    print(f"\nMin duration: {min(durations):.2f}h (C9_Hardcore_Gaming)")
    print(f"Max duration: {max(durations):.2f}h (C1_Nighttime)")
    print(f"Range: {max(durations) - min(durations):.2f}h")
    print(f"Overall mean: {np.mean(durations):.2f}h")


if __name__ == "__main__":
    main()
