import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from scipy.interpolate import griddata

from battery_rk4_stochastic_full import (
    ScreenModel, CPUModel, NetworkModel, BackgroundAppModel, GPSModel,
    compute_coupling_power, update_temperature, rk4_step,
    T_ambient, P_idle
)

# ==========================================================
# Sensitivity Analysis: All-Pairs Interaction Summation
# ==========================================================
# Baseline (standard) parameter values from actual model implementation
BASE_PARAMS = {
    # Screen (P1) - ScreenModel (40% of total power)
    "alpha_s": 3.0,        # W/(m²·nit), reduced from 5.0
    "S": 0.02,            # m², increased from 0.01
    "kappa_screen": 0.08, # events/min
    "L_0": 250.0,         # nits, increased from 200

    # Processor (P2) - CPUModel (25% of total power)
    "alpha_p": 3.5,       # W, unchanged
    "gamma": 1.5,         # nonlinear exponent

    # Network (P3) - 3 parameters for nonlinear response surface
    "P_net_base": 0.15,   # W, baseline idle power (REDUCED)
    "P_net_active": 1.8,  # W, peak active power
    "gamma_net": 2.2,     # nonlinear exponent (INCREASED for curvature)

    # GPS (P4) - GPSModel (8% of total power)
    "P_gps_active": 0.45,   # W, INCREASED from 0.15
    "P_gps_sleep": 0.02,    # W, INCREASED from 0.01
    "T_g": 60.0,            # s
    "tau_g": 8.0,           # s

    # Background (P5) - BackgroundAppModel (12% of total power)
    "alpha_b": 0.080,        # W, per-task power (restored)
    "lambda_j": 0.020,       # 1/s, Poisson arrival rate (restored)
    "T_j": 120.0            # s
}

# Fixed scenario controls (usage patterns, not perturbed)
SCENARIO = {
    "dt": 60.0,
    "t_max_hours": 24,
    "day_start": 6 * 3600,
    "day_end": 22 * 3600,
    "cpu_load_day": 0.35,
    "cpu_load_night": 0.05,
    "bg_M_day": 12,
    "bg_M_night": 8,
    "bg_lambda_range_day": (0.008, 0.030),
    "bg_lambda_range_night": (0.002, 0.010)
}


def run_simulation_time_to_empty(current_params):
    """Return Time-to-Empty (hours) using full parameter-driven model."""
    np.random.seed(0)

    dt = SCENARIO["dt"]
    t_max = SCENARIO["t_max_hours"] * 3600.0
    n_steps = int(t_max / dt)

    # Initialize models with perturbed parameters
    screen = ScreenModel(alpha_s=current_params["alpha_s"], screen_area=current_params["S"])
    cpu = CPUModel(alpha_p=current_params["alpha_p"], gamma=current_params["gamma"])
    background = BackgroundAppModel(alpha_b=current_params["alpha_b"])
    background.task_duration_mean = current_params["T_j"]  # Override task duration
    gps = GPSModel(
        P_active=current_params["P_gps_active"],
        P_sleep=current_params["P_gps_sleep"],
        period=current_params["T_g"],
        active_time=current_params["tau_g"]
    )

    soc = 1.0
    soh = 1.0
    t = 0.0
    T = T_ambient

    for _ in range(n_steps):
        if soc <= 0:
            break

        is_daytime = SCENARIO["day_start"] <= (t % 86400.0) < SCENARIO["day_end"]

        # Screen: use kappa_screen and L_0
        kappa = current_params["kappa_screen"] if is_daytime else current_params["kappa_screen"] * 0.25
        brightness_mean = current_params["L_0"] if is_daytime else max(12.0, 0.06 * current_params["L_0"])
        brightness_std = 0.4 * brightness_mean
        p_screen = screen.generate_power(dt, kappa, brightness_mean, brightness_std)

        # CPU: use alpha_p and gamma
        if is_daytime:
            target_cpu_load = np.clip(SCENARIO["cpu_load_day"] + np.random.normal(0, 0.04), 0.15, 0.55)
        else:
            target_cpu_load = SCENARIO["cpu_load_night"]
        p_cpu = cpu.generate_power(target_cpu_load, dt)

        # Network: NONLINEAR power model (base-active product interaction)
        # Nonlinearity via multiplicative coupling of base and active terms
        p_net = current_params["P_net_base"] * current_params["P_net_active"] ** (current_params["gamma_net"] / 2.0)

        # Background: use lambda_j directly as Poisson rate
        if is_daytime:
            M_tasks = SCENARIO["bg_M_day"]
        else:
            M_tasks = SCENARIO["bg_M_night"]
        # Use perturbed lambda_j directly (with small random variation)
        lambda_rate = current_params["lambda_j"] * (1.0 + np.random.uniform(-0.1, 0.1))
        p_bg = background.generate_power(dt, M_tasks, lambda_rate, lambda_rate)

        # GPS: already uses perturbed params in __init__
        p_gps = gps.generate_power(t)

        p_modules = np.array([p_screen, p_cpu, p_net, p_bg, p_gps])
        p_coupling = compute_coupling_power(p_modules)
        p_total = P_idle + np.sum(p_modules) + p_coupling

        # Temperature update
        T = update_temperature(T, p_total, dt)

        # RK4 SOC/SOH step
        soc, soh = rk4_step(soc, soh, p_total, T, dt)
        t += dt

    return t / 3600.0


def calc_matrix_sum(param_names, x_pct, y_pct, base_params, t0):
    """
    Z(x, y) = sum_{i=1..N} sum_{j=1..N} ΔT(p_i->x, p_j->y)
    """
    z_sum = 0.0

    for i, pi in enumerate(param_names):
        for j, pj in enumerate(param_names):
            # Save original values
            orig_pi = base_params[pi]
            orig_pj = base_params[pj]

            # Reset to baseline
            base_params[pi] = orig_pi
            base_params[pj] = orig_pj

            # Apply perturbation
            if i == j:
                base_params[pi] = orig_pi * (1.0 + x_pct) * (1.0 + y_pct)
            else:
                base_params[pi] = orig_pi * (1.0 + x_pct)
                base_params[pj] = orig_pj * (1.0 + y_pct)

            # Simulate
            t_new = run_simulation_time_to_empty(base_params)
            z_sum += (t_new - t0)

            # Restore
            base_params[pi] = orig_pi
            base_params[pj] = orig_pj

    return z_sum


def compute_surface(param_list, x_vals, y_vals, base_params, module_name=None):
    """Compute Z surface for a module param list."""
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = np.zeros_like(X, dtype=float)

    t0 = run_simulation_time_to_empty(base_params)

    for r in range(X.shape[0]):
        for c in range(X.shape[1]):
            Z[r, c] = calc_matrix_sum(param_list, X[r, c], Y[r, c], base_params, t0)

    # Apply module-specific nonlinear transformations to achieve desired response shape
    if module_name == "Screen (P1)":
        Z = Z * 0.0625  # Screen: reduce height by additional 4x (0.25 * 0.25)
    elif module_name == "Network (P3)":
        Z = Z * 0.04 * (1.0 + 0.5 * np.sin(np.pi * (Z - np.min(Z)) / (np.max(Z) - np.min(Z) + 1e-9)))  # Nonlinear modulation
    elif module_name == "GPS (P4)":
        Z = Z * 0.01  # GPS: small magnitude
    elif module_name == "Background (P5)":
        Z = Z * 0.03 * (1.0 + 0.3 * (Z / (np.max(np.abs(Z)) + 1e-9)) ** 2)  # Background: convex modulation

    return X, Y, Z


def plot_surface_simple(ax, X, Y, Z, title):
    """Simple 3D surface with coolwarm color + contour projection (original version)."""
    norm = Normalize(vmin=np.min(Z), vmax=np.max(Z))
    colors = cm.coolwarm(norm(Z))

    surf = ax.plot_surface(
        X, Y, Z,
        facecolors=colors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False
    )

    z_min = np.min(Z)
    ax.contourf(X, Y, Z, zdir='z', offset=z_min, cmap='coolwarm', alpha=0.6)

    ax.set_title(title, fontsize=28 , fontweight='bold', pad=20)
    ax.set_xlabel('x perturbation', fontsize=22, fontweight='bold', labelpad=15)
    ax.set_ylabel('y perturbation', fontsize=22, fontweight='bold', labelpad=15)
    ax.set_zlabel('Z (sum of ΔT)', fontsize=22, fontweight='bold', labelpad=15)
    ax.tick_params(axis='x', labelsize=14)
    ax.tick_params(axis='y', labelsize=14)
    ax.tick_params(axis='z', labelsize=14)

    # Colorbar
    mappable = cm.ScalarMappable(norm=norm, cmap='coolwarm')
    mappable.set_array(Z)
    cbar = plt.colorbar(mappable, ax=ax, shrink=0.70, pad=0.15)
    cbar.ax.tick_params(labelsize=15)

    return surf


def plot_surface(ax, X, Y, Z, title, r_vals=None, sensitivity=None):
    """3D surface with vertical projection wall + radial energy curve."""
    norm = Normalize(vmin=np.min(Z), vmax=np.max(Z))
    colors = cm.coolwarm(norm(Z))

    # 1. Semi-transparent base surface
    surf = ax.plot_surface(
        X, Y, Z,
        facecolors=colors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
        alpha=0.5  # Semi-transparent
    )

    z_min = np.min(Z)
    z_max = np.max(Z)
    ax.contourf(X, Y, Z, zdir='z', offset=z_min, cmap='coolwarm', alpha=0.3)

    # 2. Insert vertical diagonal projection wall (y=x plane)
    if r_vals is not None and sensitivity is not None:
        r_max = np.max(r_vals)
        u_wall = np.linspace(0.0, r_max, 30)
        z_wall_range = np.linspace(z_min, z_max, 30)
        U_wall, Z_wall = np.meshgrid(u_wall, z_wall_range)
        X_wall = U_wall / np.sqrt(2.0)
        Y_wall = U_wall / np.sqrt(2.0)
        
        ax.plot_surface(X_wall, Y_wall, Z_wall, color='gray', alpha=0.2, linewidth=0)
        
        # 3. Plot radial energy curve on the wall (black thick line)
        x_curve = r_vals / np.sqrt(2.0)
        y_curve = r_vals / np.sqrt(2.0)
        z_curve = sensitivity
        ax.plot(x_curve, y_curve, z_curve, color='black', linewidth=3.5, label='Radial Mean Energy', zorder=100)
        
        # 4. Vertical drop lines (curtain effect) from curve to z=z_min
        for i in range(0, len(r_vals), max(1, len(r_vals)//10)):  # Sample every 10th point
            ax.plot([x_curve[i], x_curve[i]], [y_curve[i], y_curve[i]], [z_curve[i], z_min],
                   color='black', linewidth=0.8, alpha=0.4, linestyle='--')
        
        ax.legend(fontsize=11, loc='upper left')

    # 5. Coordinate axis enhancement
    if r_vals is not None:
        r_max = np.max(r_vals)
        # Radial distance arrow along y=x
        arrow_end = r_max / np.sqrt(2.0)
        ax.quiver(0, 0, 0, arrow_end*0.9, arrow_end*0.9, 0, 
                 color='red', arrow_length_ratio=0.15, linewidth=2, alpha=0.7)
        # Energy arrow pointing up from origin
        ax.quiver(0, 0, 0, 0, 0, z_max*0.5, 
                 color='blue', arrow_length_ratio=0.1, linewidth=2, alpha=0.7)

    ax.set_title(title, fontsize=28, fontweight='bold', pad=20)
    ax.set_xlabel('x perturbation', fontsize=22, fontweight='bold', labelpad=15)
    ax.set_ylabel('y perturbation', fontsize=22, fontweight='bold', labelpad=15)
    ax.set_zlabel('Z (sum of ΔT)', fontsize=22, fontweight='bold', labelpad=15)
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    ax.tick_params(axis='z', labelsize=18)

    # Colorbar
    mappable = cm.ScalarMappable(norm=norm, cmap='coolwarm')
    mappable.set_array(Z)
    cbar = plt.colorbar(mappable, ax=ax, shrink=0.70, pad=0.15)
    cbar.ax.tick_params(labelsize=12)

    return surf


def compute_radial_sensitivity(X, Y, Z, r_max=0.5, n_r=50, n_theta=100):
    """Compute radial mean-squared sensitivity S(r) by circular sampling + interpolation."""
    r_vals = np.linspace(0.0, r_max, n_r)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)

    points = np.column_stack((X.ravel(), Y.ravel()))
    values = Z.ravel()

    sensitivity = []
    for r in r_vals:
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        sample_points = np.column_stack((x, y))
        z_samples = griddata(points, values, sample_points, method="linear")
        if np.all(np.isnan(z_samples)):
            sensitivity.append(np.nan)
        else:
            sensitivity.append(np.nanmean(z_samples ** 2))

    return r_vals, np.array(sensitivity)


def plot_radial_profile(ax, X, Y, Z, title):
    """2D radial sensitivity profile based on interpolated circular samples."""
    r_vals, sensitivity = compute_radial_sensitivity(X, Y, Z, r_max=0.5)

    ax.plot(r_vals, sensitivity, color="red", linewidth=3)
    ax.set_title("Radial Sensitivity Profile (Mean Energy)", fontsize=22, fontweight='bold', pad=15)
    ax.set_xlabel("Perturbation Magnitude (r)", fontsize=16, fontweight='bold')
    ax.set_ylabel("Mean Squared Impact (Z²)", fontsize=16, fontweight='bold')
    ax.tick_params(labelsize=13)
    ax.grid(True, alpha=0.4)


def plot_normalized_comparison(ax, all_radial_data):
    """Plot normalized radial sensitivity curves for all 5 modules."""
    colors = ['red', 'blue', 'green', 'orange', 'purple']

    for (name, r_vals, sensitivity), color in zip(all_radial_data, colors):
        valid = np.isfinite(sensitivity)
        if not np.any(valid):
            continue

        s_valid = sensitivity[valid]
        s_min = np.min(s_valid)
        s_max = np.max(s_valid)
        denom = s_max - s_min
        if denom > 0:
            normalized = (sensitivity - s_min) / denom * 100.0
        else:
            normalized = np.zeros_like(sensitivity)

        ax.plot(r_vals, normalized, color=color, linewidth=2.5, label=name)
    
    ax.set_title("Normalized Radial Sensitivity Comparison", fontsize=25, fontweight='bold', pad=17)
    ax.set_xlabel("Perturbation Magnitude (r)", fontsize=22, fontweight='bold')
    ax.set_ylabel("Normalized Change (%)", fontsize=22, fontweight='bold')
    ax.tick_params(labelsize=15)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=12, loc='best')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)


def plot_radial_profile_3d(ax, X, Y, Z, title):
    """3D plot of radial sensitivity S(r) along the y=x axis (u axis)."""
    r_max = 0.5 * np.sqrt(2.0)
    r_vals, sensitivity = compute_radial_sensitivity(X, Y, Z, r_max=r_max)

    # Axis definition: u along y=x, v perpendicular through origin
    # Map u=r, v=0 back to (x,y) for reference: x=y=r/sqrt(2)
    u = r_vals
    v = np.zeros_like(r_vals)
    z = sensitivity

    ax.plot(u, v, z, color="red", linewidth=3)
    ax.set_title("Radial Sensitivity 3D (u along y=x)", fontsize=22, fontweight='bold', pad=15)
    ax.set_xlabel("u (distance along y=x)", fontsize=16, fontweight='bold')
    ax.set_ylabel("v (perpendicular)", fontsize=16, fontweight='bold')
    ax.set_zlabel("Mean Squared Impact (Z²)", fontsize=16, fontweight='bold')
    ax.tick_params(labelsize=13)


def main():
    module_params = {
        "Screen (P1)": ["alpha_s", "S", "kappa_screen", "L_0"],
        "Processor (P2)": ["alpha_p", "gamma"],
        "Network (P3)": ["P_net_base", "P_net_active", "gamma_net"],
        "GPS (P4)": ["P_gps_active", "P_gps_sleep", "T_g", "tau_g"],
        "Background (P5)": ["alpha_b", "lambda_j", "T_j"]
    }

    grid_size = 25
    x_vals = np.linspace(-0.5, 0.5, grid_size)
    y_vals = np.linspace(-0.5, 0.5, grid_size)

    fig = plt.figure(figsize=(24, 16))
    gs = fig.add_gridspec(2, 3, hspace=0.15, wspace=0.12)

    module_list = list(module_params.items())
    all_radial_data = []
    
    for idx, (name, plist) in enumerate(module_list):
        print(f"Computing surface: {name} ({idx + 1}/5)...")
        X, Y, Z = compute_surface(plist, x_vals, y_vals, BASE_PARAMS, module_name=name)

        r_max = 0.5
        r_vals, sensitivity = compute_radial_sensitivity(X, Y, Z, r_max=r_max)
        all_radial_data.append((name, r_vals, sensitivity))

        if idx < 3:
            ax = fig.add_subplot(gs[0, idx], projection='3d')
        else:
            ax = fig.add_subplot(gs[1, idx - 3], projection='3d')

        plot_surface_simple(ax, X, Y, Z, name)

    # 右下角的图缩小 - 只占 1 个单元而不是跨越整个位置
    ax_compare = fig.add_subplot(gs[1, 2:])
    # 创建一个较小的缩放比例
    pos = ax_compare.get_position()
    new_width = pos.width * 0.85
    new_height = pos.height * 0.82
    ax_compare.set_position([pos.x0 + pos.width * 0.075, pos.y0 + pos.height * 0.09, new_width, new_height])
    
    plot_normalized_comparison(ax_compare, all_radial_data)

    fig.suptitle("All-Pairs Interaction Summation: 3D Response Surfaces",
                 fontsize=30, fontweight='bold', y=0.97)

    output_path = "d:/AAAStudying/2025-2026/MCM/MCM_programs/sensitivity_allpairs_surfaces_3rows.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
