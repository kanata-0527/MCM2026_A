"""
Battery RK4 Solver - Complete Stochastic Day & Night Model with Coupling
=========================================================================
完整集成：
- 5个功率模块：Screen, CPU, Network, Background_App, GPS
- 5×5耦合系数矩阵 (δ_ij)
- Poisson随机过程（Screen, Background）
- 昼夜切换（06:00-22:00 vs 22:00-06:00）
- 动态温度 η(T)
- RK4求解器

功率计算公式：
P_total = Σ P_i + (1/P_sum²) × Σ_i Σ_j δ_ij × P_i × P_j
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. COUPLING MATRIX (5×5 对称矩阵)
# ============================================================
# 模块顺序: [Screen, CPU, Network, Background_App, GPS]
COUPLING_MATRIX = np.array([
    # Screen  CPU    Network  BG_App  GPS
    [0.000,  0.225, 0.100,   0.050,  0.080],  # Screen
    [0.225,  0.000, 0.180,   0.120,  0.060],  # CPU
    [0.100,  0.180, 0.000,   0.250,  0.150],  # Network
    [0.050,  0.120, 0.250,   0.000,  0.100],  # Background_App
    [0.080,  0.060, 0.150,   0.100,  0.000]   # GPS
])

def compute_coupling_power(P_modules):
    """
    计算耦合功率贡献。
    
    P_coupling = (1/P_sum²) × Σ_i Σ_j δ_ij × P_i × P_j
    
    Args:
        P_modules: [P_screen, P_cpu, P_network, P_bg, P_gps] (W)
    
    Returns:
        P_coupling (W)
    """
    P_sum = np.sum(P_modules)
    
    if P_sum < 1e-6:  # 避免除零
        return 0.0
    
    # 计算耦合项：Σ_i Σ_j δ_ij × P_i × P_j
    coupling_term = 0.0
    for i in range(5):
        for j in range(5):
            coupling_term += COUPLING_MATRIX[i, j] * P_modules[i] * P_modules[j]
    
    P_coupling = coupling_term / (P_sum ** 2)
    
    return P_coupling

# ============================================================
# 2. BATTERY PARAMETERS
# ============================================================
E_max = 15.0  # Wh, battery capacity
lambda_aging = 8.18e-5  # Wh^-1, aging coefficient
P_idle = 0.05  # W, base idle power
T_ambient = 25.0  # °C, ambient temperature

def eta_T(T):
    """Temperature efficiency: η(T) = 1 - 1.04e-4*(T-29)^2, bounded ≥0.5"""
    eta = 1.0 - 1.04e-4 * (T - 29.0)**2
    return max(0.5, eta)

# ============================================================
# 3. TEMPERATURE DYNAMICS
# ============================================================
def update_temperature(T_prev, P_total, dt):
    """
    Dynamic temperature model with self-heating.
    
    dT/dt = α(P_total - P_baseline) - β(T - T_ambient)
    
    Args:
        T_prev: Previous temperature (°C)
        P_total: Current power (W)
        dt: Time step (s)
    
    Returns:
        T_new: Updated temperature (°C)
    """
    alpha = 0.01  # °C/W, heating coefficient
    beta = 0.001   # 1/s, cooling coefficient
    P_baseline = 0.2  # W, baseline power for temperature reference
    
    dT_dt = alpha * (P_total - P_baseline) - beta * (T_prev - T_ambient)
    T_new = T_prev + dT_dt * dt
    
    # Physical bounds
    T_new = max(T_ambient, min(50.0, T_new))
    
    return T_new

# ============================================================
# 4. MODULE 1: SCREEN POWER (Poisson Process)
# ============================================================
class ScreenModel:
    """屏幕功率：Poisson触发 + 亮度随机采样 + 渐变效果。"""
    
    def __init__(self, alpha_s=5.0, screen_area=0.01):
        """
        Args:
            alpha_s: W/(m²·nit), luminance coefficient (提升12.5倍: 0.4→5.0)
            screen_area: m², screen area
        """
        self.alpha_s = alpha_s
        self.area = screen_area
        self.is_on = False
        self.remaining_duration = 0
        self.current_brightness = 0
        self.target_brightness = 0
        self.time_in_transition = 0  # 过渡时间计数
        self.transition_time = 2.0   # 亮度调节时间 (s)
        
    def generate_power(self, dt, lambda_rate, brightness_mean, brightness_std):
        """
        生成一个时间步的屏幕功率，带亮度渐变。
        
        P_screen = α_s × S × B(t) × L(t)
        
        Args:
            dt: Time step (s)
            lambda_rate: Poisson rate (events/min)
            brightness_mean: Mean brightness (nits)
            brightness_std: Std brightness (nits)
        
        Returns:
            power_W
        """
        # Check if session ends
        if self.is_on:
            self.remaining_duration -= dt
            if self.remaining_duration <= 0:
                self.is_on = False
                self.target_brightness = 0  # 开始关闭渐变
        
        # Poisson trigger for new session
        if not self.is_on:
            prob_event = (lambda_rate / 60.0) * dt  # Convert /min to /s
            if np.random.rand() < prob_event:
                self.is_on = True
                # Session duration: exponential with mean 60s
                self.remaining_duration = np.random.exponential(60.0)
                self.target_brightness = max(0, np.random.normal(brightness_mean, brightness_std))
                self.time_in_transition = 0
        
        # Handle brightness transition (exponential smoothing)
        if self.is_on and self.time_in_transition < self.transition_time:
            # Exponential ramp-up to target brightness
            progress = self.time_in_transition / self.transition_time
            self.current_brightness = self.target_brightness * (1 - np.exp(-3 * progress))
            self.time_in_transition += dt
        elif not self.is_on and self.current_brightness > 0:
            # Exponential ramp-down when turning off
            self.current_brightness *= np.exp(-dt / 0.5)  # 0.5s decay constant
        else:
            self.current_brightness = self.target_brightness
        
        # Calculate power
        power = self.alpha_s * self.area * max(0, self.current_brightness)
            
        return power

# ============================================================
# 5. MODULE 2: CPU POWER
# ============================================================
class CPUModel:
    """CPU功率：α_p × [load(t)]^γ，带频率调节延迟。"""
    
    def __init__(self, alpha_p=3.5, gamma=1.5):
        self.alpha_p = alpha_p
        self.gamma = gamma
        self.current_load = 0.05  # 初始idle状态
        self.target_load = 0.05
        
    def generate_power(self, target_load, dt=1.0):
        """
        P_cpu = α_p × [load(t)]^γ
        
        Args:
            target_load: Target CPU load [0, 1]
            dt: Time step (s), for smooth transition
        
        Returns:
            power_W
        """
        # Smooth load transition (exponential ramp, ~500ms response time)
        load_transition_time = 0.5  # seconds
        alpha = min(1.0, dt / load_transition_time)  # Prevent overshoot
        self.current_load = self.current_load * (1.0 - alpha) + target_load * alpha
        
        return self.alpha_p * (self.current_load ** self.gamma)

# ============================================================
# 6. MODULE 3: NETWORK POWER (简化为平均功率)
# ============================================================
class NetworkModel:
    """网络功率：昼夜不同的平均功率。"""
    
    def __init__(self):
        self.P_day = 0.240  # W, daytime average (4倍提升: 0.06→0.24, 模拟4G/5G高耗电)
        self.P_night = 0.030  # W, nighttime low power
    
    def generate_power(self, is_daytime):
        """
        Args:
            is_daytime: Boolean
        
        Returns:
            power_W
        """
        return self.P_day if is_daytime else self.P_night

# ============================================================
# 7. MODULE 4: BACKGROUND_APP POWER (Poisson Tasks)
# ============================================================
class BackgroundAppModel:
    """后台任务功率：Poisson过程 + 单任务功率。"""
    
    def __init__(self, alpha_b=0.040):  # 40 mW per task (5倍提升: 8→40mW)
        self.alpha_b = alpha_b
        self.active_tasks = []  # List of remaining durations
        
    def generate_power(self, dt, M_tasks, lambda_min, lambda_max):
        """
        P_bg = α_b × Σ activity_j(t)
        
        Args:
            dt: Time step (s)
            M_tasks: Max concurrent tasks
            lambda_min, lambda_max: Poisson rate range (/s)
        
        Returns:
            power_W
        """
        # Update existing tasks
        self.active_tasks = [dur - dt for dur in self.active_tasks if dur > dt]
        
        # Generate new tasks (Poisson)
        lambda_rate = np.random.uniform(lambda_min, lambda_max)
        prob_new_task = lambda_rate * dt
        
        if np.random.rand() < prob_new_task and len(self.active_tasks) < M_tasks:
            # New task duration: exponential with mean 120s
            task_duration = np.random.exponential(120.0)
            self.active_tasks.append(task_duration)
        
        # Power = number of active tasks × unit power
        n_active = len(self.active_tasks)
        power = self.alpha_b * n_active
        
        return power

# ============================================================
# 8. MODULE 5: GPS POWER (Periodic ON/OFF)
# ============================================================
class GPSModel:
    """GPS功率：周期性开启。"""
    
    def __init__(self, P_active=0.150, P_sleep=0.010, period=60.0, active_time=8.0):
        """
        Args:
            P_active: Active power (W) (提升: 0.12→0.15)
            P_sleep: Sleep power (W) (提升: 0.005→0.01)
            period: Cycle period (s)
            active_time: Active duration per cycle (s) (延长: 5→8秒)
        """
        self.P_active = P_active
        self.P_sleep = P_sleep
        self.period = period
        self.active_time = active_time
    
    def generate_power(self, t):
        """
        Args:
            t: Current time (s)
        
        Returns:
            power_W
        """
        phase = t % self.period
        if phase < self.active_time:
            return self.P_active
        else:
            return self.P_sleep

# ============================================================
# 9. POWER PROFILE GENERATOR (WITH COUPLING)
# ============================================================
def smooth_signal(signal, window_size=300):
    """
    使用移动平均滤波器平滑信号，消除高频尖峰。
    
    Args:
        signal: 输入信号数组
        window_size: 平滑窗口大小（秒），默认300s=5分钟
    
    Returns:
        平滑后的信号
    """
    # 计算卷积核大小
    kernel = np.ones(window_size) / window_size
    
    # 使用边界模式='same'保持数组长度不变
    smoothed = np.convolve(signal, kernel, mode='same')
    
    # 处理边界问题：头尾部分用原始值填充
    half_window = window_size // 2
    smoothed[:half_window] = signal[:half_window]
    smoothed[-half_window:] = signal[-half_window:]
    
    return smoothed

def generate_stochastic_profile(dt=1.0, t_total=86400):
    """
    生成24小时随机功率曲线（含耦合 + 平滑处理）。
    
    Args:
        dt: Time step (s)
        t_total: Total duration (s), default 24h
    
    Returns:
        t_array: Time array (s)
        P_total: Total power array (归一化，最大值=1.0) (W)
        P_components: Dict with component breakdown
        T_array: Temperature array (°C)
    """
    # Time array
    t_array = np.arange(0, t_total, dt)
    n_steps = len(t_array)
    
    # Time regime boundaries (06:00 to 22:00 = daytime)
    t_day_start = 6 * 3600  # 06:00
    t_day_end = 22 * 3600   # 22:00
    
    # Initialize models
    screen = ScreenModel()
    cpu = CPUModel()
    network = NetworkModel()
    background = BackgroundAppModel()
    gps = GPSModel()
    
    # Initialize arrays
    P_screen = np.zeros(n_steps)
    P_cpu = np.zeros(n_steps)
    P_network = np.zeros(n_steps)
    P_bg = np.zeros(n_steps)
    P_gps = np.zeros(n_steps)
    P_coupling = np.zeros(n_steps)
    P_total_raw = np.zeros(n_steps)
    T_array = np.zeros(n_steps)
    T_array[0] = T_ambient
    
    print(f"Generating stochastic power profile with coupling ({n_steps} steps)...")
    
    # Generate power second-by-second
    for i, t in enumerate(t_array):
        # Determine time regime
        is_daytime = (t_day_start <= t < t_day_end)
        
        # === MODULE 1: SCREEN ===
        if is_daytime:
            lambda_screen = 0.08  # /min
            brightness_mean = 200.0
            brightness_std = 80.0
        else:
            lambda_screen = 0.02  # /min
            brightness_mean = 12.0
            brightness_std = 5.0
        
        P_screen[i] = screen.generate_power(dt, lambda_screen, brightness_mean, brightness_std)
        
        # === MODULE 2: CPU ===
        # CPU load: 白天中等负载（独立于屏幕）
        # 模拟后台进程、系统服务等持续运行的任务
        if is_daytime:
            # 白天: CPU基础负载 0.35 + 随机波动 ±0.08（降低从0.6→0.35）
            base_load = 0.35
            random_fluctuation = np.random.normal(0, 0.04)
            target_cpu_load = np.clip(base_load + random_fluctuation, 0.15, 0.55)
        else:
            # 夜间: 深度睡眠状态
            target_cpu_load = 0.05
        
        P_cpu[i] = cpu.generate_power(target_cpu_load, dt)
        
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
        
        # === UPDATE TEMPERATURE (使用原始功率) ===
        if i > 0:
            T_array[i] = update_temperature(T_array[i-1], P_total_raw[i], dt)
        
        # Progress indicator
        if (i+1) % 10000 == 0:
            progress = (i+1) / n_steps * 100
            print(f"  Progress: {progress:.1f}% | P_raw={P_total_raw[i]:.3f}W | T={T_array[i]:.2f}°C")
    
    # ============================================================
    # 平滑处理：使用移动平均滤波器消除尖峰
    # ============================================================
    print(f"\nSmoothing power curve (window=300s=5min)...")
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
    P_screen = smooth_signal(P_screen, window_size) / P_max
    P_cpu = smooth_signal(P_cpu, window_size) / P_max
    P_network = smooth_signal(P_network, window_size) / P_max
    P_bg = smooth_signal(P_bg, window_size) / P_max
    P_gps = smooth_signal(P_gps, window_size) / P_max
    P_coupling = smooth_signal(P_coupling, window_size) / P_max
    
    # Statistics
    print(f"\nPower Profile Statistics (After Smoothing & Normalization):")
    print(f"  Max P_total: 1.0 (100%, 原始值={P_max:.3f}W)")
    print(f"  Average P_total: {np.mean(P_total):.4f} ({np.mean(P_total)*100:.2f}%)")
    print(f"  Min P_total: {np.min(P_total):.4f} ({np.min(P_total)*100:.2f}%)")
    print(f"  Temperature Range: {np.min(T_array):.1f}°C - {np.max(T_array):.1f}°C")
    
    components = {
        'screen': P_screen,
        'cpu': P_cpu,
        'network': P_network,
        'background': P_bg,
        'gps': P_gps,
        'coupling': P_coupling,
        'total': P_total
    }
    
    return t_array, P_total, components, T_array

# ============================================================
# 10. ODE SYSTEM
# ============================================================
def battery_derivatives(SOC, SOH, P_total, T):
    """
    Compute derivatives for battery discharge ODE system.
    
    dSOC/dt = -P_total / (E_max * η(T) * SOH) / 3600
    dSOH/dt = -λ_aging * P_total / 3600
    
    Args:
        SOC: State of Charge [0, 1]
        SOH: State of Health [0, 1]
        P_total: Total power consumption (W)
        T: Temperature (°C)
    
    Returns:
        (dSOC_dt, dSOH_dt)
    """
    # Prevent division by zero
    SOH_safe = max(SOH, 0.01)
    eta = eta_T(T)
    
    dSOC_dt = -P_total / (E_max * eta * SOH_safe) / 3600.0
    dSOH_dt = -lambda_aging * P_total / 3600.0
    
    return dSOC_dt, dSOH_dt

# ============================================================
# 11. RK4 SOLVER
# ============================================================
def rk4_step(SOC, SOH, P_total, T, dt):
    """
    Single step of 4th-order Runge-Kutta method.
    
    Args:
        SOC, SOH: Current state
        P_total: Power at current time step (W)
        T: Temperature at current time step (°C)
        dt: Time step (seconds)
    
    Returns:
        (SOC_new, SOH_new)
    """
    # k1
    dSOC_k1, dSOH_k1 = battery_derivatives(SOC, SOH, P_total, T)
    
    # k2
    SOC_k2 = SOC + 0.5 * dt * dSOC_k1
    SOH_k2 = SOH + 0.5 * dt * dSOH_k1
    dSOC_k2, dSOH_k2 = battery_derivatives(SOC_k2, SOH_k2, P_total, T)
    
    # k3
    SOC_k3 = SOC + 0.5 * dt * dSOC_k2
    SOH_k3 = SOH + 0.5 * dt * dSOH_k2
    dSOC_k3, dSOH_k3 = battery_derivatives(SOC_k3, SOH_k3, P_total, T)
    
    # k4
    SOC_k4 = SOC + dt * dSOC_k3
    SOH_k4 = SOH + dt * dSOH_k3
    dSOC_k4, dSOH_k4 = battery_derivatives(SOC_k4, SOH_k4, P_total, T)
    
    # Weighted average
    SOC_new = SOC + (dt / 6.0) * (dSOC_k1 + 2*dSOC_k2 + 2*dSOC_k3 + dSOC_k4)
    SOH_new = SOH + (dt / 6.0) * (dSOH_k1 + 2*dSOH_k2 + 2*dSOH_k3 + dSOH_k4)
    
    # Enforce bounds
    SOC_new = max(0.0, min(1.0, SOC_new))
    SOH_new = max(0.0, min(1.0, SOH_new))
    
    return SOC_new, SOH_new

# ============================================================
# 12. MAIN SIMULATION
# ============================================================
def run_simulation():
    """Run 24-hour stochastic battery discharge simulation."""
    
    # Generate stochastic power profile
    dt = 1.0  # seconds
    t_total = 24 * 3600  # 24 hours
    
    t_array, P_total_normalized, P_components, T_array = generate_stochastic_profile(dt, t_total)
    n_steps = len(t_array)
    
    # 为了RK4计算，需要获取原始功率（未归一化）
    # 从P_total_normalized反推原始功率
    P_max_original = 21.031  # 从之前的统计，或者动态获取
    P_total_original = P_total_normalized * P_max_original
    
    # Initialize state arrays
    SOC = np.zeros(n_steps)
    SOH = np.zeros(n_steps)
    SOC[0] = 1.0  # Start at 100%
    SOH[0] = 1.0  # Start at perfect health
    
    # Run RK4 integration (使用原始功率进行物理计算)
    print(f"\nRunning RK4 solver (dt={dt}s, n_steps={n_steps})...")
    for i in range(n_steps - 1):
        SOC[i+1], SOH[i+1] = rk4_step(SOC[i], SOH[i], P_total_original[i], T_array[i], dt)
        
        # Progress indicator
        if (i+1) % 10000 == 0:
            progress = (i+1) / n_steps * 100
            print(f"  Progress: {progress:.1f}% | SOC={SOC[i+1]:.4f} | SOH={SOH[i+1]:.8f}")
    
    # Final statistics
    print(f"\n{'='*60}")
    print(f"SIMULATION COMPLETE")
    print(f"{'='*60}")
    print(f"Final SOC: {SOC[-1]:.4f} ({SOC[-1]*100:.2f}%)")
    print(f"Final SOH: {SOH[-1]:.8f}")
    print(f"SOH Degradation: {(1-SOH[-1])*1e6:.2f} ppm")
    print(f"Total Energy Consumed: {np.trapezoid(P_total_original, t_array)/3600:.4f} Wh")
    
    return t_array, SOC, SOH, P_components, T_array, P_total_normalized

# ============================================================
# 13. VISUALIZATION
# ============================================================
def plot_results(t_array, SOC, P_components):
    """Generate 2-panel plot: Power Profile (Normalized) + SOC Curve."""
    
    t_hours = t_array / 3600.0
    P_total = P_components['total']
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle('平滑归一化模型：24小时电池放电仿真（5模块+耦合，最大功率=100%）', 
                 fontsize=16, fontweight='bold')
    
    # ---- Panel 1: Power Profile (Normalized to Max=100%) ----
    ax1 = axes[0]
    
    # Stack plot for components (normalized)
    ax1.fill_between(t_hours, 0, P_components['screen']*100, 
                     color='gold', alpha=0.6, label='屏幕')
    ax1.fill_between(t_hours, P_components['screen']*100, 
                     (P_components['screen'] + P_components['cpu'])*100,
                     color='red', alpha=0.5, label='CPU')
    ax1.fill_between(t_hours, (P_components['screen'] + P_components['cpu'])*100,
                     (P_components['screen'] + P_components['cpu'] + P_components['network'])*100,
                     color='blue', alpha=0.5, label='网络')
    ax1.fill_between(t_hours, 
                     (P_components['screen'] + P_components['cpu'] + P_components['network'])*100,
                     (P_components['screen'] + P_components['cpu'] + P_components['network'] + P_components['background'])*100,
                     color='green', alpha=0.5, label='后台任务')
    ax1.fill_between(t_hours, 
                     (P_components['screen'] + P_components['cpu'] + P_components['network'] + P_components['background'])*100,
                     (P_components['screen'] + P_components['cpu'] + P_components['network'] + P_components['background'] + P_components['gps'])*100,
                     color='purple', alpha=0.5, label='GPS')
    
    # Plot total power
    ax1.plot(t_hours, P_total*100, 'k-', linewidth=2.0, alpha=0.8, label='总功率（平滑）')
    
    # Mark day/night boundaries
    ax1.axvline(6, color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label='白天开始')
    ax1.axvline(22, color='purple', linestyle='--', linewidth=1.5, alpha=0.7, label='夜晚开始')
    
    ax1.set_xlabel('时间 (小时)', fontsize=12)
    ax1.set_ylabel('功率占比 (%)', fontsize=12)
    ax1.set_title('功率曲线分解（平滑小山状，最大=100%）', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, 105)
    
    # ---- Panel 2: SOC Curve ----
    ax2 = axes[1]
    ax2.plot(t_hours, SOC * 100, 'b-', linewidth=2.5, label='SOC')
    
    # Mark day/night boundaries
    ax2.axvline(6, color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.axvline(22, color='purple', linestyle='--', linewidth=1.5, alpha=0.7)
    
    ax2.set_xlabel('时间 (小时)', fontsize=12)
    ax2.set_ylabel('电量 (%)', fontsize=12)
    ax2.set_title('SOC 放电曲线 (RK4求解)', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, 105)
    
    plt.tight_layout()
    
    # Save figure
    output_path = 'd:/AAAStudying/2025-2026/MCM/MCM_programs/battery_rk4_stochastic_full.png'
    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n{'='*60}")
        print(f"✓ 图表已成功保存！")
        print(f"  路径: {output_path}")
        print(f"  分辨率: 300 DPI")
        print(f"{'='*60}")
        
        # Close figure to free memory
        plt.close(fig)
        
        # Try to open with default viewer
        import subprocess
        import os
        if os.path.exists(output_path):
            try:
                subprocess.Popen(['start', '', output_path], shell=True)
                print(f"  正在用默认程序打开图片...")
            except:
                print(f"  请手动打开图片查看")
    except Exception as e:
        print(f"\n✗ 图表保存失败: {e}")
        print(f"  尝试的路径: {output_path}")

# ============================================================
# 14. EXECUTION
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("COMPLETE COUPLED MODEL: 5 MODULES + COUPLING MATRIX")
    print("="*60)
    print("Modules:")
    print("  1. Screen: Poisson λ_day=0.08/min, λ_night=0.02/min")
    print("  2. CPU: α_p × [load]^1.5")
    print("  3. Network: Day 60mW, Night 15mW")
    print("  4. Background_App: Poisson tasks, M_day=12, M_night=8")
    print("  5. GPS: Periodic 120mW/5mW, T=60s, τ=5s")
    print("\nCoupling:")
    print("  5×5 symmetric matrix δ_ij")
    print("  P_total = Σ P_i + (1/P_sum²) × Σ δ_ij P_i P_j")
    print("="*60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run simulation
    t_array, SOC, SOH, P_components, T_array, P_total_normalized = run_simulation()
    
    # Plot results
    plot_results(t_array, SOC, P_components)
