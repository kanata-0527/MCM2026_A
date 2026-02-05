"""
Smartphone Power Consumption Simulation using Runge-Kutta Method
Based on load models and processor power consumption models

Author: MCM Team
Date: 2026
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from typing import Tuple, List, Dict
import pandas as pd


class LoadModel:
    """Load models for low and high usage scenarios"""
    
    def __init__(self):
        # Low load model parameters
        self.L_base = 0.08
        self.e = 0.02
        self.omega = 0.5
        self.noise_std = 0.005
        
        # High load model parameters
        self.L_peak = 0.95
        self.A = 0.30
        self.omega_high = 0.8
        self.spike_std = 0.08
    
    def low_load(self, t: float, noise: bool = True) -> float:
        """
        Low load model: load_low(t) = L_base + e·sin(ωt) + Noise(t)
        
        Parameters:
        -----------
        t : float
            Time
        noise : bool
            Whether to add Gaussian noise
        
        Returns:
        --------
        float
            Processor load value (normalized 0-1)
        """
        base = self.L_base + self.e * np.sin(self.omega * t)
        if noise:
            base += np.random.normal(0, self.noise_std)
        return np.clip(base, 0, 1)
    
    def high_load(self, t: float, spike: bool = True) -> float:
        """
        High load model: load_high(t) = L_peak - A·|cos(ω_high·t)| + Spike(t)
        
        Parameters:
        -----------
        t : float
            Time
        spike : bool
            Whether to add spike noise
        
        Returns:
        --------
        float
            Processor load value (normalized 0-1)
        """
        base = self.L_peak - self.A * np.abs(np.cos(self.omega_high * t))
        if spike:
            # Add occasional spikes
            spike_noise = np.random.normal(0, self.spike_std)
            base += spike_noise
        return np.clip(base, 0, 1)
    
    def mixed_load(self, t: float, low_ratio: float = 0.7) -> float:
        """
        Mixed load scenario combining low and high loads
        
        Parameters:
        -----------
        t : float
            Time
        low_ratio : float
            Ratio of low load contribution (0-1)
        
        Returns:
        --------
        float
            Mixed processor load
        """
        low = self.low_load(t)
        high = self.high_load(t)
        return low_ratio * low + (1 - low_ratio) * high


class PhoneModel:
    """Smartphone processor power consumption model"""
    
    PHONE_TYPES = {
        'standard': {
            'name': 'Standard Smartphone (typical mid-range device)',
            'alpha': 3.5,  # W, nominal value
            'gamma': 1.5,  # Non-linearity exponent
            'alpha_range': (2.5, 4.5)  # Range for uncertainty analysis
        }
    }
    
    def __init__(self, phone_type: str = 'standard'):
        """
        Initialize phone model
        
        Parameters:
        -----------
        phone_type : str
            Type of phone: 'standard' is the default
        """
        if phone_type not in self.PHONE_TYPES:
            raise ValueError(f"Phone type must be one of {list(self.PHONE_TYPES.keys())}")
        
        self.phone_type = phone_type
        self.specs = self.PHONE_TYPES[phone_type]
        self.alpha = self.specs['alpha']
        self.gamma = self.specs['gamma']
        self.alpha_range = self.specs['alpha_range']
    
    def power_consumption(self, load: float, num_tasks: int = 1, 
                         task_weights: List[float] = None) -> float:
        """
        Calculate processor power consumption
        P_processor(t) = α_p · (∑N(t)_i=1 w_i·load_i(t))^γ
        
        Parameters:
        -----------
        load : float
            Current load value (0-1)
        num_tasks : int
            Number of active tasks N(t)
        task_weights : List[float]
            Weights for each task w_i
        
        Returns:
        --------
        float
            Power consumption in Watts
        """
        if task_weights is None:
            task_weights = [1.0 / num_tasks] * num_tasks
        
        # Normalize weights to sum to 1
        task_weights = np.array(task_weights)
        task_weights = task_weights / np.sum(task_weights)
        
        # Create load array if only single value provided
        if not isinstance(load, (list, np.ndarray)):
            loads = np.array([load] * num_tasks)
        else:
            loads = np.array(load)
        
        # Calculate weighted sum of loads
        weighted_sum = np.sum(task_weights * loads)
        
        # Apply power law with non-linearity exponent
        power = self.alpha * (weighted_sum ** self.gamma)
        
        return max(0, power)  # Ensure non-negative power


class RungeKuttaSolver:
    """Runge-Kutta 4th order method for ODE solving"""
    
    @staticmethod
    def rk4_step(t: float, y: float, dt: float, dydt_func) -> float:
        """
        Single RK4 step
        
        Parameters:
        -----------
        t : float
            Current time
        y : float
            Current state value
        dt : float
            Time step
        dydt_func : callable
            Function computing dy/dt
        
        Returns:
        --------
        float
            New state value
        """
        k1 = dydt_func(t, y)
        k2 = dydt_func(t + dt/2, y + k1*dt/2)
        k3 = dydt_func(t + dt/2, y + k2*dt/2)
        k4 = dydt_func(t + dt, y + k3*dt)
        
        return y + (k1 + 2*k2 + 2*k3 + k4) * dt / 6.0
    
    @staticmethod
    def solve(dydt_func, y0: float, t_span: Tuple[float, float], 
              num_points: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve ODE using RK4 method
        
        Parameters:
        -----------
        dydt_func : callable
            Function computing dy/dt = f(t, y)
        y0 : float
            Initial condition
        t_span : Tuple[float, float]
            Time span (t_start, t_end)
        num_points : int
            Number of time points
        
        Returns:
        --------
        Tuple[np.ndarray, np.ndarray]
            Time array and solution array
        """
        t_start, t_end = t_span
        t = np.linspace(t_start, t_end, num_points)
        dt = (t_end - t_start) / (num_points - 1)
        
        y = np.zeros(num_points)
        y[0] = y0
        
        for i in range(num_points - 1):
            y[i + 1] = RungeKuttaSolver.rk4_step(t[i], y[i], dt, dydt_func)
        
        return t, y


class BatteryDynamics:
    """
    Battery discharge dynamics model
    
    Battery capacity model considering:
    - Processor power consumption
    - Display power consumption (approximated)
    - Baseline/idle power
    - Efficiency losses
    """
    
    def __init__(self, battery_capacity_mah: float = 4500, 
                 nominal_voltage: float = 3.85):
        """
        Initialize battery model
        
        Parameters:
        -----------
        battery_capacity_mah : float
            Battery capacity in mAh
        nominal_voltage : float
            Nominal battery voltage in V
        """
        self.battery_capacity_mah = battery_capacity_mah
        self.nominal_voltage = nominal_voltage
        # Convert mAh to Wh: Wh = mAh * V / 1000
        self.battery_capacity_wh = battery_capacity_mah * nominal_voltage / 1000
        
        # Power consumption components (in Watts)
        self.display_power_idle = 0.5  # Idle display power
        self.display_power_max = 2.0   # Max display power
        self.baseline_power = 0.2      # Baseline/idle system power
    
    def get_total_power(self, processor_power: float, 
                        display_brightness: float = 0.5) -> float:
        """
        Calculate total system power consumption
        
        Parameters:
        -----------
        processor_power : float
            Processor power consumption (W)
        display_brightness : float
            Display brightness (0-1)
        
        Returns:
        --------
        float
            Total system power consumption (W)
        """
        display_power = (self.display_power_idle + 
                        display_brightness * (self.display_power_max - self.display_power_idle))
        
        total_power = processor_power + display_power + self.baseline_power
        return total_power
    
    def battery_depletion_rate(self, processor_power: float,
                               display_brightness: float = 0.5) -> float:
        """
        Calculate battery depletion rate (mAh per second)
        
        Parameters:
        -----------
        processor_power : float
            Processor power consumption (W)
        display_brightness : float
            Display brightness (0-1)
        
        Returns:
        --------
        float
            Battery depletion rate (mAh per second)
        """
        total_power = self.get_total_power(processor_power, display_brightness)
        # Convert power (W) to energy rate
        # Current (mA) = Power (W) / Voltage (V) * 1000
        # Battery capacity in mAh, so depletion in mAh/second
        current_ma = (total_power / self.nominal_voltage) * 1000
        depletion_rate = current_ma / 3600  # Convert from mA/hour to mA/second
        return depletion_rate


def simulate_smartphone_power(phone_type: str = 'standard',
                               load_scenario: str = 'low',
                               duration: float = 3600,  # seconds
                               num_tasks: int = 2,
                               display_brightness: float = 0.5,
                               alpha_override: float = None) -> Dict:
    """
    Simulate smartphone power consumption over time using RK4 method
    
    Parameters:
    -----------
    phone_type : str
        Type of phone: 'standard' is the default
    load_scenario : str
        Load scenario: 'low', 'high', or 'mixed'
    duration : float
        Simulation duration in seconds
    num_tasks : int
        Number of concurrent tasks
    display_brightness : float
        Display brightness (0-1)
    alpha_override : float
        Override alpha value if specified (for sensitivity analysis)
    
    Returns:
    --------
    Dict
        Dictionary containing simulation results
    """
    # Initialize models
    load_model = LoadModel()
    phone_model = PhoneModel(phone_type)
    battery_model = BatteryDynamics()
    
    # Use override alpha if specified
    if alpha_override is not None:
        phone_model.alpha = alpha_override
    
    # Determine load scenario
    if load_scenario == 'low':
        load_func = load_model.low_load
    elif load_scenario == 'high':
        load_func = load_model.high_load
    elif load_scenario == 'mixed':
        load_func = lambda t: load_model.mixed_load(t, low_ratio=0.6)
    else:
        raise ValueError(f"Unknown load scenario: {load_scenario}")
    
    # Number of time points
    num_points = int(duration / 2)  # 2-second intervals
    
    # Define ODE for battery state
    def battery_ode(t, battery_percentage):
        # Get current processor load
        current_load = load_func(t)
        
        # Calculate processor power
        processor_power = phone_model.power_consumption(current_load, num_tasks)
        
        # Calculate battery depletion rate (mAh/s)
        depletion_rate_ma_per_s = battery_model.battery_depletion_rate(
            processor_power, display_brightness
        )
        
        # Convert mAh/s to percentage per second
        # Percentage per second = (mAh/s) / battery_capacity_mah * 100
        depletion_rate_percent_per_s = (depletion_rate_ma_per_s / battery_model.battery_capacity_mah) * 100
        
        return -depletion_rate_percent_per_s  # Negative because battery is depleting
    
    # Solve using RK4
    solver = RungeKuttaSolver()
    t_array, battery_array = solver.solve(battery_ode, y0=100, 
                                         t_span=(0, duration), 
                                         num_points=num_points)
    
    # Calculate processor loads and power for each time point
    processor_loads = np.array([load_func(t) for t in t_array])
    processor_powers = np.array([phone_model.power_consumption(load, num_tasks) 
                                 for load in processor_loads])
    total_powers = np.array([battery_model.get_total_power(p, display_brightness) 
                             for p in processor_powers])
    
    # Convert time to hours for readability
    t_hours = t_array / 3600
    
    return {
        'time_s': t_array,
        'time_h': t_hours,
        'battery_percentage': battery_array,
        'processor_load': processor_loads,
        'processor_power': processor_powers,
        'total_power': total_powers,
        'phone_type': phone_type,
        'phone_specs': phone_model.specs,
        'load_scenario': load_scenario,
        'num_tasks': num_tasks,
        'display_brightness': display_brightness,
        'battery_capacity_wh': battery_model.battery_capacity_wh
    }


def run_comparative_analysis():
    """Run comprehensive comparative analysis across different scenarios"""
    
    scenarios = []
    
    # Test different phone types with low load
    for phone_type in ['flagship', 'mid-range', 'budget']:
        result = simulate_smartphone_power(
            phone_type=phone_type,
            load_scenario='low',
            duration=7200,  # 2 hours
            num_tasks=1,
            display_brightness=0.5
        )
        scenarios.append(result)
    
    return scenarios


def plot_results(result: Dict, save_path: str = None):
    """
    Plot simulation results with high-quality visualization
    
    Parameters:
    -----------
    result : Dict
        Simulation results dictionary
    save_path : str
        Path to save the figure (optional)
    """
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Color scheme
    color_load = '#2E86AB'
    color_power = '#A23B72'
    color_battery = '#F18F01'
    color_total = '#C73E1D'
    
    # 1. Processor Load
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(result['time_h'], result['processor_load'], color=color_load, linewidth=2.5, alpha=0.8, label='Processor Load')
    ax1.fill_between(result['time_h'], result['processor_load'], alpha=0.2, color=color_load)
    ax1.set_ylabel('Load (normalized)', fontsize=12, fontweight='bold')
    ax1.set_title('Processor Load Profile: load(t) = L_base + e·sin(ωt) + Noise(t)', 
                  fontsize=13, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim([-0.05, 1.05])
    ax1.legend(loc='upper right', fontsize=11, framealpha=0.95)
    
    # 2. Processor Power
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(result['time_h'], result['processor_power'], color=color_power, linewidth=2.5, alpha=0.8)
    ax2.fill_between(result['time_h'], result['processor_power'], alpha=0.25, color=color_power)
    ax2.set_ylabel('Power (W)', fontsize=11, fontweight='bold')
    ax2.set_title('Processor Power: P = α·L^γ', fontsize=12, fontweight='bold', pad=12)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.text(0.98, 0.95, f'Mean: {np.mean(result["processor_power"]):.3f}W\nMax: {np.max(result["processor_power"]):.3f}W',
            transform=ax2.transAxes, fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 3. Total System Power
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(result['time_h'], result['total_power'], color=color_total, linewidth=2.5, alpha=0.8, label='Total System')
    ax3.plot(result['time_h'], result['processor_power'], color=color_power, linewidth=1.5, alpha=0.6, linestyle='--', label='Processor Only')
    ax3.fill_between(result['time_h'], result['processor_power'], result['total_power'], 
                     alpha=0.2, color='green', label='Display + System')
    ax3.set_ylabel('Power (W)', fontsize=11, fontweight='bold')
    ax3.set_title('Total System Power Breakdown', fontsize=12, fontweight='bold', pad=12)
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.legend(loc='upper right', fontsize=10, framealpha=0.95)
    
    # 4. Battery Level
    ax4 = fig.add_subplot(gs[2, :])
    ax4.plot(result['time_h'], result['battery_percentage'], color=color_battery, linewidth=3, alpha=0.85)
    ax4.fill_between(result['time_h'], result['battery_percentage'], alpha=0.3, color=color_battery)
    # Add reference lines
    ax4.axhline(y=20, color='red', linestyle='--', alpha=0.3, linewidth=1.5, label='Low Battery (20%)')
    ax4.axhline(y=0, color='red', linestyle='-', alpha=0.2, linewidth=1)
    ax4.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Battery Level (%)', fontsize=12, fontweight='bold')
    ax4.set_title('Battery Discharge Over Time', fontsize=13, fontweight='bold', pad=15)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.set_ylim([0, 105])
    ax4.legend(loc='upper right', fontsize=11, framealpha=0.95)
    
    # Add statistics box
    stats_text = f"""Simulation Summary
{"─"*35}
Duration: {result['time_h'][-1]:.2f} hours
Initial Battery: 100%
Final Battery: {result['battery_percentage'][-1]:.1f}%
Battery Consumed: {100-result['battery_percentage'][-1]:.2f}%
Estimated Life: {-result['time_h'][-1]*100/(result['battery_percentage'][-1]-100):.1f} hours"""
    
    fig.text(0.99, 0.01, stats_text, fontsize=10, verticalalignment='bottom', horizontalalignment='right',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7, pad=0.8))
    
    fig.suptitle('Smartphone Power Consumption Analysis - Runge-Kutta Simulation', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ High-quality figure saved to {save_path}")
    
    return fig


def main():
    """Main execution"""
    
    print("=" * 70)
    print("Smartphone Power Consumption Simulation using Runge-Kutta Method")
    print("=" * 70)
    
    # Run simulations for different scenarios
    scenarios_config = [
        ('standard', 'low', 'Low Load Scenario'),
        ('standard', 'high', 'High Load Scenario'),
    ]
    
    results = {}
    
    for phone_type, load_scenario, description in scenarios_config:
        print(f"\nSimulating: {description}...")
        
        result = simulate_smartphone_power(
            phone_type=phone_type,
            load_scenario=load_scenario,
            duration=7200,  # 2 hours
            num_tasks=2,
            display_brightness=0.5
        )
        
        results[description] = result
        
        # Print summary
        print(f"  Load Scenario: {load_scenario.upper()}")
        print(f"  Initial Battery: 100%")
        print(f"  Final Battery: {result['battery_percentage'][-1]:.2f}%")
        print(f"  Battery Consumed: {100 - result['battery_percentage'][-1]:.2f}%")
        print(f"  Avg Processor Power: {np.mean(result['processor_power']):.3f} W")
        print(f"  Max Processor Power: {np.max(result['processor_power']):.3f} W")
        print(f"  Min Processor Power: {np.min(result['processor_power']):.3f} W")
        print(f"  Avg Total System Power: {np.mean(result['total_power']):.3f} W")
        estimated_life = -result['time_h'][-1] * 100 / (result['battery_percentage'][-1] - 100)
        print(f"  Estimated Battery Life (extrapolated): {estimated_life:.2f} hours")
    
    # Create comparison plot
    print("\n" + "=" * 70)
    print("Creating high-quality visualizations...")
    
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)
    
    color_low = '#2E86AB'
    color_high = '#A23B72'
    
    result_low = results['Low Load Scenario']
    result_high = results['High Load Scenario']
    
    # Low Load
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(result_low['time_h'], result_low['processor_load'], color=color_low, linewidth=2.5, alpha=0.85)
    ax1.fill_between(result_low['time_h'], result_low['processor_load'], alpha=0.25, color=color_low)
    ax1.set_ylabel('Load (normalized)', fontsize=11, fontweight='bold')
    ax1.set_title('Low Load Scenario: Background Tasks\nload_low(t) = L_base + e·sin(ωt) + Noise(t)', 
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim([-0.05, 0.25])
    
    # High Load
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(result_high['time_h'], result_high['processor_load'], color=color_high, linewidth=2.5, alpha=0.85)
    ax2.fill_between(result_high['time_h'], result_high['processor_load'], alpha=0.25, color=color_high)
    ax2.set_ylabel('Load (normalized)', fontsize=11, fontweight='bold')
    ax2.set_title('High Load Scenario: Intensive Tasks\nload_high(t) = L_peak - A·|cos(ω_high·t)| + Spike(t)', 
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_ylim([0.4, 1.05])
    
    # Power Comparison
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(result_low['time_h'], result_low['processor_power'], color=color_low, linewidth=2.5, alpha=0.85, label='Low Load')
    ax3.fill_between(result_low['time_h'], result_low['processor_power'], alpha=0.25, color=color_low)
    ax3.set_xlabel('Time (hours)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Power (W)', fontsize=11, fontweight='bold')
    ax3.set_title('Processor Power - Low Load', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.legend(fontsize=10)
    
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(result_high['time_h'], result_high['processor_power'], color=color_high, linewidth=2.5, alpha=0.85, label='High Load')
    ax4.fill_between(result_high['time_h'], result_high['processor_power'], alpha=0.25, color=color_high)
    ax4.set_xlabel('Time (hours)', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Power (W)', fontsize=11, fontweight='bold')
    ax4.set_title('Processor Power - High Load', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.legend(fontsize=10)
    
    fig.suptitle('Load and Power Consumption Profiles with Noise & Spike Effects', 
                fontsize=14, fontweight='bold', y=0.98)
    
    plt.savefig('d:\\AAAStudying\\2025-2026\\MCM\\2026_MCM-ICM_Problems\\MCM_programs\\load_power_analysis.png',
                dpi=300, bbox_inches='tight', facecolor='white')
    print("✓ Load and power analysis saved")
    
    print("\n" + "=" * 70)
    print("Simulation completed successfully!")
    print("=" * 70)
    
    return results


if __name__ == '__main__':
    results = main()
