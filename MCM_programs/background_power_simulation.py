"""
Background Task Power Consumption Simulation - Day/Night Scenarios
Statistical Analysis with Poisson Process Properties

Model: P_background(t) = alpha_b * sum(activity_j(t))
Demonstrates: Exponential inter-arrival times, Poisson superposition, Energy integration

Scenarios:
- Daytime: Higher task wake-up frequency (more active background services)
- Nighttime: Lower task wake-up frequency (power saving mode)

Author: MCM Team
Date: 2026-02-01
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import expon, poisson
from typing import List, Tuple


class PoissonTaskGenerator:
    """Generate Poisson arrival times for background tasks"""
    
    def __init__(self, lambda_rate: float, total_time: float):
        self.lambda_rate = lambda_rate
        self.total_time = total_time
    
    def generate_arrivals(self) -> np.ndarray:
        """Generate Poisson arrival times using exponential inter-arrival times"""
        arrivals = []
        current_time = 0
        
        while current_time < self.total_time:
            inter_arrival = np.random.exponential(1.0 / self.lambda_rate)
            current_time += inter_arrival
            
            if current_time < self.total_time:
                arrivals.append(current_time)
        
        return np.array(arrivals)


class BackgroundTaskSimulator:
    """Simulate background task power consumption with statistical analysis"""
    
    def __init__(self, alpha_b: float, M: int, lambda_range: Tuple[float, float],
                 tau: float, T: float, dt: float, scenario: str = 'day'):
        """
        Initialize background task simulator
        
        Parameters:
        -----------
        alpha_b : float
            Power coefficient per active task (mW)
        M : int
            Number of background tasks
        lambda_range : Tuple[float, float]
            Range of Poisson arrival rates (min, max) in events/second
        tau : float
            Task execution duration (seconds)
        T : float
            Total simulation time (seconds)
        dt : float
            Time step (seconds)
        scenario : str
            'day' or 'night' scenario
        """
        self.alpha_b = alpha_b
        self.M = M
        self.lambda_range = lambda_range
        self.tau = tau
        self.T = T
        self.dt = dt
        self.scenario = scenario
        
        self.lambda_values = np.random.uniform(lambda_range[0], lambda_range[1], M)
        self.time_grid = np.arange(0, T, dt)
        self.n_steps = len(self.time_grid)
        self.activity_matrix = np.zeros((M, self.n_steps))
        self.arrival_times = []
    
    def generate_task_activities(self):
        """Generate activity patterns for all tasks using Poisson process"""
        scenario_name = "DAYTIME" if self.scenario == 'day' else "NIGHTTIME"
        print(f"\nGenerating Poisson activities for {self.M} tasks ({scenario_name})...")
        
        for j in range(self.M):
            generator = PoissonTaskGenerator(self.lambda_values[j], self.T)
            arrivals = generator.generate_arrivals()
            self.arrival_times.append(arrivals)
            
            print(f"Task {j+1:2d}: {len(arrivals):3d} wake-ups (λ={self.lambda_values[j]:.5f}/s)")
            
            for arrival in arrivals:
                start_idx = int(arrival / self.dt)
                end_idx = int((arrival + self.tau) / self.dt)
                start_idx = max(0, start_idx)
                end_idx = min(self.n_steps - 1, end_idx)
                self.activity_matrix[j, start_idx:end_idx+1] = 1
    
    def compute_power(self) -> np.ndarray:
        """Compute P_background(t) = alpha_b * sum(activity_j(t))"""
        total_activity = np.sum(self.activity_matrix, axis=0)
        power = self.alpha_b * total_activity
        return power
    
    def plot_statistical_analysis(self, power: np.ndarray, save_path: str = None):
        """
        Plot comprehensive statistical analysis
        Demonstrates: Exponential distribution, Poisson distribution, Energy integration
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.labelsize'] = 14
        plt.rcParams['axes.titlesize'] = 16
        
        # Create single figure with one subplot
        fig, ax1 = plt.subplots(1, 1, figsize=(16, 8), dpi=300)
        ax1_twin = ax1.twinx()
        
        time_h = self.time_grid / 3600
        time_min = self.time_grid / 60
        avg_power = np.mean(power)
        
        # Show first 15 minutes in detail
        detail_duration = 900  # 15 minutes in seconds
        detail_idx = int(detail_duration / self.dt)
        time_detail_min = time_min[:detail_idx]
        power_detail = power[:detail_idx]
        
        # Calculate cumulative energy
        energy_cumulative = np.cumsum(power) * self.dt / 1000  # Joules
        energy_detail = energy_cumulative[:detail_idx]
        
        # Scenario title
        scenario_name = "Daytime Scenario" if self.scenario == 'day' else "Nighttime Scenario"
        
        # Instantaneous power (left axis)
        line1 = ax1.plot(time_detail_min, power_detail, color='#E74C3C', linewidth=2.8, 
                        alpha=0.95, label='Instantaneous Power', zorder=3)
        ax1.fill_between(time_detail_min, power_detail, alpha=0.3, color='#E74C3C', zorder=1)
        
        # Cumulative energy (right axis)
        line2 = ax1_twin.plot(time_detail_min, energy_detail, color='#27AE60', linewidth=3.2, 
                             alpha=0.95, label='Cumulative Energy', zorder=2)
        ax1_twin.fill_between(time_detail_min, energy_detail, alpha=0.25, color='#27AE60', zorder=1)
        
        # Title and labels with larger fonts
        ax1.set_title(f'Background Task Power Consumption — {scenario_name}\n'
                     f'Poisson Process Model: P_background(t) = α_b × Σ activity_j(t)',
                     fontweight='bold', pad=20, fontsize=18)
        ax1.set_xlabel('Time (minutes)', fontweight='bold', fontsize=15)
        ax1.set_ylabel('Instantaneous Power (mW)', fontweight='bold', fontsize=15, color='#E74C3C')
        ax1_twin.set_ylabel('Cumulative Energy (J)', fontweight='bold', fontsize=15, color='#27AE60')
        
        # Combined legend in upper left corner
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left', fontsize=13, framealpha=0.96,
                  edgecolor='gray', fancybox=False, shadow=False)
        
        ax1.grid(True, alpha=0.4, color='gray', linewidth=0.8, linestyle='-')
        ax1.set_xlim([0, detail_duration/60])
        ax1.set_ylim([0, np.max(power)*1.1])
        ax1_twin.set_ylim([0, np.max(energy_detail)*1.1])
        ax1.tick_params(axis='y', labelcolor='#E74C3C', labelsize=13, width=1.5)
        ax1_twin.tick_params(axis='y', labelcolor='#27AE60', labelsize=13, width=1.5)
        ax1.tick_params(axis='x', labelsize=13, width=1.5)
        
        # Add statistics box below the legend
        total_energy = energy_cumulative[-1]
        stats_text = (
            f'Model: {self.M} Tasks, α_b={self.alpha_b} mW\n'
            f'Mean Power: {avg_power:.2f} mW\n'
            f'Total Energy: {total_energy:.2f} J'
        )
        ax1.text(0.02, 0.81, stats_text, transform=ax1.transAxes,
                fontsize=12, verticalalignment='top', horizontalalignment='left',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', 
                         alpha=0.9, edgecolor='orange', linewidth=2),
                fontweight='bold')
        
        plt.tight_layout()
        
        # Save figure
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"\n✓ Figure saved to {save_path}")
        
        plt.close()
    
    def print_summary(self, power: np.ndarray):
        """Print comprehensive statistical summary"""
        print("\n" + "="*70)
        print("BACKGROUND TASK POWER SIMULATION - STATISTICAL SUMMARY")
        print("="*70)
        
        print(f"\nModel Parameters:")
        print(f"  α_b (Active Power):     {self.alpha_b} mW")
        print(f"  M (Task Count):         {self.M}")
        print(f"  τ (Wake Duration):      {self.tau} s")
        print(f"  T (Simulation Time):    {self.T} s ({self.T/3600:.2f} hours)")
        print(f"  Δt (Time Step):         {self.dt} s")
        
        total_wakeups = sum(len(arr) for arr in self.arrival_times)
        print(f"\nPoisson Process Properties:")
        print(f"  Total Wake-ups:         {total_wakeups}")
        print(f"  Mean Rate (aggregate):  {total_wakeups/self.T:.4f} events/s")
        
        # Inter-arrival statistics
        all_inter = []
        for arr in self.arrival_times:
            if len(arr) > 1:
                all_inter.extend(np.diff(arr))
        if len(all_inter) > 0:
            print(f"  Mean Inter-arrival:     {np.mean(all_inter):.2f} s")
            print(f"  Theory (Exponential):   {1/(total_wakeups/self.T):.2f} s")
        
        # Concurrent task statistics
        concurrent = np.sum(self.activity_matrix, axis=0)
        print(f"\nConcurrent Task Statistics:")
        print(f"  Mean Active Tasks:      {np.mean(concurrent):.2f}")
        print(f"  Max Active Tasks:       {int(np.max(concurrent))}")
        
        print(f"\nPower Statistics:")
        print(f"  Mean Power:             {np.mean(power):.2f} mW")
        print(f"  Max Power:              {np.max(power):.2f} mW")
        print(f"  Std Dev:                {np.std(power):.2f} mW")
        print(f"  Active Time Ratio:      {100*np.sum(power>0)/len(power):.2f}%")
        
        energy_J = np.sum(power) * self.dt / 1000
        print(f"\nEnergy Consumption:")
        print(f"  Total Energy:           {energy_J:.2f} J ({energy_J/3.6:.2f} mWh)")
        print(f"  Average Power:          {energy_J / self.T * 1000:.2f} mW")
        
        print("\n" + "="*70)


def main():
    """Main simulation with day/night scenarios"""
    print("="*80)
    print("BACKGROUND TASK POWER SIMULATION - DAY/NIGHT SCENARIOS")
    print("Statistical Analysis with Poisson Process Properties")
    print("="*80)
    
    # Common parameters
    alpha_b = 8.0  # mW per active task
    tau = 5.0      # Task execution duration (seconds)
    T = 3600       # 1 hour simulation
    dt = 0.1       # 0.1s time step
    
    # =========================
    # DAYTIME SCENARIO
    # =========================
    print("\n" + "="*80)
    print("SCENARIO 1: DAYTIME (More active background services)")
    print("="*80)
    
    # Daytime: More tasks, higher wake-up frequency
    M_day = 12  # Active background tasks (reduced slightly)
    lambda_range_day = (0.008, 0.03)  # 33-125 seconds between wake-ups
    
    simulator_day = BackgroundTaskSimulator(
        alpha_b=alpha_b,
        M=M_day,
        lambda_range=lambda_range_day,
        tau=tau,
        T=T,
        dt=dt,
        scenario='day'
    )
    
    simulator_day.generate_task_activities()
    power_day = simulator_day.compute_power()
    simulator_day.print_summary(power_day)
    
    # Visualize daytime
    save_path_day = 'background_power_daytime.png'
    simulator_day.plot_statistical_analysis(power_day, save_path=save_path_day)
    
    # =========================
    # NIGHTTIME SCENARIO
    # =========================
    print("\n" + "="*80)
    print("SCENARIO 2: NIGHTTIME (Reduced background activity)")
    print("="*80)
    
    # Nighttime: Fewer tasks, lower wake-up frequency
    M_night = 8  # Fewer active background tasks
    lambda_range_night = (0.002, 0.01)  # 100-500 seconds between wake-ups
    
    simulator_night = BackgroundTaskSimulator(
        alpha_b=alpha_b,
        M=M_night,
        lambda_range=lambda_range_night,
        tau=tau,
        T=T,
        dt=dt,
        scenario='night'
    )
    
    simulator_night.generate_task_activities()
    power_night = simulator_night.compute_power()
    simulator_night.print_summary(power_night)
    
    # Visualize nighttime
    save_path_night = 'background_power_nighttime.png'
    simulator_night.plot_statistical_analysis(power_night, save_path=save_path_night)
    
    # =========================
    # COMPARISON SUMMARY
    # =========================
    print("\n" + "="*80)
    print("DAY vs NIGHT COMPARISON")
    print("="*80)
    
    energy_day = np.sum(power_day) * dt / 1000  # Joules
    energy_night = np.sum(power_night) * dt / 1000  # Joules
    
    print(f"\nEnergy Consumption:")
    print(f"  Daytime:   {energy_day:.2f} J ({energy_day/3.6:.2f} mWh)")
    print(f"  Nighttime: {energy_night:.2f} J ({energy_night/3.6:.2f} mWh)")
    print(f"  Ratio (Day/Night): {energy_day/energy_night:.2f}x")
    
    print(f"\nAverage Power:")
    print(f"  Daytime:   {np.mean(power_day):.2f} mW")
    print(f"  Nighttime: {np.mean(power_night):.2f} mW")
    print(f"  Ratio (Day/Night): {np.mean(power_day)/np.mean(power_night):.2f}x")
    
    print(f"\nTask Activity:")
    print(f"  Daytime Tasks:   {M_day}")
    print(f"  Nighttime Tasks: {M_night}")
    print(f"  Daytime λ range: [{lambda_range_day[0]:.4f}, {lambda_range_day[1]:.4f}] /s")
    print(f"  Nighttime λ range: [{lambda_range_night[0]:.4f}, {lambda_range_night[1]:.4f}] /s")
    
    print("\n" + "="*80)
    print("SIMULATION COMPLETE")
    print(f"✓ Daytime figure saved: {save_path_day}")
    print(f"✓ Nighttime figure saved: {save_path_night}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
