"""
Background Task Power Simulation - Simplified Version
Two-plot design: Power+Energy and Statistical Distributions
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import expon, poisson
from typing import List, Tuple

class PoissonTaskGenerator:
    """Generate Poisson process wake-up events"""
    
    def __init__(self, lambda_rate: float, duration: float, tau: float):
        self.lambda_rate = lambda_rate
        self.duration = duration
        self.tau = tau
        
    def generate_arrivals(self) -> np.ndarray:
        """Generate arrival times using exponential inter-arrival distribution"""
        arrivals = []
        t = 0
        while t < self.duration:
            inter_arrival = np.random.exponential(1.0 / self.lambda_rate)
            t += inter_arrival
            if t < self.duration:
                arrivals.append(t)
        return np.array(arrivals)

class BackgroundTaskSimulator:
    """Simulate background task power consumption"""
    
    def __init__(self, alpha_b: float = 800.0, M: int = 12, tau: float = 8.0, 
                 T: float = 3600.0, dt: float = 0.1):
        self.alpha_b = alpha_b  # Active power (mW)
        self.M = M              # Number of tasks
        self.tau = tau          # Wake duration (seconds)
        self.T = T              # Total simulation time (seconds)
        self.dt = dt            # Time step
        
        self.time_grid = np.arange(0, T, dt)
        self.arrival_times = []
        self.activity_matrix = None
        
    def generate_task_activities(self, lambda_rates: List[float]) -> np.ndarray:
        """Generate activity matrix for all tasks"""
        print(f"\nGenerating Poisson activities for {self.M} tasks...")
        
        N_steps = len(self.time_grid)
        self.activity_matrix = np.zeros((self.M, N_steps))
        
        for i, lambda_rate in enumerate(lambda_rates):
            generator = PoissonTaskGenerator(lambda_rate, self.T, self.tau)
            arrivals = generator.generate_arrivals()
            self.arrival_times.append(arrivals)
            
            print(f"Task {i+1:2d}: {len(arrivals):3d} wake-ups (λ={lambda_rate:.5f}/s)")
            
            for arrival_time in arrivals:
                start_idx = int(arrival_time / self.dt)
                end_idx = min(int((arrival_time + self.tau) / self.dt), N_steps)
                self.activity_matrix[i, start_idx:end_idx] = 1
        
        return self.activity_matrix
    
    def compute_power(self) -> np.ndarray:
        """Compute power consumption: P(t) = α_b * Σ(activity_j(t))"""
        concurrent_tasks = np.sum(self.activity_matrix, axis=0)
        power = self.alpha_b * concurrent_tasks
        return power
    
    def plot_analysis(self, power: np.ndarray, save_path: str = None):
        """Create simplified 2-plot analysis"""
        
        # Create figure
        fig = plt.figure(figsize=(20, 8), dpi=300)
        gs = GridSpec(1, 2, figure=fig, hspace=0.25, wspace=0.30, 
                 top=0.84, bottom=0.12, left=0.06, right=0.95)
        
        time_min = self.time_grid / 60
        avg_power = np.mean(power)
        
        # Show first 15 minutes in detail
        detail_duration = 900  # 15 minutes
        detail_idx = int(detail_duration / self.dt)
        time_detail_min = time_min[:detail_idx]
        power_detail = power[:detail_idx]
        
        # Calculate cumulative energy
        energy_cumulative = np.cumsum(power) * self.dt / 1000  # Joules
        energy_detail = energy_cumulative[:detail_idx]
        
        # ========== PLOT 1: Power & Cumulative Energy ==========
        ax1 = fig.add_subplot(gs[0, 0])
        ax1_twin = ax1.twinx()
        
        # Instantaneous power (left axis) - RED LINE
        line1 = ax1.plot(time_detail_min, power_detail, color='#E74C3C', linewidth=2.8, 
                        alpha=0.95, label='Instantaneous Power', zorder=3)
        ax1.fill_between(time_detail_min, power_detail, alpha=0.30, color='#E74C3C', zorder=1)
        
        # Cumulative energy (right axis) - GREEN LINE
        line2 = ax1_twin.plot(time_detail_min, energy_detail, color='#27AE60', linewidth=3.2, 
                             alpha=0.95, label='Cumulative Energy', zorder=2)
        ax1_twin.fill_between(time_detail_min, energy_detail, alpha=0.25, color='#27AE60', zorder=1)
        
        # Formatting
        ax1.set_xlabel('Time (minutes)', fontweight='bold', fontsize=14)
        ax1.set_ylabel('Instantaneous Power (mW)', fontweight='bold', fontsize=14, color='#E74C3C')
        ax1_twin.set_ylabel('Cumulative Energy (J)', fontweight='bold', fontsize=14, color='#27AE60')
        ax1.set_title('Power Consumption & Energy Integration Over Time',
                     fontweight='bold', pad=18, fontsize=15.5)
        
        # Combined legend in upper left
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left', fontsize=12, framealpha=0.96,
                  edgecolor='#95A5A6', fancybox=False, shadow=False, frameon=True)
        
        ax1.grid(True, alpha=0.35, color='gray', linewidth=0.9, linestyle='-')
        ax1.set_xlim([0, detail_duration/60])
        ax1.set_ylim([0, np.max(power)*1.1])
        ax1_twin.set_ylim([0, np.max(energy_detail)*1.12])
        ax1.tick_params(axis='y', labelcolor='#E74C3C', labelsize=12, width=1.5)
        ax1_twin.tick_params(axis='y', labelcolor='#27AE60', labelsize=12, width=1.5)
        ax1.tick_params(axis='x', labelsize=12, width=1.5)
        
        # ========== PLOT 2: Statistical Distributions ==========
        ax2 = fig.add_subplot(gs[0, 1])
        ax2_twin = ax2.twinx()
        
        # Calculate inter-arrival times (for Exponential distribution)
        all_inter_arrivals = []
        for arrivals in self.arrival_times:
            if len(arrivals) > 1:
                all_inter_arrivals.extend(np.diff(arrivals))
        all_inter_arrivals = np.array(all_inter_arrivals)
        
        # Calculate concurrent tasks (for Poisson distribution)
        concurrent_tasks = np.sum(self.activity_matrix, axis=0)
        task_counts = np.arange(0, int(np.max(concurrent_tasks)) + 1)
        hist_counts = np.array([np.sum(concurrent_tasks == k) for k in task_counts])
        hist_probs = hist_counts / np.sum(hist_counts)
        
        # LEFT AXIS: Inter-arrival time distribution (Exponential) with log scale
        eps = 1e-6  # floor for log scale visibility
        if len(all_inter_arrivals) > 0:
            counts, bins, patches = ax2.hist(all_inter_arrivals, bins=40, density=True, 
                            alpha=0.60, color='#5DADE2', edgecolor='#2874A6', 
                            linewidth=1.3, label='Inter-Arrival Times (Observed)', zorder=2)
            
            # Exponential fit
            mean_rate = 1.0 / np.mean(all_inter_arrivals)
            x_fit = np.linspace(0, np.max(all_inter_arrivals), 300)
            y_fit = np.maximum(expon.pdf(x_fit, scale=1/mean_rate), eps)
            ax2.plot(x_fit, y_fit, color='#E74C3C', linewidth=3.8, alpha=0.95,
                label=f'Exponential Fit (λ={mean_rate:.4f}/s)', zorder=10)
            ax2.fill_between(x_fit, y_fit, alpha=0.18, color='#E74C3C', zorder=1)
        
        # RIGHT AXIS: Concurrent tasks distribution (Poisson)
        bar_width = 0.65
        bars = ax2_twin.bar(task_counts, hist_probs, width=bar_width, alpha=0.70, 
                           color='#BB8FCE', edgecolor='#7D3C98', linewidth=1.8,
                           label='Concurrent Tasks (Observed)', zorder=3)
        
        # Poisson fit
        lambda_param = np.mean(concurrent_tasks)
        poisson_probs = np.maximum(poisson.pmf(task_counts, lambda_param), eps)
        ax2_twin.plot(task_counts, poisson_probs, 'o-', color='#27AE60', linewidth=3.5, 
                     markersize=11, markeredgewidth=2.2, markeredgecolor='white',
                     alpha=0.95, label=f'Poisson Fit (λ={lambda_param:.2f})', zorder=10)
        
        # Formatting
        ax2.set_xlabel('Inter-Arrival Time (s) / Concurrent Tasks Count', fontweight='bold', fontsize=14)
        ax2.set_ylabel('Probability Density (Exponential, log scale)', fontweight='bold', fontsize=14, color='#E74C3C')
        ax2_twin.set_ylabel('Probability (Poisson, log scale)', fontweight='bold', fontsize=14, color='#27AE60')
        ax2.set_title('Statistical Validation: Exponential Inter-Arrivals & Poisson Concurrency',
                     fontweight='bold', pad=18, fontsize=15.5)
        
        # Combined legend
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, 
                  loc='upper right', fontsize=12, framealpha=0.96,
                  edgecolor='#95A5A6', fancybox=False, shadow=False, frameon=True)
        
        ax2.set_yscale('log')
        ax2_twin.set_yscale('log')
        ax2.grid(True, alpha=0.35, color='gray', linewidth=0.9, linestyle='-', axis='y')
        ax2.set_xlim([0, max(np.max(all_inter_arrivals) if len(all_inter_arrivals) > 0 else 1, 
                            np.max(task_counts))*1.08])
        ax2.tick_params(axis='y', labelcolor='#E74C3C', labelsize=12, width=1.5)
        ax2_twin.tick_params(axis='y', labelcolor='#27AE60', labelsize=12, width=1.5)
        ax2.tick_params(axis='x', labelsize=12, width=1.5)
        ax2.set_ylim([eps, None])
        ax2_twin.set_ylim([eps, max(np.max(hist_probs), np.max(poisson_probs))*1.18])
        
        # Main title
        fig.suptitle(f'Background Task Power Analysis (M={self.M}, τ={self.tau:.1f}s, α_b={self.alpha_b} mW)',
                fontsize=16.5, fontweight='bold', y=0.95)
        
        # Save
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"\n✓ Figure saved to {save_path}")
        
        plt.show()
    
    def print_summary(self, power: np.ndarray):
        """Print summary statistics"""
        total_energy = np.sum(power) * self.dt / 1000  # Joules
        avg_power = np.mean(power)
        
        all_inter_arrivals = []
        for arrivals in self.arrival_times:
            if len(arrivals) > 1:
                all_inter_arrivals.extend(np.diff(arrivals))
        
        concurrent_tasks = np.sum(self.activity_matrix, axis=0)
        
        print("\n" + "="*70)
        print("BACKGROUND TASK POWER SIMULATION - STATISTICAL SUMMARY")
        print("="*70)
        print(f"\nModel Parameters:")
        print(f"  α_b (Active Power):     {self.alpha_b} mW")
        print(f"  M (Task Count):         {self.M}")
        print(f"  τ (Wake Duration):      {self.tau} s")
        print(f"  T (Simulation Time):    {self.T} s ({self.T/3600:.2f} hours)")
        print(f"  Δt (Time Step):         {self.dt} s")
        
        print(f"\nPoisson Process Properties:")
        total_wakeups = sum(len(arrivals) for arrivals in self.arrival_times)
        print(f"  Total Wake-ups:         {total_wakeups}")
        print(f"  Mean Rate (aggregate):  {total_wakeups/self.T:.4f} events/s")
        if len(all_inter_arrivals) > 0:
            print(f"  Mean Inter-arrival:     {np.mean(all_inter_arrivals):.2f} s")
            print(f"  Theory (Exponential):   {1/(total_wakeups/self.T):.2f} s")
        
        print(f"\nConcurrent Task Statistics:")
        print(f"  Mean Active Tasks:      {np.mean(concurrent_tasks):.2f}")
        print(f"  Max Active Tasks:       {int(np.max(concurrent_tasks))}")
        
        print(f"\nPower Statistics:")
        print(f"  Mean Power:             {avg_power:.2f} mW")
        print(f"  Max Power:              {np.max(power):.2f} mW")
        print(f"  Std Dev:                {np.std(power):.2f} mW")
        print(f"  Active Time Ratio:      {100*np.sum(power>0)/len(power):.2f}%")
        
        print(f"\nEnergy Consumption:")
        print(f"  Total Energy:           {total_energy:.2f} J ({total_energy/3.6:.2f} mWh)")
        print(f"  Average Power:          {avg_power:.2f} mW")
        print("="*70)


def main():
    print("="*70)
    print("BACKGROUND TASK POWER SIMULATION")
    print("Statistical Analysis with Poisson Process Properties")
    print("="*70)
    
    # LTE RRC-based parameters
    alpha_b = 800.0      # LTE RRC_CONNECTED power (mW)
    M = 12               # Number of background services
    tau = 8.0            # LTE tail time (seconds)
    T = 3600.0           # 1 hour simulation
    dt = 0.1             # 100ms time step
    
    # Initialize simulator
    simulator = BackgroundTaskSimulator(alpha_b=alpha_b, M=M, tau=tau, T=T, dt=dt)
    
    # Generate task wake-up rates (λ between 1/600 and 1/180 per second)
    # This corresponds to wake-up intervals between 3 and 10 minutes
    np.random.seed(42)
    lambda_rates = np.random.uniform(1/600, 1/180, M)
    
    # Generate activity matrix
    simulator.generate_task_activities(lambda_rates)
    
    # Compute power
    power = simulator.compute_power()
    
    # Print summary
    simulator.print_summary(power)
    
    # Plot analysis
    save_path = r"d:\AAAStudying\2025-2026\MCM\2026_MCM-ICM_Problems\MCM_programs\background_power_analysis.png"
    simulator.plot_analysis(power, save_path)
    
    return simulator, power


if __name__ == "__main__":
    simulator, power = main()
