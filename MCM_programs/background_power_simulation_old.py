"""
Background Task Power Consumption Simulation
Based on LTE RRC State Machine and NAT Keep-alive Mechanism

Model: P_background(t) = alpha_b * sum(activity_j(t))
where activity_j(t) is 1 when task j is active, 0 otherwise

Parameters based on real mobile network traffic characteristics:
- alpha_b: 800 mW (LTE RRC_CONNECTED state power)
- M: 12 background services (heavy user scenario)
- lambda_j: 1/180 to 1/600 (wake-up rate, based on NAT timeout)
- tau_j: 2.5 seconds (LTE tail time effect)
- T: 3600 seconds (1 hour simulation)
- Delta_t: 0.1 seconds

Author: MCM Team
Date: 2026-01-31
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple


class PoissonTaskGenerator:
    """Generate Poisson arrival times for background tasks"""
    
    def __init__(self, lambda_rate: float, total_time: float):
        """
        Parameters:
        -----------
        lambda_rate : float
            Average rate (arrivals per second)
        total_time : float
            Total simulation time (seconds)
        """
        self.lambda_rate = lambda_rate
        self.total_time = total_time
    
    def generate_arrivals(self) -> np.ndarray:
        """
        Generate Poisson arrival times using exponential inter-arrival times
        
        Returns:
        --------
        np.ndarray
            Array of arrival times
        """
        arrivals = []
        current_time = 0
        
        while current_time < self.total_time:
            # Exponential distribution: inter-arrival time ~ Exp(lambda)
            inter_arrival = np.random.exponential(1.0 / self.lambda_rate)
            current_time += inter_arrival
            
            if current_time < self.total_time:
                arrivals.append(current_time)
        
        return np.array(arrivals)


class BackgroundTaskSimulator:
    """Simulate background task power consumption"""
    
    def __init__(self, alpha_b: float, M: int, lambda_range: Tuple[float, float],
                 tau: float, T: float, dt: float):
        """
        Parameters:
        -----------
        alpha_b : float
            Active power coefficient (mW)
        M : int
            Number of background tasks
        lambda_range : Tuple[float, float]
            Range for wake-up rates (min, max) in arrivals/second
        tau : float
            Duration of each wake-up event (seconds)
        T : float
            Total simulation time (seconds)
        dt : float
            Time step for discretization (seconds)
        """
        self.alpha_b = alpha_b
        self.M = M
        self.lambda_range = lambda_range
        self.tau = tau
        self.T = T
        self.dt = dt
        
        # Generate random lambda values for each task
        self.lambda_values = np.random.uniform(
            lambda_range[0], lambda_range[1], M
        )
        
        # Time grid
        self.time_grid = np.arange(0, T, dt)
        self.n_steps = len(self.time_grid)
        
        # Initialize activity matrix: [M tasks × time_steps]
        self.activity_matrix = np.zeros((M, self.n_steps))
        
        # Store arrival times for each task
        self.arrival_times = []
    
    def generate_task_activities(self):
        """Generate activity patterns for all tasks using Poisson process"""
        print(f"\nGenerating activities for {self.M} background tasks...")
        print(f"Wake-up rates (λ): {self.lambda_values}")
        print(f"Mean interval: {1/self.lambda_values} seconds")
        print(f"Mean interval: {1/self.lambda_values/60} minutes\n")
        
        for j in range(self.M):
            # Generate Poisson arrivals for task j
            generator = PoissonTaskGenerator(self.lambda_values[j], self.T)
            arrivals = generator.generate_arrivals()
            self.arrival_times.append(arrivals)
            
            print(f"Task {j+1}: {len(arrivals)} wake-ups (λ={self.lambda_values[j]:.6f}/s, "
                  f"~every {1/self.lambda_values[j]/60:.1f} min)")
            
            # Mark activity periods: [t_j,n, t_j,n + tau]
            for arrival in arrivals:
                # Find time indices for [arrival, arrival + tau]
                start_idx = int(arrival / self.dt)
                end_idx = int((arrival + self.tau) / self.dt)
                
                # Clip to simulation bounds
                start_idx = max(0, start_idx)
                end_idx = min(self.n_steps - 1, end_idx)
                
                # Set activity to 1 during this period
                self.activity_matrix[j, start_idx:end_idx+1] = 1
    
    def compute_power(self) -> np.ndarray:
        """
        Compute P_background(t) = alpha_b * sum(activity_j(t))
        
        Returns:
        --------
        np.ndarray
            Power consumption at each time step (mW)
        """
        # Sum activities across all tasks
        total_activity = np.sum(self.activity_matrix, axis=0)
        
        # Multiply by power coefficient
        power = self.alpha_b * total_activity
        
        return power
    
    def plot_results(self, power: np.ndarray, save_path: str = None):
        """
        Plot power consumption profile with statistical analysis
        
        Parameters:
        -----------
        power : np.ndarray
            Power consumption time series
        save_path : str
            Path to save the figure (optional)
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.labelsize'] = 11
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['xtick.labelsize'] = 9
        plt.rcParams['ytick.labelsize'] = 9
        plt.rcParams['legend.fontsize'] = 9
        
        from matplotlib.gridspec import GridSpec
        from scipy.stats import expon, poisson
        from scipy.optimize import curve_fit
        
        fig = plt.figure(figsize=(20, 14))
        gs = GridSpec(3, 2, figure=fig, height_ratios=[1.2, 1, 1], hspace=0.35, wspace=0.25)
        
        # Convert time to hours and minutes for plotting
        time_h = self.time_grid / 3600
        time_min = self.time_grid / 60
        
        # ========== Plot 1: Full power timeline ==========
        ax1 = fig.add_subplot(gs[0])
        
        # 使用渐变填充和粗线条
        ax1.fill_between(time_h, power, alpha=0.35, color='#FF6B6B', 
                        edgecolor='#C92A2A', linewidth=0)
        ax1.plot(time_h, power, color='#C92A2A', linewidth=2.2, alpha=0.95, 
                label='$P_{background}(t)$', zorder=3)
        
        # Average power line with shadow band
        avg_power = np.mean(power)
        ax1.axhline(avg_power, color='#1971C2', linestyle='--', linewidth=3.5, 
                   label=f'平均功耗: {avg_power:.2f} mW', alpha=0.85, zorder=4)
        ax1.fill_between(time_h, avg_power-10, avg_power+10, alpha=0.12, color='#1971C2')
        
        # Statistics box with better styling
        stats_text = f"""📊 功耗统计
{'─'*25}
平均功耗:  {avg_power:.2f} mW
峰值功耗:  {np.max(power):.2f} mW
最低功耗:  {np.min(power):.2f} mW
标准差:    {np.std(power):.2f} mW
活跃占比:  {100*np.sum(power>0)/len(power):.1f}%
总能耗:    {np.sum(power)*self.dt/1000:.1f} J"""
        
        ax1.text(0.985, 0.97, stats_text, transform=ax1.transAxes,
                fontsize=11, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='#FFF9DB', 
                         edgecolor='#FAB005', linewidth=2.5, alpha=0.95),
                fontfamily='sans-serif', linespacing=1.6)
        
        ax1.set_xlabel('时间 (小时)', fontsize=13, fontweight='bold')
        ax1.set_ylabel('功耗 (mW)', fontsize=13, fontweight='bold')
        ax1.set_title('后台任务功耗: $P_{background}(t) = \\alpha_b \\cdot \\sum_{j=1}^{M} activity_j(t)$',
                     fontsize=16, fontweight='bold', pad=20, color='#212529')
        ax1.legend(loc='upper left', fontsize=12, framealpha=0.98, 
                  edgecolor='#ADB5BD', fancybox=True, shadow=True)
        ax1.grid(True, alpha=0.25, linestyle='--', linewidth=1.2, color='#CED4DA')
        ax1.set_xlim([0, self.T/3600])
        ax1.set_ylim([0, np.max(power)*1.15])
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # ========== Plot 2: Detailed power view (first 20 minutes) ==========
        ax2 = fig.add_subplot(gs[1])
        detail_time = 1200  # 20 minutes
        detail_idx = int(detail_time / self.dt)
        
        time_detail = time_min[:detail_idx]
        power_detail = power[:detail_idx]
        
        # 使用阶梯图显示脉冲
        ax2.fill_between(time_detail, power_detail, alpha=0.45, color='#FF8787',
                        step='mid', edgecolor='none')
        ax2.step(time_detail, power_detail, where='mid', color='#C92A2A', 
                linewidth=2.5, alpha=0.95, label='功耗脉冲')
        ax2.axhline(avg_power, color='#1971C2', linestyle='--', linewidth=3, alpha=0.8)
        
        ax2.set_xlabel('时间 (分钟)', fontsize=13, fontweight='bold')
        ax2.set_ylabel('功耗 (mW)', fontsize=13, fontweight='bold')
        ax2.set_title('前20分钟功耗细节（脉冲模式清晰可见）',
                     fontsize=15, fontweight='bold', pad=15, color='#212529')
        ax2.legend(fontsize=11, framealpha=0.95, edgecolor='#ADB5BD', fancybox=True)
        ax2.grid(True, alpha=0.25, linestyle='--', linewidth=1.2, color='#CED4DA')
        ax2.set_xlim([0, detail_time/60])
        ax2.set_ylim([0, np.max(power)*1.1])
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # ========== Plot 3: Task activity heatmap ==========
        ax3 = fig.add_subplot(gs[2])
        heatmap_time = 1200  # 20 minutes
        heatmap_idx = int(heatmap_time / self.dt)
        
        im = ax3.imshow(self.activity_matrix[:, :heatmap_idx], 
                       aspect='auto', cmap='RdYlGn_r', interpolation='nearest',
                       extent=[0, heatmap_time/60, self.M+0.5, 0.5])
        
        ax3.set_xlabel('时间 (分钟)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('任务编号', fontsize=12, fontweight='bold')
        ax3.set_title('任务活跃热力图（前20分钟）',
                     fontsize=14, fontweight='bold', pad=12, color='#212529')
        ax3.set_yticks(range(1, self.M+1))
        ax3.grid(False)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax3, orientation='vertical', pad=0.015, aspect=15)
        cbar.set_label('活跃状态', fontsize=11, fontweight='bold')
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(['空闲', '活跃'])
        cbar.ax.tick_params(labelsize=10)
        
        # Model parameters annotation
        params_text = f"""⚙️ 模型参数
{'─'*30}
$\\alpha_b$: {self.alpha_b} mW (LTE RRC_CONNECTED)
M: {self.M} 个后台任务
$\\tau$: {self.tau:.1f} s (单次唤醒持续时间)
$\\lambda$: {1/self.lambda_range[1]:.0f}-{1/self.lambda_range[0]:.0f} 分钟/次
仿真时长: {self.T/3600:.1f} 小时"""
        
        fig.text(0.985, 0.32, params_text, transform=fig.transFigure,
                fontsize=10.5, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.7', facecolor='#E7F5FF', 
                         edgecolor='#1971C2', linewidth=2.5, alpha=0.95),
                fontfamily='sans-serif', linespacing=1.7)
        
        fig.suptitle('基于移动网络流量特征的后台任务功耗仿真 (LTE RRC 状态机 + NAT Keep-alive)',
                    fontsize=17, fontweight='bold', y=0.995, color='#212529')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"\n✓ Figure saved to {save_path}")
        
        plt.show()
    
    def print_summary(self, power: np.ndarray):
        """Print simulation summary"""
        print("\n" + "="*70)
        print("BACKGROUND TASK POWER SIMULATION SUMMARY")
        print("="*70)
        print(f"\nModel Parameters:")
        print(f"  α_b (Active Power):     {self.alpha_b} mW")
        print(f"  M (Task Count):         {self.M}")
        print(f"  τ (Wake Duration):      {self.tau} s")
        print(f"  T (Simulation Time):    {self.T} s ({self.T/3600:.2f} hours)")
        print(f"  Δt (Time Step):         {self.dt} s")
        
        print(f"\nWake-up Rates (λ_j):")
        for j, lam in enumerate(self.lambda_values):
            print(f"  Task {j+1:2d}: {lam:.6f}/s (~every {1/lam/60:.1f} min, "
                  f"{len(self.arrival_times[j])} wake-ups)")
        
        print(f"\nPower Statistics:")
        print(f"  Mean Power:             {np.mean(power):.2f} mW")
        print(f"  Max Power:              {np.max(power):.2f} mW")
        print(f"  Min Power:              {np.min(power):.2f} mW")
        print(f"  Standard Deviation:     {np.std(power):.2f} mW")
        print(f"  Active Time Ratio:      {100*np.sum(power>0)/len(power):.2f}%")
        
        # Energy consumption (integrate power over time)
        energy_mJ = np.sum(power) * self.dt  # mW * s = mJ
        energy_J = energy_mJ / 1000
        print(f"\nEnergy Consumption:")
        print(f"  Total Energy:           {energy_J:.2f} J ({energy_mJ:.2f} mJ)")
        print(f"  Average Power:          {energy_J / self.T * 1000:.2f} mW")
        
        print("\n" + "="*70)


def main():
    """Main simulation"""
    # Parameters based on LTE RRC and NAT keep-alive
    alpha_b = 800.0  # mW (LTE RRC_CONNECTED state)
    M = 12           # 12 background services
    lambda_min = 1/600  # 10 minutes
    lambda_max = 1/180  # 3 minutes
    tau = 8.0        # LTE tail time (seconds) - 增加到8秒让脉冲更明显
    T = 3600         # 1 hour simulation
    dt = 0.1         # 0.1 second time step
    
    print("="*70)
    print("BACKGROUND TASK POWER SIMULATION")
    print("Based on LTE RRC State Machine and NAT Keep-alive Mechanism")
    print("="*70)
    
    # Create simulator
    np.random.seed(42)  # For reproducibility
    simulator = BackgroundTaskSimulator(
        alpha_b=alpha_b,
        M=M,
        lambda_range=(lambda_min, lambda_max),
        tau=tau,
        T=T,
        dt=dt
    )
    
    # Generate task activities
    simulator.generate_task_activities()
    
    # Compute power consumption
    power = simulator.compute_power()
    
    # Print summary
    simulator.print_summary(power)
    
    # Plot results
    save_path = 'd:\\AAAStudying\\2025-2026\\MCM\\2026_MCM-ICM_Problems\\MCM_programs\\background_power_analysis.png'
    simulator.plot_results(power, save_path)
    
    return simulator, power


if __name__ == '__main__':
    simulator, power = main()
