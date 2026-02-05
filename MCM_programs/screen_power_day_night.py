"""
Screen Power Model: Day/Night Separation with Energy Integration
Generates separate visualizations for daytime and nighttime scenarios
with dual-axis plots: instantaneous power (left) and cumulative energy (right)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import lognorm, expon
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 100


class DayNightScreenPowerModel:
    """
    Separate screen power models for daytime and nighttime
    """
    
    def __init__(self):
        """Initialize physical constants"""
        # Physical constants for 6-inch smartphone
        self.S = 0.01  # m² (100 cm²)
        self.alpha_s = 0.4  # W/(m²·nit)
        self.B0 = 10.0  # nits (base brightness)
        
        # LogNormal parameters for ON duration
        self.mean_duration = 5.0
        self.std_duration = self.mean_duration * 0.5
        var = self.std_duration ** 2
        self.mu_ln = np.log(self.mean_duration ** 2 / np.sqrt(var + self.mean_duration ** 2))
        self.sigma_ln = np.sqrt(np.log(1 + var / self.mean_duration ** 2))
    
    def simulate_period(self, scenario='day', total_minutes=480, fixed_on_duration=5.0):
        """
        Simulate a specific time period (day or night)
        
        Parameters:
        -----------
        scenario : str
            'day' or 'night'
        total_minutes : float
            Duration in minutes
        fixed_on_duration : float
            Fixed screen ON duration per session (minutes)
        
        Returns:
        --------
        events : list
            List of (start_time, end_time, brightness) tuples
        """
        if scenario == 'day':
            lambda_rate = 0.08
            mean_brightness = 200.0
            std_brightness = 80.0
            min_brightness = 10.0
            max_brightness = 500.0
            scenario_name = "Daytime (6:00-22:00)"
        else:  # night
            lambda_rate = 0.02
            mean_brightness = 10.0
            std_brightness = 5.0
            min_brightness = 10.0
            max_brightness = 100.0
            scenario_name = "Nighttime (22:00-6:00)"
        
        events = []
        current_time = 0.0
        event_count = 0
        
        print(f"\n{'='*80}")
        print(f"SIMULATING {scenario_name.upper()}")
        print(f"{'='*80}")
        print(f"Parameters:")
        print(f"  Poisson Rate (λ):      {lambda_rate:.4f} events/min")
        print(f"  Mean OFF Interval:     {1/lambda_rate:.2f} minutes")
        print(f"  Mean Brightness:       {mean_brightness:.0f} nits")
        print(f"  Duration:              {total_minutes:.0f} minutes")
        print(f"\n{'='*80}")
        print(f"Event Sequence:")
        print(f"{'='*80}\n")
        
        while current_time < total_minutes:
            # Sample OFF interval
            delta_t_off = expon.rvs(scale=1/lambda_rate)
            current_time += delta_t_off
            
            if current_time >= total_minutes:
                break
            
            # Use FIXED ON duration (not random LogNormal)
            T_on = fixed_on_duration
            
            # Sample brightness
            L = np.random.normal(mean_brightness, std_brightness)
            L = np.clip(L, min_brightness, max_brightness)
            
            # Record event
            start_time = current_time
            end_time = min(current_time + T_on, total_minutes)
            events.append((start_time, end_time, L))
            
            event_count += 1
            if event_count <= 5 or event_count % 10 == 0:
                print(f"Event {event_count:3d}: t={start_time:7.2f}-{end_time:7.2f} min, "
                      f"duration={end_time-start_time:5.2f} min, brightness={L:6.1f} nits")
            
            current_time = end_time
        
        print(f"\nTotal Events: {len(events)}")
        print(f"Total ON Time: {sum(e[1]-e[0] for e in events):.2f} minutes")
        
        return events
    
    def get_power_at(self, t, events):
        """Get instantaneous power at time t"""
        for start_time, end_time, brightness in events:
            if start_time <= t < end_time:
                return self.alpha_s * self.S * brightness
        return 0.0
    
    def generate_timeseries(self, events, total_minutes, dt=0.01):
        """
        Generate high-resolution time series and cumulative energy
        
        Parameters:
        -----------
        events : list
            Event list from simulation
        total_minutes : float
            Total duration
        dt : float
            Time step (minutes)
        
        Returns:
        --------
        t_array : ndarray
            Time points (minutes)
        power_array : ndarray
            Instantaneous power (W)
        energy_array : ndarray
            Cumulative energy (J)
        """
        t_array = np.arange(0, total_minutes, dt)
        power_array = np.array([self.get_power_at(t, events) for t in t_array])
        
        # Calculate cumulative energy
        # Energy = integral of power dt
        # dt is in minutes, power is in W
        # Energy in Joules = Power(W) * time(seconds) = Power * dt(min) * 60(s/min)
        energy_array = np.zeros_like(power_array)
        for i in range(1, len(power_array)):
            dt_seconds = dt * 60  # Convert minutes to seconds
            energy_array[i] = energy_array[i-1] + power_array[i] * dt_seconds
        
        return t_array, power_array, energy_array
    
    def visualize_with_energy(self, t_array, power_array, energy_array, 
                             scenario='day', save_name='output.png'):
        """
        Create dual-axis visualization: Power (left) and Cumulative Energy (right)
        """
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        # Left axis: Instantaneous Power
        color1 = '#1F77B4'  # Professional blue
        ax1.set_xlabel('Time (minutes)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Instantaneous Power (mW)', fontsize=12, fontweight='bold', color=color1)
        ax1.bar(t_array, power_array * 1000, width=0.5, alpha=0.7, 
               color=color1, edgecolor='#0D47A1', linewidth=0.5, label='Power')
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.8)
        # Align left axis to start at 0
        ax1.set_ylim(bottom=0)
        
        # Right axis: Cumulative Energy
        ax2 = ax1.twinx()
        color2 = '#2A9D8F'  # Teal/Green
        ax2.set_ylabel('Cumulative Energy (kJ)', fontsize=12, fontweight='bold', color=color2)
        ax2.plot(t_array, energy_array / 1000.0, color=color2, linewidth=2.5, 
                label='Cumulative Energy', zorder=5)
        ax2.fill_between(t_array, 0, energy_array / 1000.0, alpha=0.2, color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)
        # Align right axis to start at 0
        ax2.set_ylim(bottom=0)
        
        # Title
        if scenario == 'day':
            title = "Daytime Screen Power Model (6:00-22:00)\nInstantaneous Power & Cumulative Energy Integration"
        else:
            title = "Nighttime Screen Power Model (22:00-6:00)\nInstantaneous Power & Cumulative Energy Integration"
        
        fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
        
        # Add statistics
        total_time = t_array[-1]
        total_energy_kj = energy_array[-1] / 1000.0
        total_energy_mah = total_energy_kj * 1000 / 3.7  # Convert to mAh at 3.7V
        avg_power = np.mean(power_array[power_array > 0])
        max_power = np.max(power_array)
        num_events = len([1 for p in power_array if p > 0])
        
        stats_text = (f"Duration: {total_time:.1f} min\n"
                     f"Total Energy: {total_energy_kj:.2f} kJ = {total_energy_kj*0.277:.3f} Wh = {total_energy_mah:.1f} mAh\n"
                     f"Avg Power (ON): {avg_power*1000:.1f} mW\n"
                     f"Max Power: {max_power*1000:.1f} mW")
        
        # Place statistics box outside on the right side (upper position)
        ax1.text(1.05, 0.98, stats_text, transform=ax1.transAxes,
                fontsize=9, verticalalignment='top', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Legends - placed entirely outside the plot area on the right (lower position)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', 
                  bbox_to_anchor=(1.15, 0.62), fontsize=9, 
                  frameon=True, fancybox=True, shadow=True)
        
        fig.subplots_adjust(right=0.78)  # Leave space for legend on the right
        # Save with extra right margin for legend
        plt.savefig(save_name, dpi=300, bbox_inches='tight', pad_inches=0.35, facecolor='white')
        print(f"\n✓ Saved: {save_name}")
        plt.close()


def main():
    """Main execution"""
    print("\n" + "="*80)
    print("DAYTIME & NIGHTTIME SCREEN POWER ANALYSIS")
    print("Dual-Axis Visualization: Power + Cumulative Energy")
    print("="*80)
    
    model = DayNightScreenPowerModel()
    
    # ========================================================================
    # DAYTIME SIMULATION
    # ========================================================================
    print("\n" + "#"*80)
    print("# DAYTIME SCENARIO")
    print("#"*80)
    
    day_events = model.simulate_period(scenario='day', total_minutes=480, fixed_on_duration=5.0)
    day_t, day_power, day_energy = model.generate_timeseries(day_events, 480)
    
    print(f"\n{'='*80}")
    print("Daytime Energy Statistics:")
    print(f"{'='*80}")
    print(f"  Total Duration:        {day_t[-1]:.2f} minutes")
    print(f"  Max Power:             {np.max(day_power)*1000:.2f} mW")
    print(f"  Average Power (ON):    {np.mean(day_power[day_power>0])*1000:.2f} mW")
    print(f"  Total Energy:          {day_energy[-1]/1000:.4f} kJ = {day_energy[-1]/1000*0.277:.4f} Wh")
    print(f"                       = {day_energy[-1]/1000/3.7*1000:.2f} mAh (at 3.7V)")
    
    model.visualize_with_energy(day_t, day_power, day_energy, 
                               scenario='day', save_name='01_daytime_power_energy.png')
    
    # ========================================================================
    # NIGHTTIME SIMULATION
    # ========================================================================
    print("\n" + "#"*80)
    print("# NIGHTTIME SCENARIO")
    print("#"*80)
    
    night_events = model.simulate_period(scenario='night', total_minutes=480, fixed_on_duration=5.0)
    night_t, night_power, night_energy = model.generate_timeseries(night_events, 480)
    
    print(f"\n{'='*80}")
    print("Nighttime Energy Statistics:")
    print(f"{'='*80}")
    print(f"  Total Duration:        {night_t[-1]:.2f} minutes")
    print(f"  Max Power:             {np.max(night_power)*1000:.2f} mW")
    print(f"  Average Power (ON):    {np.mean(night_power[night_power>0])*1000:.2f} mW")
    print(f"  Total Energy:          {night_energy[-1]/1000:.4f} kJ = {night_energy[-1]/1000*0.277:.4f} Wh")
    print(f"                       = {night_energy[-1]/1000/3.7*1000:.2f} mAh (at 3.7V)")
    
    model.visualize_with_energy(night_t, night_power, night_energy,
                               scenario='night', save_name='02_nighttime_power_energy.png')
    
    # ========================================================================
    # COMPARISON
    # ========================================================================
    print(f"\n{'='*80}")
    print("COMPARISON: DAY vs NIGHT")
    print(f"{'='*80}")
    
    day_total_energy = day_energy[-1]
    night_total_energy = night_energy[-1]
    
    print(f"\nDaytime vs Nighttime Energy Consumption:")
    print(f"  Daytime:      {day_total_energy/1000:.4f} kJ ({day_total_energy/1000*0.277:.4f} Wh)")
    print(f"  Nighttime:    {night_total_energy/1000:.4f} kJ ({night_total_energy/1000*0.277:.4f} Wh)")
    print(f"  Ratio (Day/Night): {day_total_energy/night_total_energy:.2f}x")
    
    print(f"\nDaytime vs Nighttime Average Power:")
    day_avg = np.mean(day_power[day_power > 0])
    night_avg = np.mean(night_power[night_power > 0])
    print(f"  Daytime:      {day_avg*1000:.2f} mW")
    print(f"  Nighttime:    {night_avg*1000:.2f} mW")
    print(f"  Ratio (Day/Night): {day_avg/night_avg:.2f}x")
    
    print(f"\n{'='*80}")
    print("✓ ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"\nGenerated files:")
    print(f"  • 01_daytime_power_energy.png")
    print(f"  • 02_nighttime_power_energy.png")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
