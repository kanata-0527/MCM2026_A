"""
Stochastic Screen Power Model Implementation
Mathematical Framework: P_screen(t) = α_s × S × B(t) × L(t)

Components:
  - B(t): Gating function (ON/OFF logic) - Poisson process
  - L(t): Brightness model - Piecewise constant function
  
Author: Physics-Informed Battery Consumption Modeling Team
Date: January 31, 2026
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import lognorm, expon
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 100


class ScreenPowerModel:
    """
    Stochastic Screen Power Model with Day/Night Cycle
    
    Mathematical Definition:
        P_screen(t) = α_s × S × B(t) × L(t)
    
    Where:
        α_s = power density coefficient (W/m²/nit)
        S = 0.0089 m² (6-inch phone: 13.9cm × 6.4cm = 89 cm²)
        B(t) = {0, 1} - binary gating function (screen ON/OFF)
        L(t) = brightness in nits (cd/m²), base ~10 nits
    
    Stochastic Components:
        1. B(t) - Poisson Process (Day/Night dependent):
           - OFF intervals: Δt_off ~ Exp(λ_day) or Exp(λ_night)
           - ON intervals: T_on ~ LogNormal(μ, σ)
        
        2. L(t) - Brightness in nits (Day/Night dependent):
           - Daytime (6:00-22:00): L ~ N(μ_day, σ_day), centered ~150 nits
           - Nighttime (22:00-6:00): L ~ N(μ_night, σ_night), centered ~10 nits
    """
    
    def __init__(self, 
                 lambda_day=0.08, lambda_night=0.02,
                 mean_duration=5.0, 
                 mean_brightness_day=150.0, mean_brightness_night=10.0):
        """
        Initialize Screen Power Model with Day/Night Parameters
        
        Parameters:
        -----------
        lambda_day : float
            Poisson arrival rate during daytime (6:00-22:00)
            Default: 0.08 (one unlock every ~12.5 minutes)
        
        lambda_night : float
            Poisson arrival rate during nighttime (22:00-6:00)
            Default: 0.02 (one unlock every ~50 minutes)
        
        mean_duration : float
            Mean duration of screen ON sessions (minutes)
            Default: 5.0 minutes
        
        mean_brightness_day : float
            Mean brightness during daytime (nits, cd/m²)
            Default: 150 nits (typical outdoor/bright indoor)
        
        mean_brightness_night : float
            Mean brightness during nighttime (nits, cd/m²)
            Default: 10 nits (minimum comfortable brightness)
        """
        # Physical constants for 6-inch smartphone
        # Screen area: 13.9cm × 6.4cm = 89 cm² = 0.0089 m²
        self.S = 0.0089  # m²
        
        # Power density coefficient
        # Typical OLED: ~0.5 W/m²/nit (varies by technology and content)
        # LCD backlight: ~0.3-0.4 W/m²/nit
        # We use 0.4 W/m²/nit as a reasonable estimate
        self.alpha_s = 0.4  # W/(m²·nit)
        
        # Base brightness (minimum displayable)
        self.B0 = 10.0  # nits (cd/m²)
        
        # Day/Night parameters
        self.lambda_day = lambda_day
        self.lambda_night = lambda_night
        
        # Time boundaries (in minutes from midnight)
        self.day_start = 6 * 60    # 6:00 AM = 360 minutes
        self.night_start = 22 * 60  # 10:00 PM = 1320 minutes
        # Time boundaries (in minutes from midnight)
        self.day_start = 6 * 60    # 6:00 AM = 360 minutes
        self.night_start = 22 * 60  # 10:00 PM = 1320 minutes
        
        # LogNormal parameters for ON duration
        self.mean_duration = mean_duration
        self.std_duration = mean_duration * 0.5  # 50% coefficient of variation
        
        # Calculate LogNormal parameters (μ, σ)
        var = self.std_duration ** 2
        mu_ln = np.log(self.mean_duration ** 2 / np.sqrt(var + self.mean_duration ** 2))
        sigma_ln = np.sqrt(np.log(1 + var / self.mean_duration ** 2))
        
        self.mu_ln = mu_ln
        self.sigma_ln = sigma_ln
        
        # Brightness distribution parameters (Day/Night)
        self.mean_brightness_day = mean_brightness_day      # 150 nits (daytime)
        self.std_brightness_day = 40.0                      # Higher variance during day
        
        self.mean_brightness_night = mean_brightness_night  # 10 nits (nighttime)
        self.std_brightness_night = 3.0                     # Lower variance at night
        
        # Minimum brightness constraint
        self.min_brightness = self.B0  # 10 nits
        self.max_brightness = 500.0     # 500 nits (typical max for phones)
        # Simulation state
        self.events = []  # List of (start_time, end_time, brightness) tuples
    
    def _is_daytime(self, t_minutes):
        """
        Check if time t is during daytime
        
        Parameters:
        -----------
        t_minutes : float
            Time in minutes from start of simulation (assume start at midnight)
        
        Returns:
        --------
        bool : True if daytime (6:00-22:00), False if nighttime
        """
        # Convert to time-of-day (modulo 24 hours)
        time_of_day = t_minutes % (24 * 60)
        return self.day_start <= time_of_day < self.night_start
    
    def _get_lambda(self, t_minutes):
        """Get Poisson rate based on time of day"""
        return self.lambda_day if self._is_daytime(t_minutes) else self.lambda_night
    
    def _sample_brightness(self, t_minutes):
        """Sample brightness based on time of day"""
        if self._is_daytime(t_minutes):
            L = np.random.normal(self.mean_brightness_day, self.std_brightness_day)
        else:
            L = np.random.normal(self.mean_brightness_night, self.std_brightness_night)
        # Clip to valid range
        return np.clip(L, self.min_brightness, self.max_brightness)
    
    def simulate_timeline(self, total_time_minutes):
        """
        Generate complete time-series of screen power consumption with Day/Night cycle
        
        Algorithm:
        ----------
        1. Initialize t = 0 (start at midnight)
        2. While t < T_max:
            a. Determine λ based on time of day
            b. Sample OFF interval: Δt_off ~ Exp(λ_day) or Exp(λ_night)
            c. Advance time: t = t + Δt_off
            d. Sample ON duration: T_on ~ LogNormal(μ, σ)
            e. Sample brightness: L ~ N(μ_day, σ_day) or N(μ_night, σ_night)
            f. Record event: (t_start, t_end, L)
            g. Advance time: t = t + T_on
        3. Return time array and power array
        
        Parameters:
        -----------
        total_time_minutes : float
            Total simulation duration (minutes)
        
        Returns:
        --------
        t_array : ndarray
            Time points (minutes)
        power_array : ndarray
            Power consumption at each time point (W)
        events : list
            List of (start_time, end_time, brightness_nits) tuples
        """
        self.events = []
        current_time = 0.0
        
        print(f"\n{'='*80}")
        print(f"SCREEN POWER MODEL SIMULATION (Day/Night Cycle)")
        print(f"{'='*80}")
        print(f"\nPhysical Parameters:")
        print(f"  Screen Area (S):           {self.S*10000:.1f} cm² = {self.S:.4f} m²")
        print(f"  Power Density (α_s):       {self.alpha_s:.2f} W/(m²·nit)")
        print(f"  Base Brightness (B0):      {self.B0:.0f} nits (cd/m²)")
        print(f"\nStochastic Parameters:")
        print(f"  Daytime (6:00-22:00):")
        print(f"    - Poisson Rate (λ_day):  {self.lambda_day:.4f} events/min")
        print(f"    - Mean OFF Interval:     {1/self.lambda_day:.2f} minutes")
        print(f"    - Mean Brightness:       {self.mean_brightness_day:.0f} nits")
        print(f"  Nighttime (22:00-6:00):")
        print(f"    - Poisson Rate (λ_night):{self.lambda_night:.4f} events/min")
        print(f"    - Mean OFF Interval:     {1/self.lambda_night:.2f} minutes")
        print(f"    - Mean Brightness:       {self.mean_brightness_night:.0f} nits")
        print(f"  Mean ON Duration:          {self.mean_duration:.2f} minutes")
        print(f"  Total Simulation Time:     {total_time_minutes:.0f} minutes ({total_time_minutes/60:.1f} hours)")
        
        print(f"\n{'='*80}")
        print(f"GENERATING EVENT SEQUENCE...")
        print(f"{'='*80}\n")
        
        event_count = 0
        
        while current_time < total_time_minutes:
            # Step 1: Determine current λ based on time of day
            current_lambda = self._get_lambda(current_time)
            
            # Step 2: Sample OFF interval (Exponential distribution)
            delta_t_off = expon.rvs(scale=1/current_lambda)
            current_time += delta_t_off
            
            if current_time >= total_time_minutes:
                break
            
            # Step 3: Sample ON duration (LogNormal distribution)
            T_on = lognorm.rvs(s=self.sigma_ln, scale=np.exp(self.mu_ln))
            
            # Step 4: Sample brightness based on time of day (Normal distribution, clipped)
            L = self._sample_brightness(current_time)
            
            # Step 5: Record event
            start_time = current_time
            end_time = min(current_time + T_on, total_time_minutes)
            
            self.events.append((start_time, end_time, L))
            
            event_count += 1
            time_of_day_str = "DAY  " if self._is_daytime(start_time) else "NIGHT"
            
            if event_count <= 5 or event_count % 10 == 0:
                print(f"Event {event_count:3d} [{time_of_day_str}]: "
                      f"t_start={start_time:7.2f} min, "
                      f"t_end={end_time:7.2f} min, "
                      f"duration={end_time-start_time:5.2f} min, "
                      f"brightness={L:6.1f} nits")
            
            # Step 6: Advance time
            current_time = end_time
        
        print(f"\n{'='*80}")
        print(f"SIMULATION COMPLETE")
        print(f"{'='*80}")
        print(f"  Total Events Generated: {len(self.events)}")
        
        # Calculate day/night statistics
        day_events = [e for e in self.events if self._is_daytime(e[0])]
        night_events = [e for e in self.events if not self._is_daytime(e[0])]
        
        total_on_time = sum(e[1]-e[0] for e in self.events)
        day_on_time = sum(e[1]-e[0] for e in day_events)
        night_on_time = sum(e[1]-e[0] for e in night_events)
        
        print(f"  Daytime Events:         {len(day_events)} (ON time: {day_on_time:.2f} min)")
        print(f"  Nighttime Events:       {len(night_events)} (ON time: {night_on_time:.2f} min)")
        print(f"  Total ON Time:          {total_on_time:.2f} minutes")
        print(f"  Total OFF Time:         {total_time_minutes - total_on_time:.2f} minutes")
        print(f"  Screen Utilization:     {total_on_time/total_time_minutes*100:.2f}%")
        
        # Calculate average brightness
        avg_brightness_day = np.mean([e[2] for e in day_events]) if day_events else 0
        avg_brightness_night = np.mean([e[2] for e in night_events]) if night_events else 0
        
        print(f"  Avg Brightness (Day):   {avg_brightness_day:.1f} nits")
        print(f"  Avg Brightness (Night): {avg_brightness_night:.1f} nits")
        
        # Create high-resolution time array
        dt = 0.01  # 0.01 minute = 0.6 second resolution
        t_array = np.arange(0, total_time_minutes, dt)
        power_array = np.array([self.get_power_at(t) for t in t_array])
        
        return t_array, power_array, self.events
    
    def get_power_at(self, t):
        """
        Calculate instantaneous power consumption at time t
        
        Mathematical Formula:
            P_screen(t) = α_s × S × B(t) × L(t)
        
        Where:
            α_s = 0.4 W/(m²·nit)
            S = 0.0089 m²
            B(t) = 1 if screen is ON at time t, else 0
            L(t) = brightness level at time t (nits)
        
        Parameters:
        -----------
        t : float
            Time point (minutes)
        
        Returns:
        --------
        power : float
            Instantaneous power (W)
        """
        # Check if t falls within any event
        for start_time, end_time, brightness in self.events:
            if start_time <= t < end_time:
                # Screen is ON: B(t) = 1, L(t) = brightness (nits)
                # P = α_s × S × L (W)
                return self.alpha_s * self.S * brightness
        
        # Screen is OFF: B(t) = 0
        return 0.0
    
    def visualize(self, t_array, power_array, events):
        """
        Create time-domain visualization of screen power consumption
        
        Visual Style: Digital pulse train with variable heights
        
        Features:
        ---------
        - X-axis: Time (minutes)
        - Y-axis: Power (mW)
        - Annotation: One session showing T_on and L(t)
        - Color coding: Different brightness levels
        """
        print(f"\n{'='*80}")
        print(f"CREATING VISUALIZATION...")
        print(f"{'='*80}\n")
        
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Plot power time series
        ax.plot(t_array, power_array * 1000, linewidth=1.5, color='#2E86AB', alpha=0.9)  # Convert W to mW
        ax.fill_between(t_array, 0, power_array * 1000, alpha=0.3, color='#2E86AB')
        
        # Annotate one representative session (find a session in the middle)
        mid_time = t_array[-1] / 2
        annotated = False
        
        for i, (start, end, brightness) in enumerate(events):
            if not annotated and start > mid_time and (end - start) > 2.0:
                # This is our annotation candidate
                duration = end - start
                power_level = self.alpha_s * self.S * brightness * 1000  # Convert to mW
                
                # Draw annotation arrows
                # T_on arrow (horizontal)
                ax.annotate('', xy=(end, power_level * 1.2), xytext=(start, power_level * 1.2),
                           arrowprops=dict(arrowstyle='<->', color='red', lw=2))
                ax.text((start + end) / 2, power_level * 1.3, 
                       f'$T_{{on}}$ = {duration:.2f} min',
                       ha='center', fontsize=12, fontweight='bold', color='red')
                
                # L(t) arrow (vertical)
                ax.annotate('', xy=(start - 0.5, power_level), xytext=(start - 0.5, 0),
                           arrowprops=dict(arrowstyle='<->', color='green', lw=2))
                ax.text(start - 1.5, power_level / 2,
                       f'$L(t)$ = {brightness:.1f} nits\n$P$ = {power_level:.1f} mW',
                       ha='right', va='center', fontsize=11, fontweight='bold', color='green',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
                
                # Mark session boundaries
                ax.axvline(x=start, color='red', linestyle='--', alpha=0.5, linewidth=1)
                ax.axvline(x=end, color='red', linestyle='--', alpha=0.5, linewidth=1)
                
                annotated = True
        
        # Styling
        ax.set_xlabel('Time (minutes)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Power Consumption (mW)', fontsize=13, fontweight='bold')
        ax.set_title('Stochastic Screen Power Model: $P_{screen}(t) = \\alpha_s \\cdot S \\cdot B(t) \\cdot L(t)$\n(Day/Night Cycle with Brightness in nits)',
                    fontsize=14, fontweight='bold', pad=15)
        
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        ax.set_ylim(bottom=-50)
        
        # Get total time from array
        t_total = t_array[-1]
        
        # Add day/night shading
        for hour in range(0, int(t_total/60) + 1):
            start_min = hour * 60
            if not self._is_daytime(start_min):
                # Night shading (22:00-6:00)
                night_start = max(0, start_min)
                night_end = min(t_total, start_min + 8*60)  # 8 hours of night
                ax.axvspan(night_start, night_end, alpha=0.1, color='navy', zorder=0)
        
        # Add statistics box
        on_time = sum(e[1] - e[0] for e in events)
        t_total = t_array[-1]
        avg_power = np.mean(power_array) * 1000  # Convert to mW
        max_power = np.max(power_array) * 1000
        
        stats_text = f"Statistics:\n"
        stats_text += f"Events: {len(events)}\n"
        stats_text += f"ON Time: {on_time:.1f} min ({on_time/t_total*100:.1f}%)\n"
        stats_text += f"Avg Power: {avg_power:.1f} mW\n"
        stats_text += f"Max Power: {max_power:.1f} mW"
        
        ax.text(0.02, 0.97, stats_text,
               transform=ax.transAxes, fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('screen_power_timeline.png', dpi=300, bbox_inches='tight', facecolor='white')
        print("✓ Saved: screen_power_timeline.png")
        plt.close()
        
        # Create a zoomed-in view
        self._create_zoomed_view(t_array, power_array, events)
    
    def _create_zoomed_view(self, t_array, power_array, events):
        """Create a zoomed-in view showing detailed pulse structure"""
        # Find a representative 30-minute window
        mid_idx = len(t_array) // 2
        window_minutes = 30
        window_indices = (t_array >= t_array[mid_idx]) & (t_array < t_array[mid_idx] + window_minutes)
        
        t_zoom = t_array[window_indices]
        p_zoom = power_array[window_indices]
        
        fig, ax = plt.subplots(figsize=(14, 5))
        
        # Plot with step-like appearance
        ax.plot(t_zoom, p_zoom * 1000, linewidth=2, color='#F18F01', alpha=0.9)  # Convert W to mW
        ax.fill_between(t_zoom, 0, p_zoom * 1000, alpha=0.4, color='#F18F01')
        
        # Mark individual sessions in this window
        for start, end, brightness in events:
            if t_zoom[0] <= start < t_zoom[-1]:
                power_level = self.alpha_s * self.S * brightness * 1000  # mW
                ax.axvline(x=start, color='green', linestyle=':', alpha=0.6, linewidth=1.5)
                ax.axvline(x=end, color='red', linestyle=':', alpha=0.6, linewidth=1.5)
                
                # Add small brightness label
                if end - start > 1.0:  # Only label longer sessions
                    ax.text((start + end) / 2, power_level + 5,
                           f'L={brightness:.0f}nits',
                           ha='center', fontsize=9, color='black',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
        
        ax.set_xlabel('Time (minutes)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Power (mW)', fontsize=12, fontweight='bold')
        ax.set_title(f'Zoomed View: {window_minutes}-Minute Window\n(Digital Pulse Train with Variable Brightness)',
                    fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.7)
        ax.set_ylim(bottom=-50)
        
        plt.tight_layout()
        plt.savefig('screen_power_zoomed.png', dpi=300, bbox_inches='tight', facecolor='white')
        print("✓ Saved: screen_power_zoomed.png")
        plt.close()


def main():
    """
    Main execution: Demonstrate the Screen Power Model
    """
    print("\n" + "="*80)
    print("STOCHASTIC SCREEN POWER MODEL DEMONSTRATION")
    print("Mathematical Framework: P_screen(t) = α_s × S × B(t) × L(t)")
    print("="*80)
    
    # Initialize model
    model = ScreenPowerModel(
        lambda_day=0.08,            # Daytime: one unlock every ~12.5 minutes
        lambda_night=0.02,          # Nighttime: one unlock every ~50 minutes
        mean_duration=5.0,          # Average session: 5 minutes
        mean_brightness_day=150.0,  # Daytime: 150 nits (outdoor/bright)
        mean_brightness_night=10.0  # Nighttime: 10 nits (minimum)
    )
    
    # Simulate 24 hours (1440 minutes) starting from midnight
    total_time = 1440  # minutes (24 hours)
    
    t_array, power_array, events = model.simulate_timeline(total_time)
    
    # Calculate statistics
    print(f"\n{'='*80}")
    print(f"POWER CONSUMPTION STATISTICS")
    print(f"{'='*80}")
    print(f"  Average Power:      {np.mean(power_array)*1000:.2f} mW = {np.mean(power_array):.4f} W")
    print(f"  Maximum Power:      {np.max(power_array)*1000:.2f} mW = {np.max(power_array):.4f} W")
    print(f"  Minimum Power:      {np.min(power_array)*1000:.2f} mW = {np.min(power_array):.4f} W")
    print(f"  Standard Deviation: {np.std(power_array)*1000:.2f} mW")
    
    total_energy_wh = np.trapz(power_array, t_array) / 60.0  # Convert to Wh
    total_energy_mah = total_energy_wh / 3.7 * 1000  # Convert to mAh (assuming 3.7V battery)
    
    print(f"\n  Total Energy Consumption: {total_energy_wh:.4f} Wh")
    print(f"                          = {total_energy_mah:.2f} mAh (at 3.7V)")
    print(f"                          = {total_energy_wh*1000:.2f} mWh")
    
    # Visualize
    model.visualize(t_array, power_array, events)
    
    print(f"\n{'='*80}")
    print(f"✓ SCREEN POWER MODEL DEMONSTRATION COMPLETE")
    print(f"{'='*80}")
    print(f"\nGenerated files:")
    print(f"  • screen_power_timeline.png (Full timeline)")
    print(f"  • screen_power_zoomed.png (30-minute zoomed view)")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
