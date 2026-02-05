"""
Wireless Network Power Consumption Model
Implements high-fidelity simulations for Cellular (RRC), WiFi, and Bluetooth (BLE)

Author: Mathematical Modeling Team
Date: February 1, 2026
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set high DPI for better visualization
plt.rcParams['figure.dpi'] = 100


class WirelessPowerModel:
    """
    High-fidelity power consumption simulation for wireless technologies
    """
    
    def __init__(self, duration=100.0, sampling_rate=1000):
        """
        Initialize the model
        
        Parameters:
        -----------
        duration : float
            Total simulation time in seconds
        sampling_rate : int
            Sampling frequency in Hz (default 1000 Hz = 1ms resolution)
        """
        self.T = duration
        self.fs = sampling_rate
        self.dt = 1.0 / self.fs  # Time step in seconds
        
        # Create high-resolution time vector
        self.t = np.arange(0, self.T, self.dt)
        self.n_samples = len(self.t)
        
        print(f"\n{'='*80}")
        print(f"WIRELESS POWER MODEL INITIALIZATION")
        print(f"{'='*80}")
        print(f"Duration:        {self.T:.1f} seconds")
        print(f"Sampling Rate:   {self.fs} Hz")
        print(f"Time Resolution: {self.dt*1000:.3f} ms")
        print(f"Total Samples:   {self.n_samples:,}")
        print(f"{'='*80}\n")
    
    def cellular_model(self):
        """
        Cellular Power Model: RRC State Machine (LTE/5G) - Enhanced Realism
        
        States: IDLE -> PROMOTION SPIKE -> ACTIVE -> MULTI-LEVEL TAIL -> IDLE
        
        Returns:
        --------
        P_cell : ndarray
            Power consumption in mW
        """
        # Parameters
        P_active = 800.0       # mW (Connected, high data rate)
        P_tail_1 = 450.0       # mW (RRC_Long_DRX, short inactivity)
        P_tail_2 = 250.0       # mW (Deeper DRX)
        P_idle = 50.0          # mW (RRC Idle)
        P_promotion_spike = 1200.0  # mW (Signaling spike during state promotion)
        
        T_promotion = 0.5      # seconds (promotion duration)
        T_tail_1 = 5.0         # seconds (first tail level)
        T_tail_2 = 5.0         # seconds (second tail level)
        
        # Active data burst scenario: [10, 30] seconds
        t_start = 10.0
        t_end = 30.0
        
        # Initialize with idle power
        P_cell = np.full(self.n_samples, P_idle)
        
        # Promotion spike (Idle -> Connected signaling overhead)
        promo_mask = (self.t >= t_start) & (self.t < t_start + T_promotion)
        P_cell[promo_mask] = P_promotion_spike
        
        # Active state (after promotion)
        active_mask = (self.t >= t_start + T_promotion) & (self.t < t_end)
        P_cell[active_mask] = P_active
        
        # Multi-level tail states
        # Tail Level 1: RRC_Long_DRX
        tail1_mask = (self.t >= t_end) & (self.t < t_end + T_tail_1)
        P_cell[tail1_mask] = P_tail_1
        
        # Tail Level 2: Deeper DRX (gradual decay)
        tail2_start = t_end + T_tail_1
        tail2_end = tail2_start + T_tail_2
        tail2_mask = (self.t >= tail2_start) & (self.t < tail2_end)
        # Add exponential decay from P_tail_1 to P_tail_2
        t_tail2 = self.t[tail2_mask] - tail2_start
        decay_factor = np.exp(-t_tail2 / 2.0)
        P_cell[tail2_mask] = P_tail_2 + (P_tail_1 - P_tail_2) * decay_factor
        
        # Add realistic high-frequency noise (hardware fluctuations)
        # epsilon(t) - additive noise to simulate real measurements
        noise_std = 15.0  # mW
        noise = np.random.normal(0, noise_std, self.n_samples)
        # Only add noise during active/tail periods (not idle)
        non_idle_mask = P_cell > P_idle
        P_cell[non_idle_mask] += noise[non_idle_mask]
        
        # Ensure no negative power
        P_cell = np.maximum(P_cell, 0)
        
        # Calculate energy (mW * s = mJ, convert to J)
        energy_mJ = np.trapz(P_cell, self.t)
        energy_J = energy_mJ / 1000.0
        
        print(f"CELLULAR (RRC State Machine - Enhanced):")
        print(f"  Promotion Spike: {P_promotion_spike:.1f} mW for {T_promotion}s (Idle→Connected)")
        print(f"  Active:          {P_active:.1f} mW @ t=[{t_start+T_promotion}, {t_end}]s")
        print(f"  Tail Level 1:    {P_tail_1:.1f} mW for {T_tail_1}s (RRC_Long_DRX)")
        print(f"  Tail Level 2:    {P_tail_2:.1f} mW for {T_tail_2}s (Deeper DRX, exponential decay)")
        print(f"  Idle:            {P_idle:.1f} mW (RRC Idle)")
        print(f"  Noise:           σ={noise_std:.1f} mW (measurement fluctuation)")
        print(f"  Total Energy:    {energy_J:.2f} J\n")
        
        return P_cell, energy_J
    
    def wifi_model(self):
        """
        WiFi Power Model: CSMA/CA Protocol + Beacons + Transmission
        
        P_wifi(t) = P_base + P_trans * I_trans(t) + Beacons + CSMA/CA_fluctuations
        
        Returns:
        --------
        P_wifi : ndarray
            Power consumption in mW
        """
        # Parameters
        P_base = 20.0      # mW (Radio idle)
        P_trans_avg = 300.0    # mW (Average Tx/Rx power)
        P_beacon = 100.0   # mW (Beacon spike)
        
        T_beacon = 0.1     # seconds (100ms interval)
        tau_beacon = 0.003 # seconds (3ms duration)
        
        # Transmission scenario: [50, 70] seconds
        t_trans_start = 50.0
        t_trans_end = 70.0
        
        # Initialize with base power
        P_wifi = np.full(self.n_samples, P_base)
        
        # Add CSMA/CA realistic transmission pattern (smoothed version)
        # WiFi transmits in bursts: DATA packets + ACK + backoff periods
        trans_mask = (self.t >= t_trans_start) & (self.t < t_trans_end)
        
        # Create smoother packet burst pattern
        # Typical WiFi: ~5ms packet duration, then random backoff 1-10ms
        t_trans = self.t[trans_mask] - t_trans_start
        
        # Simulate packet transmission with CSMA/CA contention (smoothed)
        packet_freq = 30  # Hz (packets per second - reduced for smoother look)
        packet_duration = 0.008  # 8ms per packet (longer for smoother transitions)
        
        # Create smoother wave pattern for packet bursts using sine wave
        packet_phase = (t_trans * packet_freq) % 1.0
        # Use smoothstep function for smoother transitions
        packet_active = 0.5 * (1 + np.sin(2 * np.pi * packet_phase - np.pi/2))
        
        # Add smaller random variations (CSMA/CA contention window)
        backoff_noise = np.random.normal(100, 30, size=np.sum(trans_mask))
        
        # Transmission power = base + smooth_packet_pattern + small_backoff_fluctuation
        P_wifi[trans_mask] += P_trans_avg * packet_active + backoff_noise * 0.3
        
        # Add periodic beacon spikes (every 100ms for 3ms)
        n_beacons = int(self.T / T_beacon)
        for i in range(n_beacons):
            t_beacon_start = i * T_beacon
            t_beacon_end = t_beacon_start + tau_beacon
            
            beacon_mask = (self.t >= t_beacon_start) & (self.t < t_beacon_end)
            P_wifi[beacon_mask] += P_beacon
        
        # Calculate energy
        energy_mJ = np.trapz(P_wifi, self.t)
        energy_J = energy_mJ / 1000.0
        
        print(f"WIFI (CSMA/CA + Beacons + Transmission):")
        print(f"  Base:            {P_base:.1f} mW (idle)")
        print(f"  Transmission:    {P_trans_avg:.1f} mW (avg) @ t=[{t_trans_start}, {t_trans_end}]s")
        print(f"  CSMA/CA Pattern: {packet_freq} packets/s (smoothed sine wave)")
        print(f"  Backoff Power:   σ=30 mW (smooth contention window)")
        print(f"  Beacons:         {P_beacon:.1f} mW every {T_beacon*1000:.0f}ms for {tau_beacon*1000:.0f}ms")
        print(f"  Total Energy:    {energy_J:.2f} J\n")
        
        return P_wifi, energy_J
    
    def bluetooth_model(self):
        """
        Bluetooth Power Model: Heartbeat + Data Burst (Hybrid)
        
        P_bt(t) = P_idle + P_heartbeat(t) + P_burst(t)
        
        Returns:
        --------
        P_bt : ndarray
            Power consumption in mW
        """
        # Parameters
        P_idle = 2.0      # mW (Standby floor)
        P_hb = 40.0       # mW (Heartbeat spike)
        P_burst = 150.0   # mW (Data burst)
        
        T_hb = 1.0        # seconds (Heartbeat interval)
        tau_hb = 0.01     # seconds (10ms duration)
        
        # Data burst scenario: [80, 95] seconds
        t_burst_start = 80.0
        t_burst_end = 95.0
        
        # Initialize with idle power
        P_bt = np.full(self.n_samples, P_idle)
        
        # Add periodic heartbeat spikes (every 1.0s for 10ms)
        n_heartbeats = int(self.T / T_hb)
        for i in range(n_heartbeats):
            t_hb_start = i * T_hb
            t_hb_end = t_hb_start + tau_hb
            
            hb_mask = (self.t >= t_hb_start) & (self.t < t_hb_end)
            P_bt[hb_mask] += P_hb
        
        # Add data burst
        burst_mask = (self.t >= t_burst_start) & (self.t < t_burst_end)
        P_bt[burst_mask] += P_burst
        
        # Calculate energy
        energy_mJ = np.trapz(P_bt, self.t)
        energy_J = energy_mJ / 1000.0
        
        print(f"BLUETOOTH (Heartbeat + Data Burst):")
        print(f"  Idle:      {P_idle:.1f} mW (floor)")
        print(f"  Heartbeat: {P_hb:.1f} mW every {T_hb*1000:.0f}ms for {tau_hb*1000:.0f}ms")
        print(f"  Burst:     {P_burst:.1f} mW @ t=[{t_burst_start}, {t_burst_end}]s")
        print(f"  Total Energy: {energy_J:.2f} J\n")
        
        return P_bt, energy_J
    
    def visualize(self, P_cell, E_cell, P_wifi, E_wifi, P_bt, E_bt):
        """
        Create two versions of visualization with different summary box placements
        
        Parameters:
        -----------
        P_cell, P_wifi, P_bt : ndarray
            Power arrays in mW
        E_cell, E_wifi, E_bt : float
            Total energies in Joules
        """
        # Professional color scheme (darker, more saturated)
        color_cell = '#D32F2F'   # Deep Red
        color_wifi = '#1976D2'   # Deep Blue
        color_bt = '#00796B'     # Deep Teal
        
        total_energy = E_cell + E_wifi + E_bt
        
        # ============ VERSION 1: Summary box in upper right corner ============
        fig1, ax1 = plt.subplots(1, 1, figsize=(18, 8))
        
        # Plot all three networks
        ax1.plot(self.t, P_cell, color=color_cell, linewidth=1.5, 
                alpha=0.85, label='Cellular (RRC)', zorder=3)
        ax1.fill_between(self.t, 0, P_cell, color=color_cell, alpha=0.15, zorder=1)
        
        ax1.plot(self.t, P_wifi, color=color_wifi, linewidth=1.3, 
                alpha=0.85, label='WiFi (CSMA/CA)', zorder=2)
        ax1.fill_between(self.t, 0, P_wifi, color=color_wifi, alpha=0.12, zorder=0)
        
        ax1.plot(self.t, P_bt, color=color_bt, linewidth=1.4, 
                alpha=0.85, label='Bluetooth (BLE)', zorder=4)
        ax1.fill_between(self.t, 0, P_bt, color=color_bt, alpha=0.15, zorder=1)
        
        # Set labels and title
        ax1.set_xlabel('Time (s)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Power Consumption (mW)', fontsize=14, fontweight='bold')
        ax1.set_title('Wireless Network Power Consumption — Comparative Analysis\n'
                     'High-Fidelity Models: Cellular (RRC) + WiFi (CSMA/CA) + Bluetooth (BLE)',
                     fontsize=17, fontweight='bold', pad=20, color='#212121')
        
        ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, zorder=0)
        ax1.set_xlim(0, self.T)
        ax1.set_ylim(bottom=0)
        
        # Create detailed legend
        legend_labels = [
            f'Cellular (RRC State Machine)\n'
            f'   • Promotion Spike: 1200 mW @ t=10s\n'
            f'   • Active: 800 mW, Multi-level Tail\n'
            f'   • Energy: {E_cell:.2f} J ({E_cell*1000:.0f} mJ)',
            
            f'WiFi (CSMA/CA Protocol)\n'
            f'   • Smooth packet bursts (30 pkt/s)\n'
            f'   • Beacons every 100ms\n'
            f'   • Energy: {E_wifi:.2f} J ({E_wifi*1000:.0f} mJ)',
            
            f'Bluetooth BLE (Low Energy)\n'
            f'   • Heartbeat: 1s interval, 10ms pulse\n'
            f'   • Data Burst: 150 mW @ t=80-95s\n'
            f'   • Energy: {E_bt:.2f} J ({E_bt*1000:.0f} mJ)'
        ]
        
        from matplotlib.patches import Patch
        custom_handles = [
            Patch(facecolor=color_cell, edgecolor=color_cell, alpha=0.7),
            Patch(facecolor=color_wifi, edgecolor=color_wifi, alpha=0.7),
            Patch(facecolor=color_bt, edgecolor=color_bt, alpha=0.7)
        ]
        
        legend1 = ax1.legend(custom_handles, legend_labels, 
                            loc='upper left', bbox_to_anchor=(1.02, 1.0),
                            fontsize=10, frameon=True, fancybox=True, 
                            shadow=True, framealpha=0.95)
        legend1.get_frame().set_facecolor('white')
        legend1.get_frame().set_edgecolor('#CCCCCC')
        
        # Add summary box in UPPER RIGHT corner (inside axes area)
        summary_text = (
            f'Total Energy: {total_energy:.2f} J\n'
            f'Cellular: {E_cell/total_energy*100:.1f}%\n'
            f'WiFi: {E_wifi/total_energy*100:.1f}%\n'
            f'Bluetooth: {E_bt/total_energy*100:.1f}%'
        )
        ax1.text(0.95, 0.9, summary_text, transform=ax1.transAxes,
                fontsize=11, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', 
                         alpha=0.9, edgecolor='#FF9800', linewidth=2),
                fontweight='bold')
        
        # Adjust layout
        plt.tight_layout()
        fig1.subplots_adjust(right=0.72)
        
        # Save VERSION 1
        filename1 = 'network_power_models_v1.png'
        plt.savefig(filename1, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
        print(f"\n{'='*80}")
        print(f"✓ Version 1 saved: {filename1}")
        print(f"  (Summary box: upper right corner)")
        print(f"{'='*80}\n")
        plt.close()
        
        # ============ VERSION 2: Summary box next to legend ============
        fig2, ax2 = plt.subplots(1, 1, figsize=(20, 8))
        
        # Plot all three networks
        ax2.plot(self.t, P_cell, color=color_cell, linewidth=1.5, 
                alpha=0.85, label='Cellular (RRC)', zorder=3)
        ax2.fill_between(self.t, 0, P_cell, color=color_cell, alpha=0.15, zorder=1)
        
        ax2.plot(self.t, P_wifi, color=color_wifi, linewidth=1.3, 
                alpha=0.85, label='WiFi (CSMA/CA)', zorder=2)
        ax2.fill_between(self.t, 0, P_wifi, color=color_wifi, alpha=0.12, zorder=0)
        
        ax2.plot(self.t, P_bt, color=color_bt, linewidth=1.4, 
                alpha=0.85, label='Bluetooth (BLE)', zorder=4)
        ax2.fill_between(self.t, 0, P_bt, color=color_bt, alpha=0.15, zorder=1)
        
        # Set labels and title
        ax2.set_xlabel('Time (s)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Power Consumption (mW)', fontsize=14, fontweight='bold')
        ax2.set_title('Wireless Network Power Consumption — Comparative Analysis\n'
                     'High-Fidelity Models: Cellular (RRC) + WiFi (CSMA/CA) + Bluetooth (BLE)',
                     fontsize=17, fontweight='bold', pad=20, color='#212121')
        
        ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, zorder=0)
        ax2.set_xlim(0, self.T)
        ax2.set_ylim(bottom=0)
        
        # Legend on the right
        legend2 = ax2.legend(custom_handles, legend_labels, 
                            loc='upper left', bbox_to_anchor=(1.02, 1.0),
                            fontsize=10, frameon=True, fancybox=True, 
                            shadow=True, framealpha=0.95)
        legend2.get_frame().set_facecolor('white')
        legend2.get_frame().set_edgecolor('#CCCCCC')
        
        # Add summary box in UPPER RIGHT corner (inside axes area)
        ax2.text(0.95, 0.9, summary_text, transform=ax2.transAxes,
                fontsize=11, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', 
                         alpha=0.9, edgecolor='#FF9800', linewidth=2),
                fontweight='bold')
        
        # Adjust layout for wider right margin
        plt.tight_layout()
        fig2.subplots_adjust(right=0.65)
        
        # Save VERSION 2
        filename2 = 'network_power_models_v2.png'
        plt.savefig(filename2, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
        print(f"✓ Version 2 saved: {filename2}")
        print(f"  (Summary box: right side of legend)")
        print(f"{'='*80}\n")
        plt.close()
    
    def visualize_zoomed(self, P_wifi, P_bt):
        """
        Create zoomed-in views to show fine details
        
        Parameters:
        -----------
        P_wifi : ndarray
            WiFi power array
        P_bt : ndarray
            Bluetooth power array
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # Zoom 1: WiFi Beacons (first 2 seconds to show beacon details)
        ax1 = axes[0]
        zoom_mask_wifi = self.t < 2.0
        ax1.plot(self.t[zoom_mask_wifi], P_wifi[zoom_mask_wifi], 
                color='#1F77B4', linewidth=1.5)
        ax1.fill_between(self.t[zoom_mask_wifi], 0, P_wifi[zoom_mask_wifi], 
                        color='#1F77B4', alpha=0.3)
        ax1.set_ylabel('Power (mW)', fontsize=11, fontweight='bold')
        ax1.set_title('WiFi: Zoomed View (First 2s) - Beacon Spikes Every 100ms',
                     fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_xlim(0, 2.0)
        ax1.set_ylim(bottom=0)
        
        # Zoom 2: Bluetooth Heartbeat (10-second slice)
        ax2 = axes[1]
        zoom_mask_bt = (self.t >= 0) & (self.t < 10.0)
        ax2.plot(self.t[zoom_mask_bt], P_bt[zoom_mask_bt], 
                color='#2A9D8F', linewidth=1.5)
        ax2.fill_between(self.t[zoom_mask_bt], 0, P_bt[zoom_mask_bt], 
                        color='#2A9D8F', alpha=0.3)
        ax2.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Power (mW)', fontsize=11, fontweight='bold')
        ax2.set_title('Bluetooth: Zoomed View (First 10s) - Heartbeat Spikes Every 1s',
                     fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_xlim(0, 10.0)
        ax2.set_ylim(bottom=0)
        
        fig.suptitle('Network Power Models: Zoomed Detail Views',
                    fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        
        # Save figure
        filename = 'network_power_zoomed.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Zoomed visualization saved: {filename}\n")
        
        plt.close()


def main():
    """
    Main execution function
    """
    print("\n" + "="*80)
    print("WIRELESS NETWORK POWER CONSUMPTION SIMULATION")
    print("High-Fidelity Models: Cellular (RRC) + WiFi + Bluetooth (BLE)")
    print("="*80 + "\n")
    
    # Initialize model
    model = WirelessPowerModel(duration=100.0, sampling_rate=1000)
    
    # Simulate each technology
    print("RUNNING SIMULATIONS...")
    print("="*80 + "\n")
    
    P_cell, E_cell = model.cellular_model()
    P_wifi, E_wifi = model.wifi_model()
    P_bt, E_bt = model.bluetooth_model()
    
    # Summary statistics
    print("="*80)
    print("ENERGY CONSUMPTION SUMMARY")
    print("="*80)
    print(f"Cellular:   {E_cell:.2f} J  ({E_cell*1000:.1f} mJ)")
    print(f"WiFi:       {E_wifi:.2f} J  ({E_wifi*1000:.1f} mJ)")
    print(f"Bluetooth:  {E_bt:.2f} J  ({E_bt*1000:.1f} mJ)")
    print(f"Total:      {E_cell+E_wifi+E_bt:.2f} J")
    print("="*80 + "\n")
    
    # Generate visualizations
    print("GENERATING VISUALIZATIONS...")
    print("="*80)
    model.visualize(P_cell, E_cell, P_wifi, E_wifi, P_bt, E_bt)
    model.visualize_zoomed(P_wifi, P_bt)
    
    print("\n" + "="*80)
    print("✓ SIMULATION COMPLETE")
    print("="*80)
    print("\nGenerated Files:")
    print("  • network_power_models.png  (Main 3-subplot view)")
    print("  • network_power_zoomed.png  (Zoomed details)")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
