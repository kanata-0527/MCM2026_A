#!/usr/bin/env python3
"""
11 Scenarios - Monte Carlo with Gradient Fan (Using Cached Data)
- Loads pre-computed curves from cache files (*.npz)
- Plots all 11 scenarios with gradient fan style
- Clean, simple output - just the discharge curves
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# Make sure local MCM_programs is in path
CURRENT_DIR = os.path.dirname(__file__)
sys.path.insert(0, CURRENT_DIR)

# ===== PARAMETERS =====
MAX_DURATION_H = 16.0

# 9 scenarios in order (original version)
SCENARIO_MAPPING = {
    'C1_Nighttime': ('curves_C1_Nighttime_N100_t16_ordered.npz', 'Nighttime'),
    'C2_Daytime': ('curves_C2_Daytime_N100_t16_ordered.npz', 'Daytime'),
    'C3_Deep_Sleep': ('curves_C3_Deep_Sleep_N100_t16_ordered.npz', 'Deep Sleep'),
    'C4_Background_Audio': ('curves_C4_Background_Audio_N100_t16_ordered.npz', 'Background Audio'),
    'C5_Hotspot_Downloading': ('curves_C5_Hotspot_Downloading_N100_t16_ordered.npz', 'Hotspot Downloading'),
    'C6_Offline_Reading': ('curves_C6_Offline_Reading_N100_t16_ordered.npz', 'Offline Reading'),
    'C7_Video_Call': ('curves_C7_Video_Call_N100_t16_ordered.npz', 'Video Call'),
    'C8_Local_Video': ('curves_C8_Local_Video_N100_t16_ordered.npz', 'Local Video'),
    'C9_Live_Streaming': ('curves_C9_Live_Streaming_N100_t16_ordered.npz', 'Live Streaming'),
}


def load_cached_curves(cache_file_path):
    """Load curves from .npz cache file."""
    try:
        data = np.load(cache_file_path, allow_pickle=True)
        t_list = data['t_list']
        soc_list = data['soc_list']
        curves = [(t_list[i], soc_list[i]) for i in range(len(t_list))]
        return curves
    except Exception as e:
        print(f"  ✗ Failed to load {cache_file_path}: {e}")
        return None


def plot_combined_scenarios_clean(results_dict, output_path):
    """
    Plot all 11 scenarios on one figure with different colors, gradient fan style.
    Clean, simple output - just the lines.
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    # 9 colors for 9 scenarios
    ordered_labels = list(results_dict.keys())
    palette = [
        '#1f77b4',  # 1. Nighttime - blue
        '#ff7f0e',  # 2. Daytime - orange
        '#2ca02c',  # 3. Deep Sleep - green
        '#d62728',  # 4. Background Audio - red
        '#9467bd',  # 5. Hotspot Downloading - purple
        '#8c564b',  # 6. Offline Reading - brown
        '#e377c2',  # 7. Video Call - pink
        '#7f7f7f',  # 8. Local Video - gray
        '#bcbd22',  # 9. Live Streaming - olive
    ]
    colors = palette[:len(ordered_labels)]
    max_time_global = 0.0

    # First pass: compute max time across all scenarios
    for label in ordered_labels:
        all_curves = results_dict[label]
        durations = np.array([t[-1] for t, _ in all_curves])
        max_time = np.percentile(durations, 95) + 0.5
        max_time_global = max(max_time_global, max_time)

    # Standardize time axis for all scenarios
    t_common = np.linspace(0, max_time_global, int(max_time_global * 20) + 1)

    # Plot each scenario
    for label, color in zip(ordered_labels, colors):
        all_curves = results_dict[label]
        durations = np.array([t[-1] for t, _ in all_curves])

        # Interpolate all curves to common time grid
        soc_interpolated = []
        for t_hours, SOC in all_curves:
            f = interp1d(t_hours, SOC * 100, kind='linear', 
                        bounds_error=False, fill_value=(100, 0))
            soc_interpolated.append(f(t_common))
        soc_interpolated = np.array(soc_interpolated)

        # Compute percentiles
        percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 
                      55, 60, 65, 70, 75, 80, 85, 90, 95]
        percentile_values = {p: np.percentile(soc_interpolated, p, axis=0) 
                            for p in percentiles}
        median_soc = percentile_values[50]

        # Plot gradient fan
        for i in range(len(percentiles) // 2):
            lower_p = percentiles[i]
            upper_p = percentiles[-(i + 1)]
            ax.fill_between(
                t_common,
                percentile_values[lower_p],
                percentile_values[upper_p],
                color=color,
                alpha=0.06,
                edgecolor='none',
                zorder=5 + i
            )

        # Plot median line
        ax.plot(t_common, median_soc, color=color, linewidth=2.6, 
               label=label, zorder=60)

    # Styling
    ax.set_xlabel('Time (hours)', fontsize=15, fontweight='bold')
    ax.set_ylabel('State of Charge (%)', fontsize=15, fontweight='bold')
    ax.set_xlim(0, min(max_time_global, MAX_DURATION_H))
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    # Reference lines
    ax.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.4, zorder=2)
    ax.axhline(100, color='green', linestyle='--', linewidth=1, alpha=0.3, zorder=2)

    # Title and legend
    fig.suptitle('[9 Scenarios] Probabilistic Discharge Profile (Gradient Fan)',
                 fontsize=17, fontweight='bold', y=0.97)
    
    ax.legend(loc='right', fontsize=11, framealpha=0.95, edgecolor='black', 
             title='Usage Scenario', title_fontsize=12)

    ax.text(0.02, 0.05, f'N=100 Monte Carlo runs per scenario\nMedian = solid line | Gradient = uncertainty',
            transform=ax.transAxes, fontsize=11,
            verticalalignment='bottom', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='gray'))

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close(fig)


def main():
    """Generate 9-scenario Monte Carlo plot from cached data."""
    print("=" * 60)
    print("Monte Carlo: 9 Scenarios (Gradient Fan, Using Cache)")
    print("=" * 60)

    results = {}
    ordered_keys = sorted(SCENARIO_MAPPING.keys())

    for i, key in enumerate(ordered_keys, 1):
        cache_file, label = SCENARIO_MAPPING[key]
        cache_path = os.path.join(CURRENT_DIR, cache_file)
        
        print(f"\n[{i}/9] Loading {label}...")
        if not os.path.exists(cache_path):
            print(f"  ✗ Cache file not found: {cache_path}")
            continue

        all_curves = load_cached_curves(cache_path)
        if all_curves is None:
            continue

        results[label] = all_curves

        durations = np.array([t[-1] for t, _ in all_curves])
        print(f"  ✓ Loaded {len(all_curves)} runs")
        print(f"    Mean duration: {np.mean(durations):.2f}h (±{np.std(durations):.2f}h)")

    if len(results) < 9:
        print(f"\n⚠ Warning: Only {len(results)}/9 scenarios loaded successfully")

    # Generate combined plot
    print("\nGenerating combined 9-scenario plot...")
    output_file = os.path.join(CURRENT_DIR, 'monte_carlo_9_scenarios_clean.png')
    plot_combined_scenarios_clean(results, output_file)

    print("\n" + "=" * 60)
    print("✓ Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
