#!/usr/bin/env python3
"""
Extract statistics (mean, std, min, max, percentiles) for all 11 scenarios
"""

import os
import numpy as np

CURRENT_DIR = os.path.dirname(__file__)

# 11 scenarios in order
SCENARIO_FILES = [
    ('curves_C1_Nighttime_N100_t16_ordered.npz', 'Nighttime'),
    ('curves_C2_Daytime_N100_t16_ordered.npz', 'Daytime'),
    ('curves_C3_Deep_Sleep_N100_t16_ordered.npz', 'Deep Sleep'),
    ('curves_C4_Background_Audio_N100_t16_ordered.npz', 'Background Audio'),
    ('curves_C5_Hotspot_Downloading_N100_t16_ordered.npz', 'Hotspot Downloading'),
    ('curves_C6_Offline_Reading_N100_t16_ordered.npz', 'Offline Reading'),
    ('curves_C7_Video_Call_N100_t16_ordered.npz', 'Video Call'),
    ('curves_C8_Local_Video_N100_t16_ordered.npz', 'Local Video'),
    ('curves_C9_Live_Streaming_N100_t16_ordered.npz', 'Live Streaming'),
    ('curves_C10_Social_Media_N100_t16_ordered.npz', 'Social Media'),
    ('curves_C11_Hardcore_Gaming_GPS_N100_t16_ordered.npz', 'Hardcore Gaming'),
]


def load_curves(cache_path):
    """Load curves from .npz cache file."""
    data = np.load(cache_path, allow_pickle=True)
    t_list = data['t_list']
    soc_list = data['soc_list']
    return [(t_list[i], soc_list[i]) for i in range(len(t_list))]


def main():
    print("\n" + "=" * 80)
    print("11 Scenarios Battery Life Statistics")
    print("=" * 80)
    print(f"\n{'#':<4} {'Scenario':<25} {'Mean':<8} {'Std':<8} {'Min':<8} {'Max':<8} {'5%':<8} {'95%':<8}")
    print("-" * 80)
    
    all_stats = []
    
    for i, (filename, label) in enumerate(SCENARIO_FILES, 1):
        cache_path = os.path.join(CURRENT_DIR, filename)
        
        if not os.path.exists(cache_path):
            print(f"{i:<4} {label:<25} FILE NOT FOUND")
            continue
        
        curves = load_curves(cache_path)
        durations = np.array([t[-1] for t, _ in curves])
        
        mean_dur = np.mean(durations)
        std_dur = np.std(durations)
        min_dur = np.min(durations)
        max_dur = np.max(durations)
        p5 = np.percentile(durations, 5)
        p95 = np.percentile(durations, 95)
        
        print(f"{i:<4} {label:<25} {mean_dur:>7.2f}h {std_dur:>7.2f}h {min_dur:>7.2f}h {max_dur:>7.2f}h {p5:>7.2f}h {p95:>7.2f}h")
        
        all_stats.append({
            'scenario': label,
            'mean': mean_dur,
            'std': std_dur,
            'min': min_dur,
            'max': max_dur,
            'p5': p5,
            'p95': p95,
            'n_runs': len(curves)
        })
    
    print("-" * 80)
    print(f"\nTotal scenarios: {len(all_stats)}")
    print(f"Runs per scenario: {all_stats[0]['n_runs'] if all_stats else 'N/A'}")
    print("\n" + "=" * 80)
    
    # Also print in a more detailed format
    print("\n\nDETAILED STATISTICS:")
    print("=" * 80)
    for i, stats in enumerate(all_stats, 1):
        print(f"\n{i}. {stats['scenario']}")
        print(f"   Mean Duration:    {stats['mean']:.3f} hours")
        print(f"   Std Deviation:    {stats['std']:.3f} hours")
        print(f"   Range:            [{stats['min']:.3f}h, {stats['max']:.3f}h]")
        print(f"   90% Interval:     [{stats['p5']:.3f}h, {stats['p95']:.3f}h]")
        print(f"   Coefficient of Variation: {(stats['std']/stats['mean']*100):.2f}%")


if __name__ == '__main__':
    main()
