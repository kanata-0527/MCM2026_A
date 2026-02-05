import numpy as np
import os

# Load all scenarios and compute their uncertainty statistics
CURRENT_DIR = os.path.dirname(__file__)

scenarios = [
    'C1_Nighttime',
    'C2_Deep_Sleep', 
    'C3_Background_Audio',
    'C4_Daytime',
    'C5_Offline_Reading',
    'C6_Video_Call',
    'C7_Local_Video',
    'C8_Live_Streaming',
    'C9_Hardcore_Gaming'
]

labels = [
    'Deep Sleep',
    'Nighttime',
    'Background Audio',
    'Daytime',
    'Offline Reading',
    'Video Call',
    'Local Video',
    'Live Streaming',
    'Hardcore Gaming'
]

print("\n" + "="*70)
print("Uncertainty Analysis for Each Scenario")
print("="*70)

max_time_h = 16.0
n_time_points = 200
common_time = np.linspace(0, max_time_h, n_time_points)

for idx, (scenario_key, label) in enumerate(zip(scenarios, labels)):
    cache_path = os.path.join(CURRENT_DIR, f"curves_{scenario_key}_N100_t16_ordered.npz")
    
    if not os.path.exists(cache_path):
        print(f"\n[{label}] - Cache file not found")
        continue
    
    data = np.load(cache_path, allow_pickle=True)
    t_list = data['t_list']
    soc_list = data['soc_list']
    
    n_runs = len(t_list)
    soc_interp_matrix = np.zeros((n_runs, n_time_points))
    
    # Interpolate each run
    for run_idx in range(n_runs):
        t_hours = t_list[run_idx]
        soc_array = soc_list[run_idx]
        
        t_max = t_hours[-1]
        soc_final = soc_array[-1]
        
        if t_max < max_time_h:
            t_extended = np.concatenate([t_hours, [max_time_h]])
            if soc_final < 0.01:
                soc_extended = np.concatenate([soc_array, [0.0]])
            else:
                soc_extended = np.concatenate([soc_array, [soc_final]])
        else:
            t_extended = t_hours
            soc_extended = soc_array
        
        # Convert to percentage
        soc_interp_matrix[run_idx, :] = np.interp(common_time, t_extended, soc_extended) * 100.0
    
    # Calculate std
    std_values = np.std(soc_interp_matrix, axis=0)
    
    print(f"\n[{label}]")
    print(f"  Mean duration: {np.mean([t[-1] for t in t_list]):.2f} hours")
    print(f"  Min STD: {np.min(std_values):.4f}%")
    print(f"  Max STD: {np.max(std_values):.4f}%")
    print(f"  Mean STD: {np.mean(std_values):.4f}%")
    print(f"  STD at t=2h: {std_values[int(2/max_time_h * n_time_points)]:.4f}%")
    print(f"  STD at t=5h: {std_values[int(5/max_time_h * n_time_points)]:.4f}%")
    print(f"  STD at t=10h: {std_values[int(10/max_time_h * n_time_points)]:.4f}%")

print("\n" + "="*70)
