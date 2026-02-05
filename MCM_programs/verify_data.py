import numpy as np

# Load and check one scenario
data = np.load('curves_C1_Nighttime_N100_t16_ordered.npz', allow_pickle=True)
t_list = data['t_list']
soc_list = data['soc_list']

print(f"Number of runs: {len(t_list)}")
print(f"First run duration: {t_list[0][-1]:.2f} hours")
print(f"Last run duration: {t_list[-1][-1]:.2f} hours")
print(f"Mean duration: {np.mean([t[-1] for t in t_list]):.2f} hours")
print(f"Std of durations: {np.std([t[-1] for t in t_list]):.2f} hours")

# Check SOC values at a specific time point
print(f"\nExample SOC values at different time points:")
for time_point in [1.0, 5.0, 10.0]:
    soc_values = []
    for t, soc in zip(t_list, soc_list):
        if t[-1] >= time_point:
            soc_interp = np.interp(time_point, t, soc)
            soc_values.append(soc_interp)
    if soc_values:
        print(f"  At t={time_point}h: mean={np.mean(soc_values):.2f}%, std={np.std(soc_values):.3f}%")
