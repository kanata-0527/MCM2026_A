"""
Exponential Inter-Arrival Validation Figures
Generates 4 figures:
1) Screen Daytime   2) Screen Nighttime
3) Background Day   4) Background Night

Inter-arrival times are validated against the theoretical Exponential PDF.
"""

import numpy as np
import matplotlib.pyplot as plt
from screen_power_day_night import DayNightScreenPowerModel


def plot_validation(inter_arrivals_min: np.ndarray, lambda_per_min: float, title: str, out_path: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.8), dpi=200)
    ax.hist(inter_arrivals_min, bins=30, density=True, alpha=0.6,
            color='skyblue', edgecolor='blue', label='Simulated Data')

    x = np.linspace(0, np.percentile(inter_arrivals_min, 99.5), 500)
    pdf = lambda_per_min * np.exp(-lambda_per_min * x)
    ax.plot(x, pdf, color='red', linewidth=3, label='Theoretical Fit')
    ax.fill_between(x, pdf, color='red', alpha=0.2)

    ax.set_xlabel('Inter-Arrival Time (minutes)')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'{title} ($\\lambda={lambda_per_min:.4f}$)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def screen_inter_arrivals_minutes(scenario: str, total_minutes: float, seed: int = 42) -> tuple[np.ndarray, float]:
    np.random.seed(seed)
    model = DayNightScreenPowerModel()
    events = model.simulate_period(scenario=scenario, total_minutes=total_minutes, fixed_on_duration=5.0)

    if len(events) < 2:
        return np.array([1.0]), 0.0

    inter_arrivals = []
    for i in range(len(events) - 1):
        _, end_time, _ = events[i]
        next_start, _, _ = events[i + 1]
        inter_arrival = max(0.0, next_start - end_time)
        inter_arrivals.append(inter_arrival)

    lambda_per_min = 0.08 if scenario == 'day' else 0.02
    return np.array(inter_arrivals), lambda_per_min


def background_inter_arrivals_minutes(
    scenario: str,
    total_minutes: float,
    seed: int = 42,
    sample_fraction: float = 1.0
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)

    if scenario == 'day':
        m_tasks = 12
        lambda_range = (0.008, 0.03)  # per second
    else:
        m_tasks = 8
        lambda_range = (0.002, 0.01)  # per second

    total_seconds = total_minutes * 60
    lambda_values = rng.uniform(lambda_range[0], lambda_range[1], m_tasks)

    arrivals_all = []
    for lam in lambda_values:
        current_time = 0.0
        while current_time < total_seconds:
            inter_arrival = rng.exponential(1.0 / lam)
            current_time += inter_arrival
            if current_time < total_seconds:
                arrivals_all.append(current_time)

    arrivals_all = np.array(sorted(arrivals_all))
    if len(arrivals_all) < 2:
        return np.array([1.0]), 0.0

    inter_arrivals_sec = np.diff(arrivals_all)
    inter_arrivals_min = inter_arrivals_sec / 60.0

    if 0 < sample_fraction < 1.0 and len(inter_arrivals_min) > 1:
        sample_size = max(1, int(len(inter_arrivals_min) * sample_fraction))
        inter_arrivals_min = rng.choice(inter_arrivals_min, size=sample_size, replace=False)

    lambda_sum_per_sec = float(np.sum(lambda_values))
    lambda_sum_per_min = lambda_sum_per_sec * 60.0
    return inter_arrivals_min, lambda_sum_per_min


def main() -> None:
    total_minutes_screen = 10000
    total_minutes_bg = 1200

    # Screen: Day/Night
    screen_day, lambda_screen_day = screen_inter_arrivals_minutes('day', total_minutes_screen, seed=1)
    screen_night, lambda_screen_night = screen_inter_arrivals_minutes('night', total_minutes_screen, seed=2)

    plot_validation(screen_day, lambda_screen_day,
                    'Screen Events - Daytime', 'screen_interarrival_day.png')
    plot_validation(screen_night, lambda_screen_night,
                    'Screen Events - Nighttime', 'screen_interarrival_night.png')

    # Background: Day/Night
    bg_day, lambda_bg_day = background_inter_arrivals_minutes(
        'day', total_minutes_bg, seed=3, sample_fraction=0.15
    )
    bg_night, lambda_bg_night = background_inter_arrivals_minutes(
        'night', total_minutes_bg, seed=4, sample_fraction=0.15
    )

    plot_validation(bg_day, lambda_bg_day,
                    'Background Tasks - Daytime', 'background_interarrival_day.png')
    plot_validation(bg_night, lambda_bg_night,
                    'Background Tasks - Nighttime', 'background_interarrival_night.png')


if __name__ == '__main__':
    main()
