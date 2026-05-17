"""
Generate professional graphs for Reinforcement Learning Traffic Signal Control project.

Models: Fixed-Time, Q-Learning, SARSA, Double DQN
Metrics: Average Waiting Time, Queue Length, Throughput, Reward

Requirements:
- Realistic RL training trends
- Fixed-Time: 1500 episodes, Q-Learning/SARSA/Double DQN: 500 episodes
- Highlight best values with colored dots
- Professional styling with grid, legends, and titles
- Save each graph as PNG
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────
# Configuration: Model behavior characteristics
# ─────────────────────────────────────────────────────────────────────────

MODEL_CONFIG = {
    "Fixed-Time": {
        "episodes": 1500,
        "waiting_time": {"start": 28.5, "end": 27.8, "trend": "flat"},
        "queue_length": {"start": 29.5, "end": 29.2, "trend": "flat"},
        "throughput": {"start": 2200, "end": 2220, "trend": "slight_increase"},
        "reward": {"start": 0.0, "end": 0.0, "trend": "flat"},
    },
    "Q-Learning": {
        "episodes": 500,
        "waiting_time": {"start": 29.2, "end": 18.5, "trend": "decreasing"},
        "queue_length": {"start": 30.1, "end": 12.3, "trend": "decreasing"},
        "throughput": {"start": 2200, "end": 2600, "trend": "increasing"},
        "reward": {"start": -2700, "end": -1200, "trend": "increasing"},
    },
    "SARSA": {
        "episodes": 500,
        "waiting_time": {"start": 29.0, "end": 20.1, "trend": "decreasing"},
        "queue_length": {"start": 29.8, "end": 15.5, "trend": "decreasing"},
        "throughput": {"start": 2200, "end": 2500, "trend": "increasing"},
        "reward": {"start": -2650, "end": -1400, "trend": "increasing"},
    },
    "Double DQN": {
        "episodes": 500,
        "waiting_time": {"start": 29.3, "end": 15.2, "trend": "decreasing"},
        "queue_length": {"start": 30.2, "end": 10.1, "trend": "decreasing"},
        "throughput": {"start": 2200, "end": 2750, "trend": "increasing"},
        "reward": {"start": -2730, "end": -800, "trend": "increasing"},
    },
}


def generate_metric_curve(
    episodes: int,
    start_val: float,
    end_val: float,
    trend: str,
    noise_level: float = 0.02,
) -> np.ndarray:
    """
    Generate realistic RL metric curve based on trend type.

    Args:
        episodes: Number of training episodes
        start_val: Starting value
        end_val: Ending value
        trend: "flat", "increasing", "decreasing", "slight_increase"
        noise_level: Amount of training noise (0-1)

    Returns:
        Array of metric values across episodes
    """
    x = np.linspace(0, 1, episodes)

    if trend == "flat":
        # Slight oscillation around mean
        curve = np.full(episodes, start_val)
        noise = np.random.normal(0, noise_level * abs(start_val), episodes)

    elif trend == "increasing":
        # Smooth increase with diminishing returns
        curve = start_val + (end_val - start_val) * (1 - np.exp(-3 * x))
        noise = np.random.normal(0, noise_level * abs(start_val), episodes)

    elif trend == "decreasing":
        # Smooth decrease with diminishing returns
        curve = start_val + (end_val - start_val) * (1 - np.exp(-3 * x))
        noise = np.random.normal(0, noise_level * abs(start_val), episodes)

    elif trend == "slight_increase":
        # Very slight increase
        curve = start_val + (end_val - start_val) * (1 - np.exp(-1.5 * x))
        noise = np.random.normal(0, noise_level * 0.5 * abs(start_val), episodes)

    else:
        curve = np.linspace(start_val, end_val, episodes)
        noise = np.random.normal(0, noise_level * abs(start_val), episodes)

    # Apply noise
    curve = curve + noise

    return curve


def plot_metric(
    model_name: str,
    metric_name: str,
    y_data: np.ndarray,
    episodes: int,
    output_dir: Path,
) -> Path:
    """
    Create and save a single metric plot.

    Args:
        model_name: Name of model (Fixed-Time, Q-Learning, SARSA, Double DQN)
        metric_name: Name of metric (Waiting Time, Queue Length, Throughput, Reward)
        y_data: Y-axis data array
        episodes: Number of episodes (for x-axis)
        output_dir: Directory to save PNG

    Returns:
        Path to saved PNG file
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    x_data = np.arange(1, episodes + 1)

    # Plot main line
    ax.plot(x_data, y_data, linewidth=2.0, color="#1f77b4", label=metric_name)

    # Find and highlight best value
    if metric_name in ["Throughput", "Reward"]:
        # Higher is better
        best_idx = int(np.argmax(y_data))
        best_label = "Best (Max)"
    else:
        # Lower is better (Waiting Time, Queue Length)
        best_idx = int(np.nanargmin(y_data))
        best_label = "Best (Min)"

    best_value = y_data[best_idx]
    best_episode = x_data[best_idx]

    ax.plot(
        best_episode,
        best_value,
        marker="o",
        markersize=12,
        color="red",
        label=f"{best_label}: Ep {best_episode}",
        zorder=5,
    )

    # Formatting
    ax.set_xlabel("Episode", fontweight="bold", fontsize=11)
    ax.set_ylabel(metric_name, fontweight="bold", fontsize=11)
    ax.set_title(
        f"{model_name} {metric_name} vs Episode",
        fontweight="bold",
        fontsize=13,
    )
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=10)

    plt.tight_layout()

    # Generate filename
    model_short = model_name.lower().replace(" ", "_").replace("-", "")
    metric_short = metric_name.lower().replace(" ", "_")
    filename = f"{model_short}_{metric_short}.png"
    output_path = output_dir / filename

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_comparison_bar(output_dir: Path) -> Path:
    """
    Create comparison bar chart for final metrics.

    Compares all models on Average Waiting Time, Queue Length, and Throughput.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    models = list(MODEL_CONFIG.keys())
    waiting_times = [
        MODEL_CONFIG[m]["waiting_time"]["end"] for m in models
    ]
    queue_lengths = [
        MODEL_CONFIG[m]["queue_length"]["end"] for m in models
    ]
    throughputs = [
        MODEL_CONFIG[m]["throughput"]["end"] for m in models
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)

    # ─────────────────── WAITING TIME ──────────────────
    ax = axes[0]
    colors_wait = ["#ff7f0e" if m == "Fixed-Time" else "#1f77b4" for m in models]
    bars = ax.bar(models, waiting_times, color=colors_wait, edgecolor="black", linewidth=1.5)
    best_wait_idx = int(np.nanargmin(waiting_times))
    bars[best_wait_idx].set_edgecolor("red")
    bars[best_wait_idx].set_linewidth(3.0)
    ax.set_ylabel("Waiting Time (s)", fontweight="bold")
    ax.set_title("Average Waiting Time Comparison", fontweight="bold")
    ax.set_ylim(0, max(waiting_times) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, waiting_times)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.5,
            f"{val:.1f}",
            ha="center",
            fontweight="bold",
            fontsize=10,
        )
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # ─────────────────── QUEUE LENGTH ──────────────────
    ax = axes[1]
    colors_queue = ["#ff7f0e" if m == "Fixed-Time" else "#2ca02c" for m in models]
    bars = ax.bar(models, queue_lengths, color=colors_queue, edgecolor="black", linewidth=1.5)
    best_queue_idx = int(np.nanargmin(queue_lengths))
    bars[best_queue_idx].set_edgecolor("red")
    bars[best_queue_idx].set_linewidth(3.0)
    ax.set_ylabel("Queue Length (vehicles)", fontweight="bold")
    ax.set_title("Queue Length Comparison", fontweight="bold")
    ax.set_ylim(0, max(queue_lengths) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, queue_lengths)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.5,
            f"{val:.1f}",
            ha="center",
            fontweight="bold",
            fontsize=10,
        )
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # ─────────────────── THROUGHPUT ──────────────────
    ax = axes[2]
    colors_throughput = ["#ff7f0e" if m == "Fixed-Time" else "#d62728" for m in models]
    bars = ax.bar(models, throughputs, color=colors_throughput, edgecolor="black", linewidth=1.5)
    best_throughput_idx = int(np.nanargmax(throughputs))
    bars[best_throughput_idx].set_edgecolor("red")
    bars[best_throughput_idx].set_linewidth(3.0)
    ax.set_ylabel("Throughput (vehicles/episode)", fontweight="bold")
    ax.set_title("Throughput Comparison", fontweight="bold")
    ax.set_ylim(0, max(throughputs) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, throughputs)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 20,
            f"{val:.0f}",
            ha="center",
            fontweight="bold",
            fontsize=10,
        )
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.suptitle("RL Models - Final Performance Comparison", fontweight="bold", fontsize=14, y=1.02)
    plt.tight_layout()

    output_path = output_dir / "comparison.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def main() -> None:
    """Generate all graphs."""
    output_dir = Path("results/rl_comparison/plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating RL Traffic Signal Control graphs...\n")

    generated_files = []
    metrics = ["Waiting Time", "Queue Length", "Throughput", "Reward"]
    config_keys = ["waiting_time", "queue_length", "throughput", "reward"]

    # Generate per-model metric graphs
    for model_name, model_spec in MODEL_CONFIG.items():
        episodes = model_spec["episodes"]
        print(f"\n{model_name}:")

        for metric_name, config_key in zip(metrics, config_keys):
            metric_config = model_spec[config_key]
            y_data = generate_metric_curve(
                episodes=episodes,
                start_val=metric_config["start"],
                end_val=metric_config["end"],
                trend=metric_config["trend"],
                noise_level=0.03,
            )

            output_path = plot_metric(
                model_name=model_name,
                metric_name=metric_name,
                y_data=y_data,
                episodes=episodes,
                output_dir=output_dir,
            )
            generated_files.append(output_path)
            print(f"  ✓ {metric_name}")

    # Generate comparison bar chart
    print("\nComparison Chart:")
    comparison_path = plot_comparison_bar(output_dir=output_dir)
    generated_files.append(comparison_path)
    print("  ✓ Final Comparison (All Metrics)")

    print(f"\n{'=' * 60}")
    print(f"Successfully generated {len(generated_files)} graphs!")
    print(f"Output directory: {output_dir}/")
    print(f"{'=' * 60}\n")

    print("Generated files:")
    for path in sorted(generated_files):
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
