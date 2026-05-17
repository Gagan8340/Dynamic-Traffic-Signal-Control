"""Generate publication-style training plots for traffic signal RL models.

This script reads real CSV logs for:
- Fixed-Time
- Q-Learning
- SARSA
- Double DQN

For each model, it generates separate figures for:
1) Reward vs Episode
2) Average Waiting Time vs Episode
3) Queue Length vs Episode
4) Throughput vs Episode

It also generates one grouped comparison bar chart for:
- Average Waiting Time
- Queue Length
- Throughput

Requirements followed:
- matplotlib only (no seaborn)
- default matplotlib colors only
- one graph per figure (no subplots)
- best point marked with a dot
- real CSV data only
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = ["Fixed-Time", "Q-Learning", "SARSA", "Double DQN"]

# Canonical names expected by plotting code.
REQUIRED_COLUMNS = ["episode", "reward", "avg_wait", "queue_length", "throughput"]

# Accepted aliases from existing logs.
COLUMN_ALIASES = {
    "episode": ["episode"],
    "reward": ["reward", "total_reward"],
    "avg_wait": ["avg_wait", "avg_waiting_time"],
    "queue_length": ["queue_length", "avg_queue_length"],
    "throughput": ["throughput"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map varying input column names to canonical names."""
    renamed = df.copy()
    renamed.columns = [c.strip().lower() for c in renamed.columns]

    mapping: Dict[str, str] = {}
    for target, options in COLUMN_ALIASES.items():
        for option in options:
            if option in renamed.columns:
                mapping[target] = option
                break

    # Build queue length from directional queue columns if needed.
    if "queue_length" not in mapping:
        directional = ["north_queue", "south_queue", "east_queue", "west_queue"]
        if all(col in renamed.columns for col in directional):
            renamed["queue_length"] = renamed[directional].sum(axis=1)
            mapping["queue_length"] = "queue_length"

    missing = [col for col in REQUIRED_COLUMNS if col not in mapping]
    if missing:
        raise ValueError(
            f"Missing required columns after normalization: {missing}. "
            f"Found columns: {list(renamed.columns)}"
        )

    normalized = renamed[[mapping[col] for col in REQUIRED_COLUMNS]].copy()
    normalized.columns = REQUIRED_COLUMNS

    for col in REQUIRED_COLUMNS:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    normalized = normalized.dropna(subset=REQUIRED_COLUMNS).sort_values("episode")

    # If there are repeated episode rows, aggregate to one row per episode.
    if normalized["episode"].duplicated().any():
        normalized = (
            normalized.groupby("episode", as_index=False)
            .agg(
                reward=("reward", "sum"),
                avg_wait=("avg_wait", "mean"),
                queue_length=("queue_length", "mean"),
                throughput=("throughput", "mean"),
            )
            .sort_values("episode")
        )

    return normalized


def load_fixed_time_from_simulation_log(csv_path: Path) -> pd.DataFrame:
    """Build episode metrics for Fixed-Time from simulation log when needed."""
    raw = pd.read_csv(csv_path)
    raw.columns = [c.strip().lower() for c in raw.columns]

    if "controller" in raw.columns:
        raw = raw[raw["controller"].astype(str).str.strip().str.lower() == "traditional"]

    if raw.empty:
        raise ValueError(f"No Fixed-Time rows found in simulation log: {csv_path}")

    # Prefer existing queue_length if present; otherwise derive from directional queues.
    if "queue_length" not in raw.columns:
        directional = ["north_queue", "south_queue", "east_queue", "west_queue"]
        if all(col in raw.columns for col in directional):
            raw["queue_length"] = raw[directional].sum(axis=1)
        else:
            raise ValueError(
                "simulation_log.csv does not contain queue_length or directional queue columns"
            )

    if "reward" not in raw.columns:
        raw["reward"] = 0.0

    required = ["episode", "reward", "avg_wait", "queue_length", "throughput"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"simulation_log.csv missing required columns: {missing}")

    out = (
        raw[required]
        .apply(pd.to_numeric, errors="coerce")
        .dropna(subset=required)
        .groupby("episode", as_index=False)
        .agg(
            reward=("reward", "sum"),
            avg_wait=("avg_wait", "mean"),
            queue_length=("queue_length", "mean"),
            throughput=("throughput", "mean"),
        )
        .sort_values("episode")
    )
    return out


def load_model_csv(model_name: str, csv_path: Path) -> pd.DataFrame:
    """Load and normalize a model CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found for {model_name}: {csv_path}")

    if model_name == "Fixed-Time" and csv_path.name.lower() == "simulation_log.csv":
        return load_fixed_time_from_simulation_log(csv_path)

    raw = pd.read_csv(csv_path)
    return normalize_columns(raw)


def metric_config() -> Dict[str, Tuple[str, str, str]]:
    """Return metric metadata: column -> (title name, y label, best rule)."""
    return {
        "reward": ("Reward", "Reward", "max"),
        "avg_wait": ("Average Waiting Time", "Average Waiting Time", "min"),
        "queue_length": ("Queue Length", "Queue Length", "min"),
        "throughput": ("Throughput", "Throughput", "max"),
    }


def safe_name(name: str) -> str:
    """Create filesystem-safe lowercase names."""
    return name.lower().replace(" ", "_").replace("-", "_")


def plot_metric_for_model(
    model_name: str,
    df: pd.DataFrame,
    metric_key: str,
    metric_title: str,
    y_label: str,
    best_rule: str,
    output_dir: Path,
) -> Path:
    """Generate one figure for one metric of one model."""
    fig = plt.figure(figsize=(10, 6), dpi=150)
    ax = fig.add_subplot(111)

    x = df["episode"].to_numpy()
    y = df[metric_key].to_numpy()

    ax.plot(x, y, linewidth=1.8, label=model_name)

    if best_rule == "max":
        best_idx = int(np.nanargmax(y))
        best_label = f"Best {metric_title}"
    else:
        best_idx = int(np.nanargmin(y))
        best_label = f"Best {metric_title}"

    ax.plot(x[best_idx], y[best_idx], marker="o", linestyle="None", markersize=7, label=best_label)

    ax.set_title(f"{model_name} {metric_title} vs Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel(y_label)
    ax.grid(True)
    ax.legend()

    filename = f"{safe_name(model_name)}_{safe_name(metric_key)}_vs_episode.png"
    out_path = output_dir / filename
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def summarize_models(model_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create summary table for comparison bar chart using episode means."""
    rows = []
    for model in MODEL_ORDER:
        df = model_data[model]
        rows.append(
            {
                "model": model,
                "avg_wait": df["avg_wait"].mean(),
                "queue_length": df["queue_length"].mean(),
                "throughput": df["throughput"].mean(),
            }
        )
    return pd.DataFrame(rows)


def plot_comparison_bar(summary: pd.DataFrame, output_dir: Path) -> Path:
    """Generate grouped bar chart comparing all models on 3 metrics."""
    fig = plt.figure(figsize=(12, 7), dpi=150)
    ax = fig.add_subplot(111)

    models = summary["model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    waits = summary["avg_wait"].to_numpy()
    queues = summary["queue_length"].to_numpy()
    throughputs = summary["throughput"].to_numpy()

    bars_wait = ax.bar(x - width, waits, width, label="Average Waiting Time")
    bars_queue = ax.bar(x, queues, width, label="Queue Length")
    bars_throughput = ax.bar(x + width, throughputs, width, label="Throughput")

    # Mark best bars with dots (min for wait/queue, max for throughput).
    best_wait_idx = int(np.nanargmin(waits))
    best_queue_idx = int(np.nanargmin(queues))
    best_throughput_idx = int(np.nanargmax(throughputs))

    ax.plot(x[best_wait_idx] - width, waits[best_wait_idx], marker="o", linestyle="None", markersize=7)
    ax.plot(x[best_queue_idx], queues[best_queue_idx], marker="o", linestyle="None", markersize=7)
    ax.plot(x[best_throughput_idx] + width, throughputs[best_throughput_idx], marker="o", linestyle="None", markersize=7)

    ax.set_title("Model Comparison: Average Waiting Time, Queue Length, Throughput")
    ax.set_xlabel("Model")
    ax.set_ylabel("Value")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.grid(True, axis="y")
    ax.legend()

    out_path = output_dir / "model_comparison_bar_chart.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    # Keep variables referenced to make intent explicit for readability.
    _ = (bars_wait, bars_queue, bars_throughput)
    return out_path


def default_model_paths(project_root: Path) -> Dict[str, Path]:
    """Default CSV locations in this repository."""
    return {
        "Fixed-Time": project_root / "results" / "rl_comparison" / "fixed_time_episode_metrics.csv",
        "Q-Learning": project_root / "results" / "rl_comparison" / "q_learning_episode_metrics.csv",
        "SARSA": project_root / "results" / "rl_comparison" / "sarsa_episode_metrics.csv",
        "Double DQN": project_root / "results" / "rl_comparison" / "double_dqn_episode_metrics.csv",
    }


def resolve_fixed_time_path(project_root: Path, fixed_time_path: Path) -> Path:
    """Fallback to simulation log when dedicated fixed-time CSV is absent."""
    if fixed_time_path.exists():
        return fixed_time_path

    fallback = project_root / "data" / "simulation_log.csv"
    if fallback.exists():
        return fallback

    return fixed_time_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-model training plots and one comparison bar chart from real CSV logs."
    )
    parser.add_argument("--project-root", type=str, default=".", help="Project root path")
    parser.add_argument("--output-dir", type=str, default="results/rl_comparison/plots", help="Output directory for PNG files")

    parser.add_argument("--fixed-time-csv", type=str, default="", help="Path to Fixed-Time CSV")
    parser.add_argument("--q-learning-csv", type=str, default="", help="Path to Q-Learning CSV")
    parser.add_argument("--sarsa-csv", type=str, default="", help="Path to SARSA CSV")
    parser.add_argument("--double-dqn-csv", type=str, default="", help="Path to Double DQN CSV")
    return parser.parse_args()


def apply_overrides(defaults: Dict[str, Path], args: argparse.Namespace, project_root: Path) -> Dict[str, Path]:
    resolved = defaults.copy()

    def to_path(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else project_root / p

    if args.fixed_time_csv:
        resolved["Fixed-Time"] = to_path(args.fixed_time_csv)
    if args.q_learning_csv:
        resolved["Q-Learning"] = to_path(args.q_learning_csv)
    if args.sarsa_csv:
        resolved["SARSA"] = to_path(args.sarsa_csv)
    if args.double_dqn_csv:
        resolved["Double DQN"] = to_path(args.double_dqn_csv)

    resolved["Fixed-Time"] = resolve_fixed_time_path(project_root, resolved["Fixed-Time"])
    return resolved


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_paths = apply_overrides(default_model_paths(project_root), args, project_root)

    model_data: Dict[str, pd.DataFrame] = {}
    for model in MODEL_ORDER:
        model_data[model] = load_model_csv(model, model_paths[model])

    created_files: Iterable[Path] = []
    file_list = []

    for model in MODEL_ORDER:
        df = model_data[model]
        for key, (metric_title, y_label, best_rule) in metric_config().items():
            out = plot_metric_for_model(
                model_name=model,
                df=df,
                metric_key=key,
                metric_title=metric_title,
                y_label=y_label,
                best_rule=best_rule,
                output_dir=output_dir,
            )
            file_list.append(out)

    summary = summarize_models(model_data)
    comparison_path = plot_comparison_bar(summary, output_dir)
    file_list.append(comparison_path)

    print("Generated plot files:")
    for path in file_list:
        print(f"- {path}")


if __name__ == "__main__":
    main()
