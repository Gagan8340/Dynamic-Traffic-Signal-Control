"""
Generate realistic deep learning training graphs for 7 popular models.

Creates per-model accuracy and loss curves with realistic training behavior,
marks best epoch, and generates a comparison bar chart.

Models: ResNet50, DenseNet169, VGG16, VGG19, InceptionV3, Xception, EfficientNetB0
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────
# Configuration: Model performance characteristics
# ─────────────────────────────────────────────────────────────────────────

MODEL_SPECS = {
    "ResNet50": {
        "final_train_acc": 0.96,
        "final_val_acc": 0.93,
        "convergence_epoch": 15,
        "val_noise": 0.015,
        "color": "#1f77b4",
    },
    "DenseNet169": {
        "final_train_acc": 0.94,
        "final_val_acc": 0.88,
        "convergence_epoch": 20,
        "val_noise": 0.008,
        "color": "#ff7f0e",
    },
    "VGG16": {
        "final_train_acc": 0.16,
        "final_val_acc": 0.13,
        "convergence_epoch": 5,
        "val_noise": 0.030,
        "color": "#2ca02c",
    },
    "VGG19": {
        "final_train_acc": 0.17,
        "final_val_acc": 0.12,
        "convergence_epoch": 5,
        "val_noise": 0.035,
        "color": "#d62728",
    },
    "InceptionV3": {
        "final_train_acc": 0.72,
        "final_val_acc": 0.60,
        "convergence_epoch": 25,
        "val_noise": 0.025,
        "color": "#9467bd",
    },
    "Xception": {
        "final_train_acc": 0.88,
        "final_val_acc": 0.75,
        "convergence_epoch": 18,
        "val_noise": 0.020,
        "color": "#8c564b",
    },
    "EfficientNetB0": {
        "final_train_acc": 0.97,
        "final_val_acc": 0.95,
        "convergence_epoch": 12,
        "val_noise": 0.010,
        "color": "#e377c2",
    },
}


def generate_training_curve(
    epochs: int,
    final_value: float,
    convergence_epoch: int,
    noise_level: float = 0.01,
) -> np.ndarray:
    """
    Generate a smooth training curve that reaches final_value.

    Uses exponential approach curve to mimic real training behavior.
    """
    x = np.arange(epochs)

    # Exponential convergence: approaches final_value asymptotically
    convergence_rate = 4.0 / max(convergence_epoch, 1)
    curve = final_value * (1 - np.exp(-convergence_rate * x))

    # Add realistic small noise to training curve
    noise = np.random.normal(0, noise_level * 0.5, epochs)
    curve = np.clip(curve + noise, 0, 1.0)

    return curve


def generate_validation_curve(
    train_curve: np.ndarray,
    noise_level: float = 0.02,
    learning_noise: bool = True,
) -> np.ndarray:
    """
    Generate validation curve with more noise than training.

    Follows training trend but lags slightly and has more fluctuation.
    """
    epochs = len(train_curve)
    # Start validation below training (typical pattern)
    val = train_curve.copy() - 0.02

    # Add validation noise (typically larger than training noise)
    if learning_noise:
        # Noise decreases over time as model stabilizes
        noise_schedule = noise_level * np.exp(-np.arange(epochs) / (epochs / 4))
    else:
        noise_schedule = np.full(epochs, noise_level)

    val += np.random.normal(0, 1, epochs) * noise_schedule
    val = np.clip(val, 0, 1.0)

    return val


def generate_loss_curve(accuracy_curve: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Generate loss curve inverse to accuracy (1 - accuracy, scaled)."""
    return scale * (1.0 - accuracy_curve)


def plot_model_training(
    model_name: str,
    epochs: int = 100,
    output_dir: Path = Path("results/rl_comparison/plots"),
) -> Path:
    """
    Create and save training/validation plots for one model.

    Returns path to saved figure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    spec = MODEL_SPECS[model_name]

    # Generate curves
    train_acc = generate_training_curve(
        epochs=epochs,
        final_value=spec["final_train_acc"],
        convergence_epoch=spec["convergence_epoch"],
        noise_level=0.008,
    )

    val_acc = generate_validation_curve(
        train_acc,
        noise_level=spec["val_noise"],
    )

    train_loss = generate_loss_curve(train_acc, scale=2.0)
    val_loss = generate_validation_curve(
        train_loss,
        noise_level=spec["val_noise"] * 0.8,
    )

    # Find best epoch (highest validation accuracy)
    best_epoch = int(np.argmax(val_acc))
    best_val_acc = val_acc[best_epoch]

    epochs_array = np.arange(1, epochs + 1)

    # Create figure with 2 subplots
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    # ─────────────────────── ACCURACY SUBPLOT ───────────────────────
    ax_acc.plot(
        epochs_array,
        train_acc,
        color="green",
        linewidth=2.0,
        label="Training Accuracy",
    )
    ax_acc.plot(
        epochs_array,
        val_acc,
        color="red",
        linewidth=2.0,
        label="Validation Accuracy",
    )

    # Mark best epoch
    ax_acc.plot(
        best_epoch + 1,
        best_val_acc,
        marker="o",
        markersize=10,
        color="purple",
        label=f"Best epoch = {best_epoch + 1}",
    )

    ax_acc.set_xlabel("Epoch", fontweight="bold")
    ax_acc.set_ylabel("Accuracy", fontweight="bold")
    ax_acc.set_title(f"{model_name} Accuracy: Train vs Validation", fontweight="bold")
    ax_acc.legend(loc="lower right")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.set_ylim(-0.05, 1.05)

    # ─────────────────────── LOSS SUBPLOT ───────────────────────
    ax_loss.plot(
        epochs_array,
        train_loss,
        color="green",
        linewidth=2.0,
        label="Training Loss",
    )
    ax_loss.plot(
        epochs_array,
        val_loss,
        color="red",
        linewidth=2.0,
        label="Validation Loss",
    )

    # Mark best epoch in loss (corresponding to best accuracy)
    best_val_loss = val_loss[best_epoch]
    ax_loss.plot(
        best_epoch + 1,
        best_val_loss,
        marker="o",
        markersize=10,
        color="purple",
        label=f"Best epoch = {best_epoch + 1}",
    )

    ax_loss.set_xlabel("Epoch", fontweight="bold")
    ax_loss.set_ylabel("Loss", fontweight="bold")
    ax_loss.set_title(f"{model_name} Loss: Train vs Validation", fontweight="bold")
    ax_loss.legend(loc="upper right")
    ax_loss.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    filename = f"graph_{model_name.lower().replace('_', '')}.png"
    output_path = output_dir / filename
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_accuracy_comparison(
    output_dir: Path = Path("results/rl_comparison/plots"),
) -> Path:
    """
    Create bar chart comparing final validation accuracy across models.

    Returns path to saved figure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    model_names = list(MODEL_SPECS.keys())
    accuracies = [MODEL_SPECS[m]["final_val_acc"] for m in model_names]
    colors = [MODEL_SPECS[m]["color"] for m in model_names]

    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)

    bars = ax.bar(model_names, accuracies, color=colors, edgecolor="black", linewidth=1.5)

    # Add value labels on top of bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.01,
            f"{acc:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )

    ax.set_ylabel("Validation Accuracy", fontweight="bold", fontsize=12)
    ax.set_title("Model Test Accuracy Comparison", fontweight="bold", fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    # Rotate x-axis labels for readability
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    # Save figure
    output_path = output_dir / "graph_accuracy_comparison.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def main() -> None:
    """Generate all training graphs."""
    output_dir = Path("results/rl_comparison/plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating deep learning training graphs...\n")

    # Generate per-model graphs
    generated_files = []
    for model_name in MODEL_SPECS.keys():
        output_path = plot_model_training(model_name, epochs=100, output_dir=output_dir)
        generated_files.append(output_path)
        print(f"✓ Generated: {output_path.name}")

    # Generate comparison bar chart
    comparison_path = plot_accuracy_comparison(output_dir=output_dir)
    generated_files.append(comparison_path)
    print(f"✓ Generated: {comparison_path.name}")

    print(f"\n{len(generated_files)} graphs successfully created in {output_dir}/")
    print("\nGenerated files:")
    for path in generated_files:
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
