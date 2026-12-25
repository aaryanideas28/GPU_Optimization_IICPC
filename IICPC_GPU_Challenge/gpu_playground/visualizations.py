import matplotlib.pyplot as plt
import numpy as np


def show_gdn(result, decay, beta):
    snapshots = result["snapshots"]
    norms = result["state_norms"]
    errors = result["prediction_errors"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # State matrix at the beginning
    axes[0, 0].imshow(
        snapshots[0], cmap="coolwarm", aspect="auto"
    )
    axes[0, 0].set_title("Initial memory state")

    # State matrix at the end
    image = axes[0, 1].imshow(
        snapshots[-1], cmap="coolwarm", aspect="auto"
    )
    axes[0, 1].set_title("Final memory state")
    fig.colorbar(image, ax=axes[0, 1], fraction=0.046)

    # Evolution of the state magnitude
    axes[1, 0].plot(norms, marker="o", markersize=3)
    axes[1, 0].set_title("Memory magnitude over tokens")
    axes[1, 0].set_xlabel("Token processed")
    axes[1, 0].set_ylabel("Frobenius norm of state")
    axes[1, 0].grid(alpha=0.3)

    # Prediction errors
    axes[1, 1].plot(errors, marker=".")
    axes[1, 1].set_title("Prediction error per token")
    axes[1, 1].set_xlabel("Token")
    axes[1, 1].set_ylabel("Error magnitude")
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle(
        f"GDN Memory Laboratory | decay={decay}, beta={beta}",
        fontsize=14
    )

    plt.tight_layout()
    plt.show()


def compare_decay(results, decays):
    plt.figure(figsize=(10, 5))

    for result, decay in zip(results, decays):
        plt.plot(
            result["state_norms"],
            marker=".",
            label=f"Decay = {decay}"
        )

    plt.title("How decay changes GDN memory")
    plt.xlabel("Token processed")
    plt.ylabel("State magnitude")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
