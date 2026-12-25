from gdn_simulator import run_gdn
from visualizations import show_gdn, compare_decay


def get_number(prompt, default, cast):
    value = input(f"{prompt} [{default}]: ").strip()
    return default if not value else cast(value)


def custom_experiment():
    print("\n--- GDN MEMORY LABORATORY ---")
    print("Think of the state matrix as the model's working memory.")

    dimension = get_number("State dimension (4/8/16/32)", 8, int)
    tokens = get_number("Number of tokens", 20, int)
    decay = get_number("Decay (0.0 to 1.0)", 0.9, float)
    beta = get_number("Beta (0.0 to 1.0)", 0.5, float)

    if dimension not in (4, 8, 16, 32):
        print("Choose a dimension of 4, 8, 16 or 32.")
        return

    if tokens < 1 or not 0 <= decay <= 1 or not 0 <= beta <= 1:
        print("Invalid input. Tokens must be positive; decay and beta must be between 0 and 1.")
        return

    result = run_gdn(dimension, tokens, decay, beta)

    print("\nExperiment complete!")
    print(f"State matrix: {dimension} x {dimension}")
    print(f"Tokens processed: {tokens}")
    print(f"Initial state magnitude: {result['state_norms'][0]:.4f}")
    print(f"Final state magnitude:   {result['state_norms'][-1]:.4f}")

    show_gdn(result, decay, beta)


def decay_experiment():
    print("\n--- DECAY COMPARISON ---")
    print("Same token sequence, same beta, different decay.")

    decays = [0.2, 0.5, 0.9, 0.99]

    results = [
        run_gdn(
            dimension=8,
            tokens=30,
            decay=d,
            beta=0.5,
            seed=42
        )
        for d in decays
    ]

    compare_decay(results, decays)


def main():
    while True:
        print("\n======================================")
        print("       GDN MEMORY LABORATORY")
        print("======================================")
        print("1. Run a custom GDN experiment")
        print("2. Compare different decay values")
        print("3. Exit")

        choice = input("\nSelect experiment: ").strip()

        if choice == "1":
            custom_experiment()
        elif choice == "2":
            decay_experiment()
        elif choice == "3":
            print("Leaving the laboratory!")
            break
        else:
            print("Choose 1, 2 or 3.")


if __name__ == "__main__":
    main()
