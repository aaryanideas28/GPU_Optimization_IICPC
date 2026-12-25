import numpy as np


def run_gdn(dimension=8, tokens=20, decay=0.9, beta=0.5, seed=42):
    """
    Simplified Gated Delta Rule simulation.

    State shape: [key_dimension, value_dimension]
    We use equal dimensions for this experiment.
    """
    rng = np.random.default_rng(seed)

    state = np.zeros((dimension, dimension), dtype=np.float32)

    snapshots = [state.copy()]
    state_norms = [np.linalg.norm(state)]
    prediction_errors = []

    for t in range(tokens):
        q = rng.normal(size=dimension).astype(np.float32)
        k = rng.normal(size=dimension).astype(np.float32)
        v = rng.normal(size=dimension).astype(np.float32)

        # Normalise q and k
        q /= np.linalg.norm(q) + 1e-8
        k /= np.linalg.norm(k) + 1e-8

        # 1. Forget some previous information
        decayed_state = decay * state

        # 2. Predict the value associated with this key
        prediction = k @ decayed_state

        # 3. Calculate prediction error
        error = v - prediction

        # 4. Decide how strongly to update memory
        delta = beta * error

        # 5. Write the correction into the state matrix
        state = decayed_state + np.outer(k, delta)

        # 6. Read output using the query
        output = q @ state

        snapshots.append(state.copy())
        state_norms.append(np.linalg.norm(state))
        prediction_errors.append(np.linalg.norm(error))

    return {
        "snapshots": snapshots,
        "state_norms": state_norms,
        "prediction_errors": prediction_errors,
        "final_state": state,
    }
