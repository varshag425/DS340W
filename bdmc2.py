import numpy as np
import pandas as pd

# -------- Modified-PERT Distribution -------- #
def modified_pert_sample(a, m, b, gamma=4, size=1):
    alpha = 1 + gamma * (m - a) / (b - a)
    beta_param = 1 + gamma * (b - m) / (b - a)
    u = np.random.rand(size)
    return a + (b - a) * (u ** (1 / alpha)) * ((1 - u) ** (1 / beta_param))

# -------- Project Simulation -------- #
def simulate_project(df, n_iter=3000):
    results = []
    for _ in range(n_iter):
        durations = {}
        finish_times = {}

        # Sample durations for all tasks
        for _, row in df.iterrows():
            task = row["tasks"]
            a, m, b = row["optimistic"], row["most likely"], row["pessimistic"]
            durations[task] = modified_pert_sample(a, m, b, size=1)[0]

        # Compute finish times respecting dependencies
        for _, row in df.iterrows():
            task = row["tasks"]
            deps = str(row["dependencies"]).split(",") if pd.notna(row["dependencies"]) else []
            deps = [d.strip() for d in deps if d.strip()]
            
            if not deps:  # no dependencies
                start_time = 0
            else:
                start_time = max(finish_times[d] for d in deps)
            
            finish_times[task] = start_time + durations[task]

        # Project duration = max finish time
        results.append(max(finish_times.values()))

    return np.array(results)

# -------- Example Usage -------- #

if __name__ == "__main__":
    # Example dataset
    data = {
        "tasks": ["A", "B", "C", "D"],
        "optimistic": [2, 3, 1, 2],
        "most likely": [4, 5, 2, 3],
        "pessimistic": [6, 8, 3, 5],
        "dependencies": ["", "A", "A", "B,C"]  # B & C depend on A, D depends on B and C
    }
    df = pd.DataFrame(data)

    durations = simulate_project(df, n_iter=5000)
    print("Mean project duration:", np.mean(durations))
    print("90th percentile duration:", np.percentile(durations, 90))