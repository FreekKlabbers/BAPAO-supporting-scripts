import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from plasma_tool.plasma_class import PlasmaClass

# -----------------------
# Configuration
# -----------------------
# np.random.seed(42)

N_RUNS = 200

n_walkers = 64
n_steps = 5000
burn_frac = 0.25

OUTPUT_PATH = "multi_run.csv"

# -----------------------
# Generate parameter sets
# -----------------------
s0_eval = 10 ** np.random.uniform(-5, -1, N_RUNS)
r_eval = 10 ** np.random.uniform(-5, -1, N_RUNS)


# -----------------------
# Worker function
# -----------------------
def single_run(args):
    i, true_s0, true_r = args
    start = time.time()

    true_k1 = (1 / 8) + (true_r / true_s0) * 10 ** np.random.uniform(
        -1, 1
    )  # k1 is related to r/s0 but with some variability

    # another emperical rule to make sure the profiles are actually apart from eachother
    dose_ratio = 1 + 2 ** (
        (5 + np.log10(true_r)) * 5
    )  # Dose ratio is a function of r, scaled to create a wide range

    tool = PlasmaClass(save_figures=False, show_figures=False)

    tool.create_test_data(
        true_params=(true_s0, true_k1, true_r),
        sigma_noise=0.03,
        n_xi=100,
        dose_ratio=dose_ratio,
    )

    tool.fit_double_exponential()
    estimated_s0_r_sum = tool.average_stick_recomb
    estimated_s0_r_sum_std = tool.std_stick_recomb

    B_std = max(estimated_s0_r_sum * 0.1, estimated_s0_r_sum_std)

    map_params, uncertainties = tool.run_MCMC_paired(
        n_walkers=n_walkers,
        n_steps=n_steps,
        burn_frac=burn_frac,
        B_est=estimated_s0_r_sum,
        B_std=B_std,
    )

    s0_map, k1_map, r_map = map_params

    result = {
        "run_id": i,
        "s0_true": true_s0,
        "k1_true": true_k1,
        "r_true": true_r,
        "s0_r_sum_fit": estimated_s0_r_sum,
        "s0_r_sum_std": B_std,
        "dose_ratio": dose_ratio,
        "s0_map": s0_map,
        "k1_map": k1_map,
        "r_map": r_map,
        "s0_err_%": abs(s0_map - true_s0) / true_s0 * 100,
        "k1_err_%": abs(k1_map - true_k1) / true_k1 * 100,
        "r_err_%": abs(r_map - true_r) / true_r * 100,
        "s0_uncertainty": uncertainties[0],
        "k1_uncertainty": uncertainties[1],
        "r_uncertainty": uncertainties[2],
        "s0_rel_uncertainty_%": uncertainties[0] / s0_map * 100,
        "k1_rel_uncertainty_%": uncertainties[1] / k1_map * 100,
        "r_rel_uncertainty_%": uncertainties[2] / r_map * 100,
        "runtime_sec": time.time() - start,
    }

    return result


# -----------------------
# Main execution
# -----------------------
if __name__ == "__main__":
    print(f"Detected {os.cpu_count()} CPU cores")
    print(f"Starting {N_RUNS} parallel MCMC runs...\n")

    start_total = time.time()

    args_list = [(i, s0_eval[i], r_eval[i]) for i in range(N_RUNS)]

    completed = 0

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [executor.submit(single_run, args) for args in args_list]

        for future in as_completed(futures):
            result = future.result()

            # Append immediately so you can inspect file while running
            df = pd.DataFrame([result])
            df.to_csv(
                OUTPUT_PATH,
                mode="a",
                header=not os.path.exists(OUTPUT_PATH),
                index=False,
            )

            completed += 1
            elapsed = time.time() - start_total
            avg_time = elapsed / completed
            remaining = avg_time * (N_RUNS - completed)

            print(
                f"[{completed}/{N_RUNS}] "
                f"Run {result['run_id']} finished in {result['runtime_sec']:.1f}s | "
                f"Elapsed: {elapsed / 60:.1f} min | "
                f"ETA: {remaining / 60:.1f} min"
            )

    print("\nAll runs completed.")
    print(f"Total time: {(time.time() - start_total) / 60:.2f} minutes")
