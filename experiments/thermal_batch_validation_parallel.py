import numpy as np

from bipad import (
    desorption_config,
    generate_synthetic_profile_case,
    run_parallel_validation,
    sample_log_uniform_parameters,
)

if __name__ == "__main__":
    N_RUNS = 200

    print(f"Generating {N_RUNS} validation cases ...")
    bounds = {
        "s0": (1e-6, 1e-2),
        "k": (1e-3, 1e1),
        "d0": (1e-8, 1e-3),
    }
    config = desorption_config(bounds)

    print("Sampling ground truth parameters for synthetic cases ...")
    truths = sample_log_uniform_parameters(
        N_RUNS,
        bounds,
        constraint=config.get("constraint"),
        random_state=42,
    )

    print("Generating synthetic cases ...")
    cases = []
    for case_id, true_params in enumerate(truths):
        synthetic_case = generate_synthetic_profile_case(
            config=config,
            true_params=true_params,
            xi_obs=np.linspace(0.0, 1.0, 50),
            sigma_noise=0.03,
            physics_grid_size=250,
            random_state=case_id,
            metadata={"source": "synthetic"},
        )
        synthetic_case.update(
            {
                "case_id": case_id,
                "nwalkers": 64,
                "nsteps": 4000,
                "burn_frac": 0.25,
            }
        )
        cases.append(synthetic_case)

    print(
        f"Prepared {len(cases)} validation cases, now running inference in parallel..."
    )
    rows = run_parallel_validation(
        cases,
        output_path="output/batch_validation_results.csv",
    )

    print(f"Finished {len(rows)} validation runs.")
