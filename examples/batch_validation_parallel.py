"""Parallel batch validation of synthetic paired-profile cases.

Demonstrates large-scale synthetic validation workflow: generates 20 synthetic
paired-profile cases with known truth parameters, runs MCMC inference in parallel,
and writes results to CSV for posterior analysis.
"""

import numpy as np

from bipad import (
    generate_synthetic_paired_profile_case,
    make_config,
    run_parallel_validation,
    sample_log_uniform_parameters,
)

N_RUNS = 20

config = make_config(
    names=["s0", "k", "r"],
    bounds={
        "s0": (1e-6, 1e-2),
        "k": (1e-3, 1e1),
        "r": (1e-12, 1e-4),
    },
)

truths = sample_log_uniform_parameters(
    N_RUNS,
    {
        "s0": (1e-6, 1e-2),
        "k": (1e-3, 1e1),
        "r": (1e-12, 1e-4),
    },
    random_state=42,
)

cases = []
for case_id, true_params in enumerate(truths):
    synthetic_case = generate_synthetic_paired_profile_case(
        config=config,
        true_params=true_params,
        xi_obs=np.linspace(0.0, 1.0, 50),
        dose_ratio=2.0,
        sigma_noise=0.03,
        random_state=case_id,
        metadata={"source": "synthetic"},
    )
    synthetic_case.update(
        {
            "case_id": case_id,
            "nwalkers": 32,
            "nsteps": 500,
            "burn_frac": 0.25,
        }
    )
    cases.append(synthetic_case)

rows = run_parallel_validation(
    cases,
    output_path="batch_validation_results.csv",
)

print(f"Finished {len(rows)} validation runs.")
