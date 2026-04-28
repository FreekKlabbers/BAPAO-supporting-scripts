import math
import pickle

import numpy as np


def uniform_log_sample(low, high, rng=None, size=None):
    """
    Generate samples from a uniform distribution in log-space.

    Parameters:
    low (float): The lower bound of the distribution (must be > 0).
    high (float): The upper bound of the distribution (must be > low).
    rng (np.random.Generator, optional): The random number generator to use.
    size (int or tuple of ints, optional): The number of samples to generate.
                                           If None, a single sample is returned.

    Returns:
    np.ndarray or float: Samples drawn from the uniform log-space distribution.
    """
    if low <= 0 or high <= low:
        raise ValueError("Low must be > 0 and high must be > low.")

    log_low = math.log(low)
    log_high = math.log(high)

    samples = (
        rng.uniform(log_low, log_high, size)
        if rng is not None
        else np.random.uniform(log_low, log_high, size)
    )

    return np.exp(samples)


def add_and_dump(filename, data_list):
    """
    Find a pickle file, open it, load the data, append new data to it, and dump it back.
    """
    try:
        with open(filename, "rb") as f:
            existing_data = pickle.load(f)
    except (FileNotFoundError, EOFError):
        existing_data = []
    existing_data.extend(data_list)
    with open(filename, "wb") as f:
        pickle.dump(existing_data, f)
