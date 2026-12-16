"""Common utilities for diffusion models."""
import numpy as np


def get_betas(schedule_type, b_start, b_end, time_num):
    """Generate beta schedule for DDPM.

    Args:
        schedule_type: one of 'linear', 'warm0.1', 'warm0.2', 'warm0.5'.
        b_start: starting beta value.
        b_end: ending beta value.
        time_num: number of diffusion timesteps.

    Returns:
        np.ndarray of shape (time_num,) containing beta values.
    """
    if schedule_type == 'linear':
        betas = np.linspace(b_start, b_end, time_num)
    elif schedule_type == 'warm0.1':
        betas = b_end * np.ones(time_num, dtype=np.float64)
        warmup_time = int(time_num * 0.1)
        betas[:warmup_time] = np.linspace(b_start, b_end, warmup_time, dtype=np.float64)
    elif schedule_type == 'warm0.2':
        betas = b_end * np.ones(time_num, dtype=np.float64)
        warmup_time = int(time_num * 0.2)
        betas[:warmup_time] = np.linspace(b_start, b_end, warmup_time, dtype=np.float64)
    elif schedule_type == 'warm0.5':
        betas = b_end * np.ones(time_num, dtype=np.float64)
        warmup_time = int(time_num * 0.5)
        betas[:warmup_time] = np.linspace(b_start, b_end, warmup_time, dtype=np.float64)
    else:
        raise NotImplementedError(schedule_type)
    return betas
