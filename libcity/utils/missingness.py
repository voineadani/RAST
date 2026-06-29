import torch
import numpy as np
import logging

_logger = logging.getLogger()


def forward_fill_impute(x, mask, fallback=0.0):
    """
    Forward-fill imputation along the time axis (dim=1).

    fallback=0.0 because missingness is applied after StandardScaler normalization;
    0.0 corresponds to the training-set mean in normalized space.

    Args:
        x:        torch.Tensor (B, T, N, F), already cloned by caller
        mask:     bool tensor same shape, True where missing
        fallback: scalar fill value for positions at t=0 with no prior value

    Returns:
        x with missing positions filled in-place (same device and dtype as input)
    """
    # Step 1: t=0 has no predecessor — use fallback
    x[:, 0] = torch.where(mask[:, 0], torch.full_like(x[:, 0], fallback), x[:, 0])
    # Step 2: propagate last valid value forward for t=1..T-1
    for t in range(1, x.shape[1]):
        x[:, t] = torch.where(mask[:, t], x[:, t - 1], x[:, t])
    return x


def apply_random_point_missingness(x, rate, generator):
    """
    Randomly mask individual values across all (B, T, N, F) dimensions.

    Args:
        x:         torch.Tensor (B, T, N, F)
        rate:      fraction of values to mark as missing
        generator: torch.Generator persisted across batches (on x.device)

    Returns:
        (x_imputed, mask)  —  mask is bool, True where missing
    """
    mask = (torch.rand(x.shape, generator=generator) < rate).to(x.device)
    x_imputed = forward_fill_impute(x.clone(), mask)
    return x_imputed, mask


def apply_sensor_block_missingness(x, rate, generator, min_block_len=2, max_block_len=6):
    """
    Mask contiguous temporal blocks for randomly selected sensors.

    For each sample, repeatedly:
      - pick a random sensor
      - pick a block length in [min_block_len, max_block_len], capped at T
      - pick a valid start time
      - mark x[b, start:start+block_len, sensor, :] as missing
    until the cumulative missing count >= rate * T * N * F.

    This is NOT all sensors missing at the same timestamp, and NOT entire
    sensors removed for all input steps.

    Args:
        x:             torch.Tensor (B, T, N, F)
        rate:          target fraction of (T*N*F) values missing per sample
        generator:     torch.Generator persisted across batches
        min_block_len: minimum temporal block length
        max_block_len: maximum temporal block length (capped at T)

    Returns:
        (x_imputed, mask)  —  mask is bool, True where missing
    """
    B, T, N, F = x.shape
    budget = int(round(rate * T * N * F))

    masks = []
    for _ in range(B):
        mask_b = torch.zeros(T, N, F, dtype=torch.bool)
        while mask_b.sum().item() < budget:
            sensor = torch.randint(0, N, (1,), generator=generator).item()
            bl = torch.randint(min_block_len, max_block_len + 1, (1,), generator=generator).item()
            bl = min(bl, T)
            start = torch.randint(0, max(1, T - bl + 1), (1,), generator=generator).item()
            mask_b[start:start + bl, sensor, :] = True
        masks.append(mask_b)

    mask = torch.stack(masks, dim=0).to(x.device)  # (B, T, N, F)
    x_imputed = forward_fill_impute(x.clone(), mask)
    return x_imputed, mask


def apply_missingness(x, missing_type, rate, generator, fallback=0.0,
                      return_mask=False):
    """
    Apply the requested missingness regime to x.

    If rate <= 0 or missing_type == 'none', x is returned unchanged (no copy).
    Logs the actual achieved missing rate at DEBUG level.

    Args:
        x:            torch.Tensor (B, T, N, F)
        missing_type: 'random_point' | 'sensor_block' | 'none'
        rate:         target fraction of missing values
        generator:    torch.Generator persisted in the executor (seeded once)
        fallback:     value used when forward-fill has no prior value (default 0.0 = normalized mean)
        return_mask:  if True, also return the boolean missingness mask
                      (True where missing). When no missingness is applied the
                      returned mask is all-False with the same shape as x.

    Returns:
        x_imputed, or (x_imputed, mask) if return_mask=True.
        x is returned unchanged when no missingness is applied.
    """
    if rate <= 0 or missing_type == 'none':
        if return_mask:
            return x, torch.zeros_like(x, dtype=torch.bool)
        return x

    if missing_type == 'random_point':
        x_imputed, mask = apply_random_point_missingness(x, rate, generator)
    elif missing_type == 'sensor_block':
        x_imputed, mask = apply_sensor_block_missingness(x, rate, generator)
    else:
        raise ValueError(f'Unknown missing_type: {missing_type!r}. '
                         f'Choose from random_point, sensor_block, none.')

    actual_rate = mask.float().mean().item()
    _logger.debug(
        f'apply_missingness: type={missing_type}, target={rate:.3f}, actual={actual_rate:.3f}'
    )
    if return_mask:
        return x_imputed, mask
    return x_imputed


def augment_channel0_missingness(x, output_dim, aug_rates=(0.1, 0.2, 0.4),
                                 aug_block_ratio=0.5, aug_min_block=2):
    """Train-time augmentation: corrupt only the leading ``output_dim`` value
    channel(s) of ``x`` with random-point or sensor-block missingness, then
    forward-fill (leading gaps -> 0.0 = normalized mean); return ``x_aug``.

    This is the exact augmentation RAST and STAEformer+aug are trained with,
    factored out so the strongest graph baselines (BiTGraph, GWNET, AGCRN) can be
    given the SAME corruption distribution as a reviewer control. Only the speed
    channel is corrupted, matching the executor's test-time injection on
    ``batch['X'][..., :output_dim]``; no observed-mask channel is produced.
    """
    b, t, n, _ = x.shape
    vd = output_dim
    rate = float(np.random.choice(list(aug_rates)))
    if np.random.rand() < aug_block_ratio:
        block_len = int(np.random.randint(aug_min_block, t + 1))
        sensor_frac = min(1.0, rate * t / block_len)
        sensors = torch.rand(b, n, device=x.device) < sensor_frac
        starts = torch.randint(0, t - block_len + 1, (b, n), device=x.device)
        t_idx = torch.arange(t, device=x.device).view(1, t, 1)
        in_block = ((t_idx >= starts.unsqueeze(1))
                    & (t_idx < (starts + block_len).unsqueeze(1)))
        drop = in_block & sensors.unsqueeze(1)
    else:
        drop = torch.rand(b, t, n, device=x.device) < rate
    keep = ~drop

    values = x[..., :vd].clone()
    filled = torch.zeros_like(values)
    last = torch.zeros(b, n, vd, device=x.device)
    has_last = torch.zeros(b, n, 1, dtype=torch.bool, device=x.device)
    for step in range(t):
        k = keep[:, step].unsqueeze(-1)
        cur = values[:, step]
        last = torch.where(k, cur, last)
        has_last = has_last | k
        filled[:, step] = torch.where(k | has_last, last, torch.zeros_like(cur))
    x_aug = x.clone()
    x_aug[..., :vd] = filled
    return x_aug
