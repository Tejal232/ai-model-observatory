"""Maximum Mean Discrepancy two-sample test with a permutation null (torch).

MMD with a Gaussian/Laplacian kernel mixture detects *multivariate* drift
(covariance/correlation changes) that marginal tests (PSI/KS per feature)
miss. We compute the biased MMD^2 statistic and calibrate its null by
permuting sample labels (Gretton et al., kernel two-sample test). p-value =
(1 + #{perm >= obs}) / (1 + n_perm).

Cost note: O(m^2) kernel matrix; caller subsamples to mmd_sample_size so the
worker tick stays bounded. torch keeps this on the project's declared stack
and allows future embedding-space drift by swapping X for encoder outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MmdResult:
    statistic: float
    p_value: float
    fired: bool


def _kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gaussian + Laplacian mixture, bandwidth from the median heuristic."""
    d = torch.cdist(x, y) ** 2
    med = d.median().clamp_min(1e-6)
    return torch.exp(-d / med) + torch.exp(-d.sqrt() / med.sqrt())


def mmd_two_sample(
    reference: np.ndarray,
    current: np.ndarray,
    n_permutations: int = 200,
    alpha: float = 0.01,
    seed: int = 0,
) -> MmdResult:
    ref = torch.as_tensor(np.atleast_2d(reference), dtype=torch.float64)
    cur = torch.as_tensor(np.atleast_2d(current), dtype=torch.float64)
    n, m = ref.shape[0], cur.shape[0]
    if n < 2 or m < 2:
        raise ValueError("MMD needs at least two samples per group")

    kxx, kyy, kxy = _kernel(ref, ref), _kernel(cur, cur), _kernel(ref, cur)
    obs = float(kxx.mean() + kyy.mean() - 2 * kxy.mean())

    # Permutation null: shuffle the concatenated block labels, recompute MMD^2.
    z = torch.cat([ref, cur], dim=0)
    kzz = _kernel(z, z)
    gen = torch.Generator().manual_seed(seed)
    count = 0
    for _ in range(n_permutations):
        perm = torch.randperm(n + m, generator=gen)
        a, b = perm[:n], perm[n:]
        stat = float(kzz[a][:, a].mean() + kzz[b][:, b].mean() - 2 * kzz[a][:, b].mean())
        count += int(stat >= obs)
    p_value = (1 + count) / (1 + n_permutations)
    return MmdResult(statistic=obs, p_value=p_value, fired=p_value < alpha)
