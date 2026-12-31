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


def _kernel_matrix(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gram matrix for the pooled sample under ONE bandwidth (median heuristic).

    A single kernel is not a detail: biased MMD^2 = ||mean_embedding(P) -
    mean_embedding(Q)||^2 only holds when every term uses the same k, and the
    permutation null is only a null if it scores the same k.
    """
    d = torch.cdist(z, z) ** 2
    off_diag = d[~torch.eye(d.shape[0], dtype=torch.bool, device=d.device)]
    med = off_diag.median().clamp_min(1e-6)
    return torch.exp(-d / med) + torch.exp(-d.sqrt() / med.sqrt()), med


def _block_mmd2(kzz: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> float:
    return float(kzz[a][:, a].mean() + kzz[b][:, b].mean() - 2 * kzz[a][:, b].mean())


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

    z = torch.cat([ref, cur], dim=0)
    kzz, _ = _kernel_matrix(z)
    obs = _block_mmd2(kzz, torch.arange(n), torch.arange(n, n + m))

    # Permutation null: shuffle the concatenated block labels, recompute MMD^2
    # against the same Gram matrix.
    gen = torch.Generator().manual_seed(seed)
    count = 0
    for _ in range(n_permutations):
        perm = torch.randperm(n + m, generator=gen)
        count += int(_block_mmd2(kzz, perm[:n], perm[n:]) >= obs)
    p_value = (1 + count) / (1 + n_permutations)
    # "<=", not "<": the plus-one estimator's smallest attainable p IS 1/(1+n_perm),
    # so a strict less-than makes the test un-fireable whenever alpha equals that floor.
    return MmdResult(statistic=obs, p_value=p_value, fired=p_value <= alpha)
