

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import TypeVar
from utils.Manifold import GaussianManifold


T = TypeVar("T", bound=torch.Tensor)
M = TypeVar("M", bound=GaussianManifold)


def _compute_logdet_from_L(L: T) -> T:
    L_diag = torch.diagonal(L, dim1=-2, dim2=-1)
    L_diag = torch.clamp(L_diag, min=1e-6)
    return 2.0 * torch.sum(torch.log(L_diag), dim=-1)


def _compute_directional_kl(
    L_from: T, L_to: T, mu_from: T, mu_to: T, logdet_from: T, logdet_to: T
) -> T:

    d = L_from.shape[-1]

    X = torch.linalg.solve_triangular(L_to, L_from, upper=False)
    trace_term = torch.sum(X**2, dim=(-2, -1))
    diff_mu = mu_to - mu_from
    y = torch.linalg.solve_triangular(L_to, diff_mu.unsqueeze(-1), upper=False).squeeze(
        -1
    )
    mahalanobis = torch.sum(y**2, dim=-1)
    kl = 0.5 * (logdet_to - logdet_from - d + trace_term + mahalanobis)
    return kl


def cal_sim_kl(m1: GaussianManifold, m2: GaussianManifold) -> T:
    L1, L2 = m1.L, m2.L
    mu1, mu2 = m1.mu, m2.mu
    logdet1 = _compute_logdet_from_L(L1)
    logdet2 = _compute_logdet_from_L(L2)
    kl_12 = _compute_directional_kl(L1, L2, mu1, mu2, logdet1, logdet2)
    kl_21 = _compute_directional_kl(L2, L1, mu2, mu1, logdet2, logdet1)
    kl_sym = 0.5 * (kl_12 + kl_21)
    return kl_sym.mean()


def build_lower_triangular(flat_params: Tensor, dim: int, eps: float = 0.01) -> Tensor:
    batch_shape = flat_params.shape[:-1]
    L = torch.zeros(
        *batch_shape, dim, dim, device=flat_params.device, dtype=flat_params.dtype
    )

    idx = 0
    for i in range(dim):
        for j in range(i + 1):
            L[..., i, j] = flat_params[..., idx] + (eps if i == j else 0)
            idx += 1

    return L


def flatten_lower_triangular(matrix: Tensor) -> Tensor:
    d = matrix.shape[-1]
    indices = torch.tril_indices(d, d, device=matrix.device)
    return matrix[..., indices[0], indices[1]]


def features_to_gaussian(
    features: Tensor, dim: int, eps: float = 0.01, normalize_trace: bool = True
) -> GaussianManifold:
    mu = features[..., :dim]
    L_flat = features[..., dim:]
    L = build_lower_triangular(L_flat, dim, eps)
    return GaussianManifold(mu=mu, L=L, eps=eps, normalize_trace=normalize_trace)


def gaussian_to_features(
    manifold: GaussianManifold, training: bool = True, mc_samples: int = 10
) -> Tensor:
    if training:
        return manifold.reparameterize()
    else:
        samples = []
        for _ in range(mc_samples):
            samples.append(manifold.reparameterize())
        samples_tensor = torch.stack(samples, dim=0)
        return samples_tensor.mean(dim=0)


def compute_expected_feature_dim(manifold_dim: int) -> int:
    return manifold_dim + manifold_dim * (manifold_dim + 1) // 2


class GaussianParameterHead(nn.Module):
    def __init__(self, manifold_dim: int, eps: float = 0.1):
        super().__init__()
        self.manifold_dim = manifold_dim
        self.eps = eps

        self.diag_indices = []
        self.offdiag_indices = []
        idx = 0
        for i in range(manifold_dim):
            for j in range(i + 1):
                if i == j:
                    self.diag_indices.append(manifold_dim + idx)
                else:
                    self.offdiag_indices.append(manifold_dim + idx)
                idx += 1
        self.diag_indices = torch.tensor(self.diag_indices, dtype=torch.long)
        self.offdiag_indices = (
            torch.tensor(self.offdiag_indices, dtype=torch.long)
            if self.offdiag_indices
            else torch.tensor([], dtype=torch.long)
        )

    def forward(self, x: Tensor) -> Tensor:
        diag_indices = self.diag_indices.to(x.device)
        offdiag_indices = self.offdiag_indices.to(x.device)
        mu = x[..., : self.manifold_dim]
        L_params = x[..., self.manifold_dim :]
        diag_mask = torch.zeros(L_params.shape[-1], dtype=torch.bool, device=x.device)
        diag_mask[diag_indices - self.manifold_dim] = True

        offdiag_mask = torch.zeros(
            L_params.shape[-1], dtype=torch.bool, device=x.device
        )
        if len(offdiag_indices) > 0:
            offdiag_mask[offdiag_indices - self.manifold_dim] = True
        diag_transformed = F.softplus(L_params) + self.eps
        offdiag_transformed = torch.tanh(L_params) * 0.1
        L_output = torch.zeros_like(L_params)
        L_output = torch.where(diag_mask, diag_transformed, L_output)
        if len(offdiag_indices) > 0:
            L_output = torch.where(offdiag_mask, offdiag_transformed, L_output)

        return torch.cat([mu, L_output], dim=-1)
