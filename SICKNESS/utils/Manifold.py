from __future__ import annotations
from typing import Protocol, Union, TypeVar
import torch
import numpy as np
import inspect

T = TypeVar('T', bound=torch.Tensor)
A = TypeVar('A', bound=np.ndarray)


class GaussianManifold:

    def __init__(
        self,
        mu: Union[T, A],
        sigma: Union[T, A] = None,
        L: Union[T, A] = None,
        eps: float = 0.01,
        normalize_trace: bool = True
    ):
        self.mu = mu
        self.eps = eps
        self.is_torch = isinstance(mu, torch.Tensor)
        self.normalize_trace = normalize_trace

        self.dim = mu.shape[-1]
        if L is not None:
            self.L = L.clone() if self.is_torch else L.copy()
        elif sigma is not None:
            if self.is_torch:
                self.L = torch.linalg.cholesky(sigma + eps * torch.eye(self.dim, device=sigma.device))
            else:
                self.L = np.linalg.cholesky(sigma + eps * np.eye(self.dim))
        else:
            if self.is_torch:
                self.L = torch.eye(self.dim, device=mu.device).expand(*mu.shape[:-1], self.dim, self.dim).clone()
            else:
                self.L = np.eye(self.dim)

        if self.is_torch:
            diag_mask = torch.eye(self.dim, device=self.L.device, dtype=torch.bool)
            self.L = self.L + diag_mask.float() * np.sqrt(eps)
        else:
            self.L = self.L + np.eye(self.dim) * np.sqrt(eps)

        if normalize_trace:
            if self.is_torch:
                trace_sigma = (self.L ** 2).sum(dim=(-2, -1), keepdim=True)
                scale = torch.sqrt(self.dim / (trace_sigma.squeeze(-1).squeeze(-1) + eps))
                while len(scale.shape) < len(self.L.shape):
                    scale = scale.unsqueeze(-1)
                self.L = self.L * scale
            else:
                trace_sigma = np.sum(self.L ** 2)
                scale = np.sqrt(self.dim / (trace_sigma + eps))
                self.L = self.L * scale

        self._cache_computed = False
        self._sigma_cache = None
        self.sigma_inv = None
        self.logdet = None

    @property
    def sigma(self) -> Union[T, A]:

        stack = inspect.stack()
        if len(stack) > 1:
            caller_frame = stack[1]
            caller_file = caller_frame.filename.split('/')[-1]
            caller_line = caller_frame.lineno
            caller_func = caller_frame.function
            print(f">>> Warning: sigma accessed (not L) - Check if necessary!")
            print(f"    Called by: {caller_func}() in {caller_file}:{caller_line}")
            if len(stack) > 2:
                print(f"    Call chain:")
                for i in range(1, min(4, len(stack))):
                    frame = stack[i]
                    file = frame.filename.split('/')[-1]
                    print(f"      [{i}] {frame.function}() at {file}:{frame.lineno}")
        if self._sigma_cache is not None:
            return self._sigma_cache

        if self.is_torch:
            self._sigma_cache = self.L @ self.L.transpose(-1, -2)
        else:
            self._sigma_cache = self.L @ self.L.T

        return self._sigma_cache

    def _compute_cache(self):
        if self._cache_computed:
            return

        if self.is_torch:
            self.sigma_inv = torch.linalg.inv(self.sigma)
            self.logdet = 2 * torch.sum(torch.log(torch.diagonal(self.L, dim1=-2, dim2=-1)), dim=-1)
        else:
            self.sigma_inv = np.linalg.inv(self.sigma)
            self.logdet = 2 * np.sum(np.log(np.diagonal(self.L)))

        self._cache_computed = True

    def to_representation(self) -> Union[T, A]:

        if self.is_torch:
            indices = torch.tril_indices(self.dim, self.dim, device=self.L.device)
            L_flat = self.L[..., indices[0], indices[1]]
            return torch.cat([self.mu, L_flat], dim=-1)
        else:
            tril_indices = np.tril_indices(self.dim)
            L_flat = self.L[..., tril_indices[0], tril_indices[1]]
            return np.concatenate([self.mu, L_flat], axis=-1)

    def mahalanobis_distance(self, x: Union[T, A]) -> Union[T, A]:
        self._compute_cache()
        diff = x - self.mu

        return torch.sqrt(torch.sum(diff * (diff @ self.sigma_inv), dim=-1))

    def sample(self, n_samples: int = 1) -> Union[T, A]:

        noise = torch.randn(n_samples, self.dim, device=self.mu.device, dtype=self.mu.dtype)
        return self.mu + (noise @ self.L.transpose(-1, -2))

    def reparameterize(self) -> Union[T, A]:

        if self.is_torch:
            epsilon = torch.randn_like(self.mu)
            z = self.mu + (self.L @ epsilon.unsqueeze(-1)).squeeze(-1)
            return z
        else:
            epsilon = np.random.randn(*self.mu.shape)
            z = self.mu + (self.L @ epsilon[..., np.newaxis]).squeeze(-1)
            return z

    def detach(self) -> GaussianManifold:
        detached = GaussianManifold(
            mu=self.mu.detach(),
            L=self.L.detach(),
            eps=self.eps
        )
        return detached

    def clear_cache(self):
        self._sigma_cache = None
        self.sigma_inv = None
        self.logdet = None
        self._cache_computed = False

    def reduce_memory(self):
        self.clear_cache()

    def to(self, device):
        self.mu = self.mu.to(device)
        self.L = self.L.to(device)

        if self._sigma_cache is not None:
            self._sigma_cache = self._sigma_cache.to(device)
        if self.sigma_inv is not None:
            self.sigma_inv = self.sigma_inv.to(device)
        return self
