"""Unified full-batch optimizer suite for Edge of Stability research.

Supports:
  - gd
  - signgd_unscaled
  - signgd_scaled
  - rmsprop
  - muon_unscaled
  - muon_scaled
  - shampoo_1s_left
  - shampoo_1s_right
  - shampoo_1s          (auto: Left if m <= n else Right)
  - shampoo_2s
  - soap
  - hyperball_gd        (stretch)
  - hyperball_muon      (stretch)

All matrix spectral operations (SVD, eigh) are performed in float64 for exact
geometric fidelity. No Newton-Schulz approximations are ever used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import torch


OPTIMIZER_NAMES = (
    "gd",
    "signgd_unscaled",
    "signgd_scaled",
    "rmsprop",
    "muon_unscaled",
    "muon_scaled",
    "shampoo_1s_left",
    "shampoo_1s_right",
    "shampoo_1s",
    "shampoo_2s",
    "soap",
    "hyperball_gd",
    "hyperball_muon",
)

MATRIX_OPTIMIZERS = {
    "muon_unscaled",
    "muon_scaled",
    "shampoo_1s_left",
    "shampoo_1s_right",
    "shampoo_1s",
    "shampoo_2s",
    "soap",
    "hyperball_gd",
    "hyperball_muon",
}


def _default_eps(dtype: torch.dtype) -> float:
    return 1e-12 if dtype == torch.float64 else 1e-8


def _to_2d(t: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    orig_shape = tuple(t.shape)
    if t.ndim == 2:
        return t, orig_shape
    if t.ndim > 2:
        return t.reshape(t.shape[0], -1), orig_shape
    return t, orig_shape


def _sym_matrix_power(mat: torch.Tensor, power: float, eps: float) -> torch.Tensor:
    """Compute (mat + eps * I)^power using exact float64 eigh."""
    m64 = mat.to(torch.float64)
    m64 = 0.5 * (m64 + m64.T)
    evals, evecs = torch.linalg.eigh(m64)
    evals = torch.clamp(evals, min=0.0) + eps
    pow_evals = evals.pow(power)
    return (evecs * pow_evals.unsqueeze(0)) @ evecs.T


def _exact_polar(mat: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Compute exact polar factor U V^T and nuclear norm via float64 reduced SVD."""
    m64 = mat.to(torch.float64)
    U, S, Vh = torch.linalg.svd(m64, full_matrices=False)
    # Zero out numerically zero singular directions to avoid arbitrary orthogonal noise
    # while keeping full-rank matrices exact.
    if S.numel() > 0:
        tol = max(m64.shape) * torch.finfo(torch.float64).eps * S[0].item()
        mask = (S > tol).to(torch.float64)
        polar = (U * mask.unsqueeze(0)) @ Vh
        nuc_norm = float(S.sum().item())
    else:
        polar = torch.zeros_like(m64)
        nuc_norm = 0.0
    return polar, nuc_norm


@dataclass
class OptimizerConfig:
    name: str
    lr: float
    beta1: float = 0.0
    beta2: float = 0.99
    eps: Optional[float] = None
    soap_refresh: int = 1
    fallback_1d_beta2: float = 0.99


class PreconditionedOptimizer:
    """Deterministic full-batch optimizer exposing exact P_t^{-1} and P_t^{-1/2}."""

    def __init__(self, params: List[torch.nn.Parameter], config: OptimizerConfig):
        self.params: List[torch.nn.Parameter] = [p for p in params if p.requires_grad]
        self.config = config
        if config.name not in OPTIMIZER_NAMES:
            raise ValueError(f"Unknown optimizer '{config.name}'. Valid: {OPTIMIZER_NAMES}")

        self.step_count: int = 0
        self.state: List[Dict[str, object]] = []
        self.fallback_1d_indices: List[int] = []

        for idx, p in enumerate(self.params):
            eps = config.eps if config.eps is not None else _default_eps(p.dtype)
            st: Dict[str, object] = {
                "eps": eps,
                "is_matrix": p.ndim >= 2,
                "orig_shape": tuple(p.shape),
                "m": None,
                "v": None,
                "L": None,
                "R": None,
                "QL": None,
                "QR": None,
                "soap_v": None,
                # Cached linear operators for P_t^{-1} and P_t^{-1/2} in float64
                "op": None,
            }
            if p.ndim >= 2 and config.name in ("hyperball_gd", "hyperball_muon"):
                mat2d, _ = _to_2d(p.detach().to(torch.float64))
                st["R0"] = float(torch.linalg.norm(mat2d, ord="fro").item())
            if p.ndim < 2 and config.name in MATRIX_OPTIMIZERS:
                self.fallback_1d_indices.append(idx)
            self.state.append(st)

    @property
    def lr(self) -> float:
        return self.config.lr

    def has_preconditioner_state(self) -> bool:
        return self.step_count > 0

    def _get_effective_1d_mode(self) -> str:
        name = self.config.name
        if name == "gd":
            return "gd"
        if name == "signgd_unscaled":
            return "signgd_unscaled"
        if name == "signgd_scaled":
            return "signgd_scaled"
        if name == "rmsprop":
            return "rmsprop"
        if name == "hyperball_gd":
            return "gd"
        # For Muon / Shampoo / SOAP / Hyperball-Muon, 1D params fall back to RMSProp
        return "rmsprop"

    def _apply_op_single(
        self, op: Optional[Dict[str, object]], v: torch.Tensor, half: bool
    ) -> torch.Tensor:
        """Apply cached P_t^{-1} (half=False) or P_t^{-1/2} (half=True) to tensor v in float64."""
        v64 = v.to(torch.float64)
        if op is None:
            return v64
        kind = op["kind"]
        if kind == "identity":
            return v64
        if kind == "scale":
            s = op["scale_half"] if half else op["scale"]
            return v64 * s
        if kind == "diag":
            d = op["inv_sqrt"] if half else op["inv"]
            return v64 * d
        if kind == "left":
            mat, orig = _to_2d(v64)
            M = op["L_inv_sqrt"] if half else op["L_inv"]
            out = M @ mat
            return out.reshape(orig)
        if kind == "right":
            mat, orig = _to_2d(v64)
            M = op["R_inv_sqrt"] if half else op["R_inv"]
            out = mat @ M
            return out.reshape(orig)
        if kind == "twosided":
            mat, orig = _to_2d(v64)
            ML = op["L_inv_sqrt"] if half else op["L_inv"]
            MR = op["R_inv_sqrt"] if half else op["R_inv"]
            scale = op.get("scale_half", 1.0) if half else op.get("scale", 1.0)
            out = (ML @ mat @ MR) * scale
            return out.reshape(orig)
        if kind == "soap":
            mat, orig = _to_2d(v64)
            QL = op["QL"]
            QR = op["QR"]
            D = op["D_inv_sqrt"] if half else op["D_inv"]
            rot = QL.T @ mat @ QR
            out = QL @ (rot * D) @ QR.T
            return out.reshape(orig)
        raise ValueError(f"Unknown operator kind: {kind}")

    def apply_precond_inv(self, vecs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Apply P_t^{-1} to a list of tensors (returns float64 tensors)."""
        return [
            self._apply_op_single(st["op"], v, half=False)
            for st, v in zip(self.state, vecs)
        ]

    def apply_precond_inv_sqrt(self, vecs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Apply symmetric P_t^{-1/2} to a list of tensors (returns float64 tensors)."""
        return [
            self._apply_op_single(st["op"], v, half=True)
            for st, v in zip(self.state, vecs)
        ]

    def get_matrix_factors(self) -> List[Optional[Dict[str, torch.Tensor]]]:
        """Return bias-corrected L_hat / R_hat matrices for Shampoo/SOAP diagnostics."""
        out: List[Optional[Dict[str, torch.Tensor]]] = []
        t = self.step_count
        if t == 0:
            return [None for _ in self.state]
        b2 = self.config.beta2
        bc2 = 1.0 - (b2 ** t) if b2 > 0.0 else 1.0
        for st in self.state:
            d: Dict[str, torch.Tensor] = {}
            if st["L"] is not None:
                d["L_hat"] = st["L"] / bc2
            if st["R"] is not None:
                d["R_hat"] = st["R"] / bc2
            out.append(d if d else None)
        return out

    def prepare_update(self, grads: List[torch.Tensor]) -> List[torch.Tensor]:
        """Update internal states from grads, build P_t operators, and return u_t.

        Does NOT modify self.params; call apply_update(u_list) afterwards.
        """
        t = self.step_count + 1
        cfg = self.config
        b1 = cfg.beta1
        b2 = cfg.beta2

        # Step 1: Optional bias-corrected momentum applied before preconditioning/normalization
        eff_grads: List[torch.Tensor] = []
        for st, g in zip(self.state, grads):
            g64 = g.detach().to(torch.float64)
            if b1 > 0.0:
                if st["m"] is None:
                    st["m"] = (1.0 - b1) * g64
                else:
                    st["m"] = b1 * st["m"] + (1.0 - b1) * g64
                bc1 = 1.0 - (b1 ** t)
                eff_grads.append(st["m"] / bc1)
            else:
                eff_grads.append(g64)

        # Global L1 norm for SignGD-Scaled
        global_l1 = sum(float(eg.abs().sum().item()) for eg in eff_grads)

        updates: List[torch.Tensor] = []
        for idx, (p, st, eg) in enumerate(zip(self.params, self.state, eff_grads)):
            eps: float = st["eps"]
            is_mat: bool = st["is_matrix"]
            name = cfg.name

            if not is_mat:
                mode = self._get_effective_1d_mode()
                b2_1d = b2 if name == "rmsprop" else cfg.fallback_1d_beta2
                u64, op = self._compute_1d_update(mode, eg, st, t, b2_1d, eps, global_l1)
            else:
                u64, op = self._compute_2d_update(name, eg, st, t, b2, eps, global_l1)

            st["op"] = op
            updates.append(u64.to(dtype=p.dtype, device=p.device))

        self.step_count = t
        return updates

    def _compute_1d_update(
        self,
        mode: str,
        eg: torch.Tensor,
        st: Dict[str, object],
        t: int,
        b2: float,
        eps: float,
        global_l1: float,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        if mode == "gd":
            return eg, {"kind": "identity"}
        if mode == "signgd_unscaled":
            u = torch.sign(eg)
            inv = 1.0 / (eg.abs() + eps)
            return u, {"kind": "diag", "inv": inv, "inv_sqrt": torch.sqrt(inv)}
        if mode == "signgd_scaled":
            u = global_l1 * torch.sign(eg)
            inv = global_l1 / (eg.abs() + eps)
            return u, {"kind": "diag", "inv": inv, "inv_sqrt": torch.sqrt(inv)}
        if mode == "rmsprop":
            if st["v"] is None or b2 == 0.0:
                st["v"] = (1.0 - b2) * (eg * eg)
            else:
                st["v"] = b2 * st["v"] + (1.0 - b2) * (eg * eg)
            bc2 = 1.0 - (b2 ** t) if b2 > 0.0 else 1.0
            v_hat = st["v"] / bc2
            inv = 1.0 / (torch.sqrt(v_hat) + eps)
            u = eg * inv
            return u, {"kind": "diag", "inv": inv, "inv_sqrt": torch.sqrt(inv)}
        raise ValueError(f"Unsupported 1D mode: {mode}")

    def _compute_2d_update(
        self,
        name: str,
        eg: torch.Tensor,
        st: Dict[str, object],
        t: int,
        b2: float,
        eps: float,
        global_l1: float,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        if name in ("gd", "signgd_unscaled", "signgd_scaled", "rmsprop"):
            return self._compute_1d_update(name, eg, st, t, b2, eps, global_l1)

        G, orig = _to_2d(eg)
        m, n = G.shape

        if name == "muon_unscaled":
            polar, _ = _exact_polar(G)
            # Instantaneous symmetric preconditioner matching Shampoo-2S at beta2=0
            L_inst = G @ G.T
            R_inst = G.T @ G
            op = {
                "kind": "twosided",
                "L_inv": _sym_matrix_power(L_inst, -0.25, eps),
                "R_inv": _sym_matrix_power(R_inst, -0.25, eps),
                "L_inv_sqrt": _sym_matrix_power(L_inst, -0.125, eps),
                "R_inv_sqrt": _sym_matrix_power(R_inst, -0.125, eps),
                "scale": 1.0,
                "scale_half": 1.0,
            }
            return polar.reshape(orig), op

        if name == "muon_scaled":
            polar, nuc = _exact_polar(G)
            L_inst = G @ G.T
            R_inst = G.T @ G
            op = {
                "kind": "twosided",
                "L_inv": _sym_matrix_power(L_inst, -0.25, eps),
                "R_inv": _sym_matrix_power(R_inst, -0.25, eps),
                "L_inv_sqrt": _sym_matrix_power(L_inst, -0.125, eps),
                "R_inv_sqrt": _sym_matrix_power(R_inst, -0.125, eps),
                "scale": nuc,
                "scale_half": math.sqrt(max(nuc, 0.0)),
            }
            return (nuc * polar).reshape(orig), op

        if name in ("shampoo_1s", "shampoo_1s_left", "shampoo_1s_right"):
            side = (
                "left"
                if name == "shampoo_1s_left"
                else ("right" if name == "shampoo_1s_right" else ("left" if m <= n else "right"))
            )
            bc2 = 1.0 - (b2 ** t) if b2 > 0.0 else 1.0
            if side == "left":
                GGt = G @ G.T
                if st["L"] is None or b2 == 0.0:
                    st["L"] = (1.0 - b2) * GGt
                else:
                    st["L"] = b2 * st["L"] + (1.0 - b2) * GGt
                L_hat = st["L"] / bc2
                L_inv = _sym_matrix_power(L_hat, -0.5, eps)
                L_inv_sqrt = _sym_matrix_power(L_hat, -0.25, eps)
                u = L_inv @ G
                return u.reshape(orig), {
                    "kind": "left",
                    "L_inv": L_inv,
                    "L_inv_sqrt": L_inv_sqrt,
                }
            else:
                GtG = G.T @ G
                if st["R"] is None or b2 == 0.0:
                    st["R"] = (1.0 - b2) * GtG
                else:
                    st["R"] = b2 * st["R"] + (1.0 - b2) * GtG
                R_hat = st["R"] / bc2
                R_inv = _sym_matrix_power(R_hat, -0.5, eps)
                R_inv_sqrt = _sym_matrix_power(R_hat, -0.25, eps)
                u = G @ R_inv
                return u.reshape(orig), {
                    "kind": "right",
                    "R_inv": R_inv,
                    "R_inv_sqrt": R_inv_sqrt,
                }

        if name == "shampoo_2s":
            bc2 = 1.0 - (b2 ** t) if b2 > 0.0 else 1.0
            GGt = G @ G.T
            GtG = G.T @ G
            if st["L"] is None or b2 == 0.0:
                st["L"] = (1.0 - b2) * GGt
                st["R"] = (1.0 - b2) * GtG
            else:
                st["L"] = b2 * st["L"] + (1.0 - b2) * GGt
                st["R"] = b2 * st["R"] + (1.0 - b2) * GtG
            L_hat = st["L"] / bc2
            R_hat = st["R"] / bc2
            L_inv = _sym_matrix_power(L_hat, -0.25, eps)
            R_inv = _sym_matrix_power(R_hat, -0.25, eps)
            L_inv_sqrt = _sym_matrix_power(L_hat, -0.125, eps)
            R_inv_sqrt = _sym_matrix_power(R_hat, -0.125, eps)
            u = L_inv @ G @ R_inv
            return u.reshape(orig), {
                "kind": "twosided",
                "L_inv": L_inv,
                "R_inv": R_inv,
                "L_inv_sqrt": L_inv_sqrt,
                "R_inv_sqrt": R_inv_sqrt,
                "scale": 1.0,
                "scale_half": 1.0,
            }

        if name == "soap":
            bc2 = 1.0 - (b2 ** t) if b2 > 0.0 else 1.0
            GGt = G @ G.T
            GtG = G.T @ G
            if st["L"] is None or b2 == 0.0:
                st["L"] = (1.0 - b2) * GGt
                st["R"] = (1.0 - b2) * GtG
            else:
                st["L"] = b2 * st["L"] + (1.0 - b2) * GGt
                st["R"] = b2 * st["R"] + (1.0 - b2) * GtG
            L_hat = st["L"] / bc2
            R_hat = st["R"] / bc2

            refresh = max(1, int(self.config.soap_refresh))
            if st["QL"] is None or ((t - 1) % refresh == 0):
                _, QL = torch.linalg.eigh(0.5 * (L_hat + L_hat.T))
                _, QR = torch.linalg.eigh(0.5 * (R_hat + R_hat.T))
                st["QL"] = QL
                st["QR"] = QR
            QL = st["QL"]
            QR = st["QR"]

            G_rot = QL.T @ G @ QR
            if st["soap_v"] is None or b2 == 0.0:
                st["soap_v"] = (1.0 - b2) * (G_rot * G_rot)
            else:
                st["soap_v"] = b2 * st["soap_v"] + (1.0 - b2) * (G_rot * G_rot)
            V_hat = st["soap_v"] / bc2
            D_inv = 1.0 / (torch.sqrt(V_hat) + eps)
            D_inv_sqrt = torch.sqrt(D_inv)
            u = QL @ (G_rot * D_inv) @ QR.T
            return u.reshape(orig), {
                "kind": "soap",
                "QL": QL,
                "QR": QR,
                "D_inv": D_inv,
                "D_inv_sqrt": D_inv_sqrt,
            }

        if name in ("hyperball_gd", "hyperball_muon"):
            R0: float = st["R0"]
            if name == "hyperball_gd":
                base = G
            else:
                base, _ = _exact_polar(G)
            norm_base = float(torch.linalg.norm(base, ord="fro").item())
            u_hat = base / (norm_base + 1e-12)
            # Effective step vector before spherical retraction is R0 * u_hat
            u_eff = R0 * u_hat
            # Tangent-like scaling operator for diagnostics
            if name == "hyperball_gd":
                scale = R0 / (norm_base + 1e-12)
                op = {"kind": "scale", "scale": scale, "scale_half": math.sqrt(scale)}
            else:
                L_inst = G @ G.T
                R_inst = G.T @ G
                scale = R0 / (norm_base + 1e-12)
                op = {
                    "kind": "twosided",
                    "L_inv": _sym_matrix_power(L_inst, -0.25, eps),
                    "R_inv": _sym_matrix_power(R_inst, -0.25, eps),
                    "L_inv_sqrt": _sym_matrix_power(L_inst, -0.125, eps),
                    "R_inv_sqrt": _sym_matrix_power(R_inst, -0.125, eps),
                    "scale": scale,
                    "scale_half": math.sqrt(scale),
                }
            return u_eff.reshape(orig), op

        raise ValueError(f"Unsupported 2D optimizer: {name}")

    @torch.no_grad()
    def apply_update(self, updates: List[torch.Tensor]) -> None:
        """Apply w_{t+1} = w_t - lr * u_t (with spherical retraction for Hyperball)."""
        lr = self.config.lr
        is_hyperball = self.config.name in ("hyperball_gd", "hyperball_muon")
        for p, st, u in zip(self.params, self.state, updates):
            if is_hyperball and st["is_matrix"]:
                R0: float = st["R0"]
                w_new = p.data.to(torch.float64) - lr * u.to(torch.float64)
                mat, orig = _to_2d(w_new)
                nrm = float(torch.linalg.norm(mat, ord="fro").item())
                if nrm > 0.0:
                    mat = (R0 / nrm) * mat
                p.data.copy_(mat.reshape(orig).to(dtype=p.dtype, device=p.device))
            else:
                p.data.add_(u, alpha=-lr)

    def step(self, grads: List[torch.Tensor]) -> List[torch.Tensor]:
        updates = self.prepare_update(grads)
        self.apply_update(updates)
        return updates
