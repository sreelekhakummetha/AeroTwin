"""Custom PyTorch Physics-Informed Neural Network (PINN) architectures & GPU acceleration."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from backend.physics.pde import DEFAULT_CONFIG, TurbinePhysicsConfig


def get_optimal_device() -> torch.device:
    """Select CUDA > MPS > CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResidualTanhBlock(nn.Module):
    """Smooth residual MLP block with Tanh activation (infinitely differentiable for PDEs)."""

    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act = nn.Tanh()
        nn.init.xavier_normal_(self.fc1.weight, gain=nn.init.calculate_gain("tanh"))
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_normal_(self.fc2.weight, gain=0.5)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(self.act(self.fc1(h)))


class FourierFeatures(nn.Module):
    """Random Fourier Feature positional encoding for sharper spatial/temporal gradients."""

    def __init__(self, in_dim: int = 4, num_features: int = 16, sigma: float = 2.0, seed: int = 42):
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)
        B = torch.randn(in_dim, num_features, generator=gen) * sigma
        self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * np.pi * (x @ self.B)
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)


class AeroTwinPINN(nn.Module):
    """Forward & Inverse Physics-Informed Neural Network for 3D transient turbine blade heat transfer.

    Input:  coords = [x*, y*, z*, tau]  (dimensionless spatial & temporal coordinates)
    Output: theta(x*, y*, z*, tau)      (dimensionless temperature; T = T_ref + dT_ref * theta)

    Includes an optional smooth hard initial-condition ansatz:
        theta(x, y, z, tau) = (1 - exp(-gamma * tau)) * N(x, y, z, tau)
    which guarantees exact cold-soak satisfaction theta(x, y, z, 0) = 0 identically!
    """

    def __init__(
        self,
        hidden_width: int = 64,
        num_layers: int = 4,
        use_residual: bool = True,
        use_fourier: bool = False,
        fourier_features: int = 12,
        fourier_sigma: float = 1.2,
        hard_ic: bool = True,
        ic_gamma: float = 6.0,
        inverse_k: bool = False,
        k_init: float = 6.0,
        cfg: TurbinePhysicsConfig = DEFAULT_CONFIG,
    ):
        super().__init__()
        self.hidden_width = hidden_width
        self.num_layers = num_layers
        self.use_residual = use_residual
        self.use_fourier = use_fourier
        self.hard_ic = hard_ic
        self.ic_gamma = ic_gamma
        self.inverse_k = inverse_k
        self.cfg = cfg

        # Input centering/scaling buffers so inputs lie nicely in [-1, 1]
        self.register_buffer("in_center", torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32))
        self.register_buffer("in_scale", torch.tensor([0.34, 0.18, 0.5, 0.5], dtype=torch.float32))

        in_dim = 4
        if use_fourier:
            self.ff = FourierFeatures(in_dim=4, num_features=fourier_features, sigma=fourier_sigma)
            in_dim = 4 + 2 * fourier_features
        else:
            self.ff = None

        self.input_layer = nn.Linear(in_dim, hidden_width)
        self.input_act = nn.Tanh()
        nn.init.xavier_normal_(self.input_layer.weight, gain=nn.init.calculate_gain("tanh"))
        nn.init.zeros_(self.input_layer.bias)

        if use_residual:
            self.blocks = nn.ModuleList([ResidualTanhBlock(hidden_width) for _ in range(max(1, num_layers // 2))])
        else:
            layers: List[nn.Module] = []
            for _ in range(num_layers - 1):
                lin = nn.Linear(hidden_width, hidden_width)
                nn.init.xavier_normal_(lin.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(lin.bias)
                layers.extend([lin, nn.Tanh()])
            self.blocks = nn.ModuleList([nn.Sequential(*layers)])

        self.output_layer = nn.Linear(hidden_width, 1)
        nn.init.xavier_normal_(self.output_layer.weight, gain=0.5)
        nn.init.zeros_(self.output_layer.bias)

        # Learnable physical parameter for Inverse Discovery: log(k / 1 W/(m*K))
        if inverse_k:
            self.log_k = nn.Parameter(torch.tensor(float(np.log(k_init)), dtype=torch.float32))
        else:
            self.register_buffer("fixed_k", torch.tensor(float(cfg.k_true), dtype=torch.float32))

    @property
    def k_value(self) -> torch.Tensor:
        """Current positive thermal conductivity k [W / (m * K)]."""
        if self.inverse_k:
            return torch.exp(torch.clamp(self.log_k, min=np.log(1.0), max=np.log(80.0)))
        return self.fixed_k

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict dimensionless temperature theta(x*, y*, z*, tau)."""
        x_norm = (coords - self.in_center) / self.in_scale
        if self.ff is not None:
            feat = self.ff(x_norm)
        else:
            feat = x_norm

        h = self.input_act(self.input_layer(feat))
        for block in self.blocks:
            h = block(h)
        raw = self.output_layer(h)

        if self.hard_ic:
            tau = torch.clamp(coords[:, 3:4], min=0.0)
            gate = 1.0 - torch.exp(-self.ic_gamma * tau)
            return gate * raw
        return raw

    def predict_temperature_kelvin(self, coords: torch.Tensor) -> torch.Tensor:
        """Return predicted physical temperature T [K]."""
        return self.cfg.T_ref + self.cfg.dT_ref * self.forward(coords)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DataOnlyBaselineMLP(nn.Module):
    """Standard black-box MLP trained ONLY on sparse sensor data (zero physics loss).

    Demonstrates why conventional Deep Learning fails in data-scarce aerospace regimes:
    it memorizes sensor locations while violating conservation laws elsewhere!
    """

    def __init__(self, hidden_width: int = 64, num_layers: int = 4, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("in_center", torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32))
        self.register_buffer("in_scale", torch.tensor([0.34, 0.18, 0.5, 0.5], dtype=torch.float32))
        layers: List[nn.Module] = [nn.Linear(4, hidden_width), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_width, hidden_width), nn.Tanh()])
        layers.append(nn.Linear(hidden_width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net((coords - self.in_center) / self.in_scale)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class NavierStokesEnergyPINN(nn.Module):
    """2D steady incompressible Navier-Stokes + Energy PINN around an airfoil channel.

    Outputs [u, v, p, T] from spatial coordinates [x, y].
    """

    def __init__(self, hidden_width: int = 48, num_layers: int = 4):
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(2, hidden_width), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_width, hidden_width), nn.Tanh()])
        layers.append(nn.Linear(hidden_width, 4))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(m.bias)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        return self.net(xy)


def chunked_accelerated_inference(
    model: nn.Module,
    coords_np: np.ndarray,
    chunk_size: int = 65536,
    use_amp: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """GPU/AMP-ready chunked inference engine capable of scoring millions of collocation points.

    Automatically uses CUDA mixed precision (fp16/bf16 autocast) when running on GPU
    and bounded chunking to avoid VRAM/RAM spikes on large 3D meshes.
    """
    dev = device or next(model.parameters()).device
    model.eval()
    n_pts = len(coords_np)
    out = np.empty(n_pts, dtype=np.float32)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    amp_enabled = use_amp and dev.type == "cuda"
    with torch.inference_mode():
        for start in range(0, n_pts, chunk_size):
            end = min(start + chunk_size, n_pts)
            batch = torch.from_numpy(coords_np[start:end]).to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                pred = model(batch).squeeze(-1)
            out[start:end] = pred.detach().float().cpu().numpy()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)

    return out, {
        "num_points": int(n_pts),
        "elapsed_s": float(elapsed),
        "throughput_pts_per_s": float(n_pts / elapsed),
        "device": str(dev),
        "amp_enabled": bool(amp_enabled),
    }
