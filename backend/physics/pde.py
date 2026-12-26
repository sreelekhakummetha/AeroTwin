"""Physical constants, non-dimensionalization, and PDE definitions for AeroTwin.

Physical system: CMSX-4 single-crystal nickel-base superalloy High-Pressure Turbine (HPT)
rotor blade undergoing a 10-second startup thermal shock transient.

Governing 3D Transient Heat Equation (with internal film/serpentine cooling sink):
    rho * c_p * dT/dt = k * (d2T/dx2 + d2T/dy2 + d2T/dz2) - q_cool(x, y, z, T)

Non-dimensional variables:
    x* = x / L_ref,  y* = y / L_ref,  z* = z / L_ref    (L_ref = blade span = 0.08 m)
    tau = t / t_ref                                      (t_ref = 10.0 s)
    theta = (T - T_ref) / dT_ref                         (T_ref = 420 K, dT_ref = 1000 K)

Dimensionless PDE residual:
    R_heat = d(theta)/d(tau) - Fo * Lap*(theta) + beta_cool*(x*,y*,z*) * (theta - theta_cool) = 0
where the Fourier number is Fo = alpha * t_ref / L_ref^2 = (k / (rho * c_p)) * t_ref / L_ref^2.

Outer airfoil surface Robin convective boundary condition:
    -k * dT/dn = h_gas(x,y,z) * (T - T_gas(x,y,z))
Dimensionless form:
    d(theta)/dn* + Bi_gas(x*,y*,z*) * (theta - theta_gas(x*,y*,z*)) = 0
where the Biot number is Bi_gas = h_gas * L_ref / k.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Dict, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class TurbinePhysicsConfig:
    """Real physical properties for a CMSX-4 HPT turbine blade."""

    # Material properties (CMSX-4 single-crystal Ni-superalloy @ ~900 K mean temp)
    material_name: str = "CMSX-4 Single-Crystal Ni-Superalloy"
    k_true: float = 15.0        # Thermal conductivity [W / (m * K)]
    rho: float = 8700.0         # Density [kg / m^3]
    cp: float = 435.0           # Specific heat capacity [J / (kg * K)]
    elastic_modulus: float = 128e9   # Young's modulus E [Pa] (~900 K)
    thermal_expansion: float = 14.5e-6  # Coefficient of thermal expansion [1 / K]
    poisson_ratio: float = 0.34      # Poisson's ratio nu

    # Blade geometry scale [m]
    blade_span: float = 0.080   # L_ref = 80 mm height
    root_chord: float = 0.044   # 44 mm chord at hub
    tip_chord: float = 0.032    # 32 mm chord at tip

    # Thermal transient window [s]
    t_max: float = 10.0         # 10-second thermal shock playback

    # Characteristic temperatures [K]
    T_init: float = 420.0       # Initial cold-soak blade temperature
    T_ref: float = 420.0        # Normalization baseline
    dT_ref: float = 1000.0      # Normalization scale (420 K -> 1420 K maps to 0 -> 1)
    T_gas_le: float = 1420.0    # Leading-edge stagnation gas temperature [K]
    T_gas_te: float = 1140.0    # Trailing-edge gas temperature [K]
    T_root: float = 520.0       # Hub/root cooled platform temperature [K]
    T_cool: float = 600.0       # Internal serpentine cooling air temperature [K]

    # Convective heat transfer coefficients [W / (m^2 * K)]
    h_gas_le: float = 3200.0    # Stagnation-line leading-edge HTC
    h_gas_mid: float = 1350.0   # Mid-chord airfoil HTC
    h_gas_tip: float = 1750.0   # Tip-leakage HTC
    h_root: float = 2400.0      # Root platform contact HTC

    # Internal cooling channel volumetric sink coefficients [1 / s] (dimensionless in tau)
    cooling_strength_max: float = 1.65  # Peak cooling sink rate inside channels (dimensionless)
    cooling_radius: float = 0.032       # Normalized channel radius (in units of L_ref)

    @property
    def alpha(self) -> float:
        """Thermal diffusivity [m^2 / s]."""
        return self.k_true / (self.rho * self.cp)

    @property
    def fourier_number(self) -> float:
        """Dimensionless Fourier number Fo = alpha * t_max / L_ref^2."""
        return self.alpha * self.t_max / (self.blade_span ** 2)

    @property
    def theta_cool(self) -> float:
        return (self.T_cool - self.T_ref) / self.dT_ref

    @property
    def theta_root(self) -> float:
        return (self.T_root - self.T_ref) / self.dT_ref

    def to_dict(self) -> Dict[str, float | str]:
        d = asdict(self)
        d["alpha"] = self.alpha
        d["fourier_number"] = self.fourier_number
        return d


DEFAULT_CONFIG = TurbinePhysicsConfig()


def cooling_channel_centers_np(z_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return 3 spanwise serpentine cooling passage centers (xc, yc) in blade-local coords.

    z_norm in [0, 1] is normalized span (z / L_ref).
    Returned coords are in normalized local airfoil chord frame (s in [-0.5, 0.5], t_perp).
    """
    # Slight spanwise curve to resemble internal multipass serpentine passages
    s_centers = np.stack([
        np.full_like(z_norm, -0.22) + 0.015 * np.sin(np.pi * z_norm),
        np.full_like(z_norm, 0.03) + 0.012 * np.cos(np.pi * z_norm),
        np.full_like(z_norm, 0.24) - 0.010 * np.sin(np.pi * z_norm),
    ], axis=-1)
    # Camber offset matching airfoil centerline
    m, p = 0.08, 0.40
    # s_c in [0, 1]
    u = s_centers + 0.5
    yc = np.where(
        u < p,
        m / (p ** 2) * (2.0 * p * u - u ** 2),
        m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * u - u ** 2),
    )
    return s_centers, yc


def twist_angle_np(z_norm: np.ndarray) -> np.ndarray:
    """Spanwise blade twist angle [rad] from hub (z=0) to tip (z=1)."""
    deg = -12.0 + 38.0 * np.clip(z_norm, 0.0, 1.0)
    return np.deg2rad(deg)


def chord_length_np(z_norm: np.ndarray, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Normalized chord length c(z) / L_ref along blade span."""
    c_root = cfg.root_chord / cfg.blade_span  # 0.55
    c_tip = cfg.tip_chord / cfg.blade_span    # 0.40
    z = np.clip(z_norm, 0.0, 1.0)
    # Mild nonlinear taper for realistic HPT profile
    return c_root + (c_tip - c_root) * (0.85 * z + 0.15 * z ** 2)


def thickness_ratio_np(z_norm: np.ndarray) -> np.ndarray:
    """Airfoil thickness-to-chord ratio tapering from 0.19 at root to 0.12 at tip."""
    z = np.clip(z_norm, 0.0, 1.0)
    return 0.19 - 0.07 * z


def world_to_local_np(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform dimensionless world coords (x,y,z) [divided by L_ref] to local airfoil coords."""
    z_c = np.clip(z, 0.0, 1.0)
    phi = twist_angle_np(z_c)
    c = chord_length_np(z_c, cfg)
    cos_p, sin_p = np.cos(-phi), np.sin(-phi)
    xl = (x * cos_p - y * sin_p) / c
    yl = (x * sin_p + y * cos_p) / c
    return xl, yl, z_c


def world_to_local_torch(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch transform from dimensionless world coords to airfoil-local coords."""
    z_c = torch.clamp(z, 0.0, 1.0)
    phi = (-12.0 + 38.0 * z_c) * (math.pi / 180.0)
    c_root = cfg.root_chord / cfg.blade_span
    c_tip = cfg.tip_chord / cfg.blade_span
    c = c_root + (c_tip - c_root) * (0.85 * z_c + 0.15 * z_c * z_c)
    cos_p, sin_p = torch.cos(-phi), torch.sin(-phi)
    xl = (x * cos_p - y * sin_p) / c
    yl = (x * sin_p + y * cos_p) / c
    return xl, yl, z_c


def _camber_and_half_thickness_np(u: np.ndarray, t_ratio: np.ndarray):
    m, p = 0.08, 0.40
    uc = np.clip(u, 1e-6, 1.0)
    yc = np.where(
        uc < p,
        m / (p ** 2) * (2.0 * p * uc - uc ** 2),
        m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * uc - uc ** 2),
    )
    yt = 5.0 * t_ratio * (
        0.2969 * np.sqrt(uc)
        - 0.1260 * uc
        - 0.3516 * uc ** 2
        + 0.2843 * uc ** 3
        - 0.1036 * uc ** 4  # closed trailing edge
    )
    return yc, yt


def _camber_and_half_thickness_torch(u: torch.Tensor, t_ratio: torch.Tensor):
    m, p = 0.08, 0.40
    uc = torch.clamp(u, 1e-6, 1.0)
    yc = torch.where(
        uc < p,
        m / (p ** 2) * (2.0 * p * uc - uc * uc),
        m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * uc - uc * uc),
    )
    yt = 5.0 * t_ratio * (
        0.2969 * torch.sqrt(uc)
        - 0.1260 * uc
        - 0.3516 * uc * uc
        + 0.2843 * uc ** 3
        - 0.1036 * uc ** 4
    )
    return yc, yt


def cooling_sink_rate_np(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Smooth dimensionless volumetric cooling sink beta_cool(x*, y*, z*) [1/tau].

    Models internal multipass serpentine cooling channels extracting heat from the solid alloy.
    Uses Gaussian kernels centered along the 3 internal passages for C^infty smoothness.
    """
    xl, yl, zc = world_to_local_np(x, y, z, cfg)
    c = chord_length_np(zc, cfg)
    s_centers, yc_centers = cooling_channel_centers_np(zc)
    sigma_s = 0.075  # ~7.5% chord width
    sigma_y = 0.042
    # Slightly stronger cooling near hub (cooler inlet air) that warms toward tip
    span_factor = 1.15 - 0.35 * zc
    beta = np.zeros_like(x, dtype=np.float64)
    weights = [1.25, 1.00, 0.78]  # Strongest cooling near leading edge
    for idx, w in enumerate(weights):
        ds = (xl - s_centers[..., idx]) / sigma_s
        dy = (yl - yc_centers[..., idx]) / sigma_y
        beta += w * np.exp(-0.5 * (ds ** 2 + dy ** 2))
    # Smoothly vanish outside chord ends
    in_chord = np.exp(-((np.maximum(np.abs(xl) - 0.45, 0.0) / 0.05) ** 2))
    return cfg.cooling_strength_max * span_factor * in_chord * beta * (0.50 / np.maximum(c, 0.2))


def cooling_sink_rate_torch(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> torch.Tensor:
    """PyTorch differentiable cooling sink beta_cool(x*, y*, z*)."""
    xl, yl, zc = world_to_local_torch(x, y, z, cfg)
    c_root = cfg.root_chord / cfg.blade_span
    c_tip = cfg.tip_chord / cfg.blade_span
    c = c_root + (c_tip - c_root) * (0.85 * zc + 0.15 * zc * zc)

    sigma_s = 0.075
    sigma_y = 0.042
    span_factor = 1.15 - 0.35 * zc

    s0 = -0.22 + 0.015 * torch.sin(math.pi * zc)
    s1 = 0.03 + 0.012 * torch.cos(math.pi * zc)
    s2 = 0.24 - 0.010 * torch.sin(math.pi * zc)

    m, p = 0.08, 0.40
    beta = torch.zeros_like(x)
    for sc, w in [(s0, 1.25), (s1, 1.00), (s2, 0.78)]:
        u = sc + 0.5
        yc = torch.where(
            u < p,
            m / (p ** 2) * (2.0 * p * u - u * u),
            m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * u - u * u),
        )
        ds = (xl - sc) / sigma_s
        dy = (yl - yc) / sigma_y
        beta = beta + w * torch.exp(-0.5 * (ds * ds + dy * dy))

    outside = torch.clamp(torch.abs(xl) - 0.45, min=0.0) / 0.05
    in_chord = torch.exp(-(outside * outside))
    return cfg.cooling_strength_max * span_factor * in_chord * beta * (0.50 / torch.clamp(c, min=0.2))


def gas_boundary_conditions_np(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless gas temperature theta_gas and HTC h_gas [W/(m^2*K)] on airfoil surface."""
    xl, yl, zc = world_to_local_np(x, y, z, cfg)
    u = np.clip(xl + 0.5, 0.0, 1.0)  # 0 at leading edge, 1 at trailing edge
    # Stagnation-line peak at leading edge (u=0), slight spanwise parabolic profile (hottest ~65% span)
    span_gas = 0.88 + 0.16 * np.sin(np.pi * np.clip(0.85 * zc + 0.08, 0.0, 1.0))
    # Pressure side slightly hotter than suction side (concave impingement)
    side_bias = np.where(yl < 0.0, 0.035, -0.020) * np.sin(np.pi * u)
    T_gas = (cfg.T_gas_le + (cfg.T_gas_te - cfg.T_gas_le) * (u ** 0.72)) * span_gas
    T_gas = T_gas + side_bias * cfg.dT_ref
    theta_gas = (T_gas - cfg.T_ref) / cfg.dT_ref

    # HTC peaks sharply at leading-edge stagnation line, elevates near trailing edge & tip
    h_gas = (
        cfg.h_gas_mid
        + (cfg.h_gas_le - cfg.h_gas_mid) * np.exp(-((u / 0.13) ** 2))
        + 360.0 * np.exp(-(((1.0 - u) / 0.12) ** 2))
        + (cfg.h_gas_tip - cfg.h_gas_mid) * np.exp(-(((1.0 - zc) / 0.10) ** 2))
    )
    return theta_gas, h_gas


def gas_boundary_conditions_torch(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch gas temperature theta_gas and HTC h_gas [W/(m^2*K)]."""
    xl, yl, zc = world_to_local_torch(x, y, z, cfg)
    u = torch.clamp(xl + 0.5, 0.0, 1.0)
    span_gas = 0.88 + 0.16 * torch.sin(math.pi * torch.clamp(0.85 * zc + 0.08, 0.0, 1.0))
    side_bias = torch.where(yl < 0.0, 0.035, -0.020) * torch.sin(math.pi * u)
    T_gas = (cfg.T_gas_le + (cfg.T_gas_te - cfg.T_gas_le) * (torch.clamp(u, min=1e-6) ** 0.72)) * span_gas
    T_gas = T_gas + side_bias * cfg.dT_ref
    theta_gas = (T_gas - cfg.T_ref) / cfg.dT_ref

    h_gas = (
        cfg.h_gas_mid
        + (cfg.h_gas_le - cfg.h_gas_mid) * torch.exp(-((u / 0.13) ** 2))
        + 360.0 * torch.exp(-(((1.0 - u) / 0.12) ** 2))
        + (cfg.h_gas_tip - cfg.h_gas_mid) * torch.exp(-(((1.0 - zc) / 0.10) ** 2))
    )
    return theta_gas, h_gas


def thermal_stress_mpa(
    T_kelvin: np.ndarray, T_mean: float | np.ndarray, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Estimate thermo-elastic Von Mises equivalent stress [MPa] from temperature mismatch.

    sigma_th = E * alpha_exp * |T - T_mean| / (1 - nu)
    Captures constrained thermal shock stress relative to bulk blade temperature.
    """
    sigma_pa = cfg.elastic_modulus * cfg.thermal_expansion * np.abs(T_kelvin - T_mean) / (1.0 - cfg.poisson_ratio)
    return sigma_pa * 1e-6


def heat_pde_residual_torch(
    theta: torch.Tensor,
    coords: torch.Tensor,
    k_value: torch.Tensor | float,
    cfg: TurbinePhysicsConfig = DEFAULT_CONFIG,
    create_graph: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute exact 3D transient heat PDE residual via PyTorch autograd.

    coords: tensor of shape (N, 4) with columns [x*, y*, z*, tau], requires_grad=True.
    theta:  tensor of shape (N, 1), predicted dimensionless temperature.
    k_value: scalar tensor or float thermal conductivity [W/(m*K)].
    """
    grads = torch.autograd.grad(
        theta, coords, grad_outputs=torch.ones_like(theta), create_graph=True, retain_graph=True
    )[0]
    d_x = grads[:, 0:1]
    d_y = grads[:, 1:2]
    d_z = grads[:, 2:3]
    d_t = grads[:, 3:4]

    d_xx = torch.autograd.grad(
        d_x, coords, grad_outputs=torch.ones_like(d_x), create_graph=create_graph, retain_graph=True
    )[0][:, 0:1]
    d_yy = torch.autograd.grad(
        d_y, coords, grad_outputs=torch.ones_like(d_y), create_graph=create_graph, retain_graph=True
    )[0][:, 1:2]
    d_zz = torch.autograd.grad(
        d_z, coords, grad_outputs=torch.ones_like(d_z), create_graph=create_graph, retain_graph=True
    )[0][:, 2:3]

    laplacian = d_xx + d_yy + d_zz
    alpha_scale = cfg.t_max / (cfg.rho * cfg.cp * cfg.blade_span ** 2)
    fo = k_value * alpha_scale
    beta = cooling_sink_rate_torch(coords[:, 0:1], coords[:, 1:2], coords[:, 2:3], cfg)
    cool_term = beta * (theta - cfg.theta_cool)

    residual = d_t - fo * laplacian + cool_term
    return {
        "residual": residual,
        "d_t": d_t,
        "d_x": d_x,
        "d_y": d_y,
        "d_z": d_z,
        "laplacian": laplacian,
        "cooling_term": cool_term,
        "fo": fo if isinstance(fo, torch.Tensor) else torch.tensor(fo, device=theta.device, dtype=theta.dtype),
    }


def navier_stokes_energy_residual_torch(
    uvpT: torch.Tensor,
    xy: torch.Tensor,
    reynolds: float = 120.0,
    peclet: float = 85.0,
) -> Dict[str, torch.Tensor]:
    """2D steady incompressible Navier-Stokes + Energy PDE residuals via autograd.

    Represents hot combustion gas streaming over a turbine blade airfoil section:
        Mass continuity:   du/dx + dv/dy = 0
        X-Momentum:        u*du/dx + v*du/dy + dp/dx - (1/Re)*(d2u/dx2 + d2u/dy2) = 0
        Y-Momentum:        u*dv/dx + v*dv/dy + dp/dy - (1/Re)*(d2v/dx2 + d2v/dy2) = 0
        Energy equation:   u*dT/dx + v*dT/dy - (1/Pe)*(d2T/dx2 + d2T/dy2) = 0
    """
    u, v, p, temp = uvpT[:, 0:1], uvpT[:, 1:2], uvpT[:, 2:3], uvpT[:, 3:4]

    def _grad(f: torch.Tensor):
        g = torch.autograd.grad(f, xy, grad_outputs=torch.ones_like(f), create_graph=True, retain_graph=True)[0]
        return g[:, 0:1], g[:, 1:2]

    ux, uy = _grad(u)
    vx, vy = _grad(v)
    px, py = _grad(p)
    tx, ty = _grad(temp)

    uxx, _ = _grad(ux)
    _, uyy = _grad(uy)
    vxx, _ = _grad(vx)
    _, vyy = _grad(vy)
    txx, _ = _grad(tx)
    _, tyy = _grad(ty)

    r_mass = ux + vy
    r_mom_x = u * ux + v * uy + px - (1.0 / reynolds) * (uxx + uyy)
    r_mom_y = u * vx + v * vy + py - (1.0 / reynolds) * (vxx + vyy)
    r_energy = u * tx + v * ty - (1.0 / peclet) * (txx + tyy)

    return {
        "mass": r_mass,
        "momentum_x": r_mom_x,
        "momentum_y": r_mom_y,
        "energy": r_energy,
    }
