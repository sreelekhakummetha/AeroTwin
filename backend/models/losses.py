"""Custom physics-based loss functions using PyTorch automatic differentiation."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from backend.physics.pde import (
    DEFAULT_CONFIG,
    TurbinePhysicsConfig,
    gas_boundary_conditions_torch,
    heat_pde_residual_torch,
)


def compute_heat_pinn_losses(
    model: torch.nn.Module,
    interior_coords: torch.Tensor,
    bc_coords: torch.Tensor,
    bc_normals: torch.Tensor,
    root_coords: torch.Tensor,
    tip_coords: torch.Tensor,
    ic_coords: Optional[torch.Tensor] = None,
    sensor_coords: Optional[torch.Tensor] = None,
    sensor_temps_norm: Optional[torch.Tensor] = None,
    cfg: TurbinePhysicsConfig = DEFAULT_CONFIG,
    weights: Optional[Dict[str, float]] = None,
    detach_k_in_bc: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute composite physics-informed loss: PDE + Robin BC + Root/Tip BC + IC + Sensor Data."""
    w = {
        "pde": 1.0,
        "bc": 1.0,
        "root": 1.0,
        "tip": 0.4,
        "ic": 2.0,
        "data": 6.0,
        "cons": 0.15,
    }
    if weights:
        w.update(weights)

    k_val = model.k_value
    k_bc = k_val.detach() if (detach_k_in_bc and isinstance(k_val, torch.Tensor)) else k_val

    # 1. Interior 3D Heat Equation PDE residual
    int_req = interior_coords.detach().clone().requires_grad_(True)
    theta_int = model(int_req)
    pde_out = heat_pde_residual_torch(theta_int, int_req, k_val, cfg=cfg, create_graph=True)
    loss_pde = torch.mean(pde_out["residual"] ** 2)

    # Global energy-balance penalty: mean signed residual should be ~0 (no spurious heat creation)
    loss_cons = torch.mean(pde_out["residual"]) ** 2

    # 2. Airfoil outer surface Robin convective BC in LINEAR FLUX FORM (multiply through by k / k_ref):
    #        (k / k_ref) * d(theta)/dn* + Bi_gas_ref * (theta - theta_gas) = 0
    #    This is mathematically identical to -k * dT/dn = h * (T - T_gas) AND strictly convex
    #    in learnable k — preventing inverse optimizers from cheating by pushing k -> infinity!
    bc_req = bc_coords.detach().clone().requires_grad_(True)
    theta_bc = model(bc_req)
    grads_bc = torch.autograd.grad(
        theta_bc, bc_req, grad_outputs=torch.ones_like(theta_bc), create_graph=True, retain_graph=True
    )[0][:, 0:3]
    dtheta_dn = torch.sum(grads_bc * bc_normals, dim=-1, keepdim=True)
    theta_gas, h_gas = gas_boundary_conditions_torch(bc_req[:, 0:1], bc_req[:, 1:2], bc_req[:, 2:3], cfg)
    k_ratio = k_bc / cfg.k_true
    bi_gas_ref = (h_gas * cfg.blade_span / cfg.k_true).detach()
    bc_res = (k_ratio * dtheta_dn + bi_gas_ref * (theta_bc - theta_gas)) / (1.0 + bi_gas_ref)
    loss_bc = torch.mean(bc_res ** 2)

    # 3. Root cooled platform Robin BC in linear flux form (outward normal = [0, 0, -1])
    root_req = root_coords.detach().clone().requires_grad_(True)
    theta_root_pred = model(root_req)
    grad_root_z = torch.autograd.grad(
        theta_root_pred, root_req, grad_outputs=torch.ones_like(theta_root_pred), create_graph=True, retain_graph=True
    )[0][:, 2:3]
    bi_root_ref = cfg.h_root * cfg.blade_span / cfg.k_true
    root_res = (-k_ratio * grad_root_z + bi_root_ref * (theta_root_pred - cfg.theta_root)) / (1.0 + bi_root_ref)
    loss_root = torch.mean(root_res ** 2)

    # 4. Tip hot-gas leakage Robin BC in linear flux form (outward normal = [0, 0, +1])
    tip_req = tip_coords.detach().clone().requires_grad_(True)
    theta_tip_pred = model(tip_req)
    grad_tip_z = torch.autograd.grad(
        theta_tip_pred, tip_req, grad_outputs=torch.ones_like(theta_tip_pred), create_graph=True, retain_graph=True
    )[0][:, 2:3]
    theta_gas_tip, _ = gas_boundary_conditions_torch(tip_req[:, 0:1], tip_req[:, 1:2], tip_req[:, 2:3], cfg)
    bi_tip_ref = cfg.h_gas_tip * cfg.blade_span / cfg.k_true
    tip_res = (k_ratio * grad_tip_z + bi_tip_ref * (theta_tip_pred - theta_gas_tip)) / (1.0 + bi_tip_ref)
    loss_tip = torch.mean(tip_res ** 2)

    # 5. Initial condition (soft penalty if hard IC ansatz disabled)
    if ic_coords is not None and not getattr(model, "hard_ic", False):
        theta_ic = model(ic_coords)
        loss_ic = torch.mean(theta_ic ** 2)
    else:
        loss_ic = torch.tensor(0.0, device=interior_coords.device)

    # 6. Sparse real thermocouple sensor data fidelity loss
    if sensor_coords is not None and sensor_temps_norm is not None:
        theta_sens = model(sensor_coords)
        loss_data = torch.mean((theta_sens - sensor_temps_norm) ** 2)
    else:
        loss_data = torch.tensor(0.0, device=interior_coords.device)

    total = (
        w["pde"] * loss_pde
        + w["bc"] * loss_bc
        + w["root"] * loss_root
        + w["tip"] * loss_tip
        + w["ic"] * loss_ic
        + w["data"] * loss_data
        + w["cons"] * loss_cons
    )

    return {
        "total": total,
        "pde": loss_pde,
        "bc": loss_bc,
        "root": loss_root,
        "tip": loss_tip,
        "ic": loss_ic,
        "data": loss_data,
        "cons": loss_cons,
    }
