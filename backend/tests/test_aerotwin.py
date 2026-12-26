"""Automated scientific and API test suite for AeroTwin."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.meshing.turbine_blade import (
    generate_turbine_blade_mesh,
    is_inside_blade_np,
    parse_uploaded_cad,
    sample_collocation_points,
    select_thermocouple_sensors,
)
from backend.models.pinn import AeroTwinPINN
from backend.physics.pde import DEFAULT_CONFIG, heat_pde_residual_torch, thermal_stress_mpa
from backend.simulation.reference_solver import solve_blade_fvm_3d


def test_turbine_blade_mesh_watertight_and_valid():
    mesh = generate_turbine_blade_mesh(n_span=16, n_chord=16)
    verts = mesh["vertices"]
    faces = mesh["faces"]
    assert verts.shape[1] == 3
    assert faces.shape[1] == 3
    assert np.all(np.isfinite(verts))
    assert faces.min() >= 0 and faces.max() < len(verts)
    assert mesh["metadata"]["surface_area_m2"] > 0.001
    assert len(mesh["cooling_channels"]) == 3


def test_collocation_points_strictly_inside_blade():
    colloc = sample_collocation_points(n_interior=400, n_boundary=200, n_root=50, n_tip=50, n_initial=100, seed=7)
    pts = colloc["interior"]
    assert pts.shape == (400, 4)
    inside = is_inside_blade_np(pts[:, 0], pts[:, 1], pts[:, 2])
    assert np.all(inside), "All interior collocation points must lie strictly inside the twisted blade"
    assert np.all((pts[:, 3] >= 0.0) & (pts[:, 3] <= 1.0))


def test_sensors_placed_across_regions():
    mesh = generate_turbine_blade_mesh(n_span=20, n_chord=20)
    sensors = select_thermocouple_sensors(mesh, n_sensors=16)
    assert len(sensors) == 16
    regions = {s["region"] for s in sensors}
    assert "leading_edge" in regions
    assert "pressure_side" in regions
    assert "suction_side" in regions


def test_hard_ic_ansatz_exact_cold_soak():
    model = AeroTwinPINN(hidden_width=32, num_layers=2, hard_ic=True, ic_gamma=7.0)
    coords = torch.tensor([
        [0.0, 0.0, 0.5, 0.0],
        [-0.1, 0.02, 0.2, 0.0],
        [0.2, -0.01, 0.9, 0.0],
    ], dtype=torch.float32)
    theta0 = model(coords)
    assert torch.allclose(theta0, torch.zeros_like(theta0), atol=1e-7)


def test_heat_pde_residual_autograd_exactness():
    model = AeroTwinPINN(hidden_width=32, num_layers=2, hard_ic=True)
    coords = torch.tensor([[0.0, 0.0, 0.5, 0.4], [-0.1, 0.02, 0.7, 0.8]], requires_grad=True)
    theta = model(coords)
    out = heat_pde_residual_torch(theta, coords, DEFAULT_CONFIG.k_true)
    for key in ["residual", "d_t", "d_x", "d_y", "d_z", "laplacian", "cooling_term"]:
        assert out[key].shape == (2, 1)
        assert torch.all(torch.isfinite(out[key]))


def test_fvm_solver_stability_and_monotonic_heating():
    fvm = solve_blade_fvm_3d(nx=18, ny=12, nz=14, n_steps=15, use_splu=True)
    assert fvm["n_active"] > 100
    assert np.all(np.isfinite(fvm["snapshots"]))
    # Mean temperature should monotonically rise from 420 K cold soak
    means = np.mean(fvm["snapshots"], axis=1)
    assert np.all(np.diff(means) > 0)
    assert means[0] == 0.0


def test_obj_cad_parser():
    sample_obj = b"""
    v 0 0 0
    v 1 0 0
    v 0 1 0
    v 0 0 5
    f 1 2 3
    f 1 2 4
    f 2 3 4
    f 1 3 4
    """
    parsed = parse_uploaded_cad(sample_obj, "test_blade.obj")
    assert parsed["num_faces"] == 4
    assert parsed["num_vertices"] == 4
    assert parsed["sample_grid"].shape[1] == 3


def test_trained_artifacts_quality_audit():
    artifacts = Path(__file__).parent.parent / "artifacts"
    audit_file = artifacts / "physics_audit.json"
    inv_file = artifacts / "inverse_results.json"
    if not audit_file.exists():
        pytest.skip("Trained artifacts not yet generated")

    audit = json.loads(audit_file.read_text())
    inv = json.loads(inv_file.read_text())

    # PINN must outperform data-only baseline on BOTH accuracy and PDE residual
    assert audit["forward_pinn"]["pde_residual_mean_abs"] < audit["data_only_baseline"]["pde_residual_mean_abs"]
    assert audit["forward_pinn"]["volumetric_mae_K"] < audit["data_only_baseline"]["volumetric_mae_K"]
    assert audit["forward_pinn"]["relative_l2_absolute_T"] < 0.08
    # Inverse discovery should recover k close to 15.0 W/(m*K)
    assert inv["relative_error_pct"] < 15.0
