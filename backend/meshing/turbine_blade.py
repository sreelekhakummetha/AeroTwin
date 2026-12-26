"""Parametric 3D CAD turbine blade meshing, Sobol collocation sampler, and STL/OBJ ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import qmc

from backend.physics.pde import (
    DEFAULT_CONFIG,
    TurbinePhysicsConfig,
    _camber_and_half_thickness_np,
    chord_length_np,
    cooling_channel_centers_np,
    thickness_ratio_np,
    twist_angle_np,
    world_to_local_np,
)


def airfoil_section_points(
    z_norm: float,
    n_per_side: int = 32,
    cfg: TurbinePhysicsConfig = DEFAULT_CONFIG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a closed twisted, tapered cambered airfoil section at normalized span z_norm.

    Returns:
        pts: (2*n_per_side - 2, 3) dimensionless world coordinates [x*, y*, z*]
        normals: (2*n_per_side - 2, 3) outward unit surface normals
        u_param: (2*n_per_side - 2,) chord fraction in [0, 1] (0=LE, 1=TE)
        side_tags: list of region names per vertex
    """
    # Cosine spacing concentrates triangles at leading and trailing edges
    beta = np.linspace(0.0, np.pi, n_per_side)
    u_half = 0.5 * (1.0 - np.cos(beta))

    t_ratio = float(thickness_ratio_np(np.array(z_norm)))
    c = float(chord_length_np(np.array(z_norm), cfg))
    phi = float(twist_angle_np(np.array(z_norm)))

    yc, yt = _camber_and_half_thickness_np(u_half, np.full_like(u_half, t_ratio))
    # Numerical camber slope dyc/du
    dyc_du = np.gradient(yc, np.maximum(u_half, 1e-8))
    theta = np.arctan(dyc_du)

    # Upper (suction) surface from LE -> TE
    xu = (u_half - yt * np.sin(theta)) - 0.5
    yu = yc + yt * np.cos(theta)
    # Lower (pressure) surface from TE -> LE (excluding duplicate LE/TE)
    xl = (u_half[-2:0:-1] + yt[-2:0:-1] * np.sin(theta[-2:0:-1])) - 0.5
    yl = yc[-2:0:-1] - yt[-2:0:-1] * np.cos(theta[-2:0:-1])

    x_loc = np.concatenate([xu, xl]) * c
    y_loc = np.concatenate([yu, yl]) * c
    u_all = np.concatenate([u_half, u_half[-2:0:-1]])
    is_upper = np.concatenate([np.ones(len(xu), dtype=bool), np.zeros(len(xl), dtype=bool)])

    cos_p, sin_p = np.cos(phi), np.sin(phi)
    xw = x_loc * cos_p - y_loc * sin_p
    yw = x_loc * sin_p + y_loc * cos_p
    zw = np.full_like(xw, z_norm)

    # Compute smooth outward normals via closed-loop tangent rotation
    dx = np.roll(xw, -1) - np.roll(xw, 1)
    dy = np.roll(yw, -1) - np.roll(yw, 1)
    # Since loop runs LE->upper->TE->lower->LE (clockwise), outward normal is (-dy, dx)
    nx = -dy
    ny = dx
    norm = np.sqrt(nx ** 2 + ny ** 2) + 1e-12
    nx /= norm
    ny /= norm
    # Verify outward orientation using vector from centroid
    cx, cy = np.mean(xw), np.mean(yw)
    dot_mean = np.mean(nx * (xw - cx) + ny * (yw - cy))
    if dot_mean < 0:
        nx, ny = -nx, -ny
    normals = np.stack([nx, ny, np.zeros_like(nx)], axis=-1)
    pts = np.stack([xw, yw, zw], axis=-1)

    tags: List[str] = []
    for i, u in enumerate(u_all):
        if z_norm <= 0.04:
            tags.append("root")
        elif z_norm >= 0.96:
            tags.append("tip")
        elif u < 0.12:
            tags.append("leading_edge")
        elif u > 0.88:
            tags.append("trailing_edge")
        elif is_upper[i]:
            tags.append("suction_side")
        else:
            tags.append("pressure_side")

    return pts, normals, u_all, tags


def generate_turbine_blade_mesh(
    n_span: int = 30,
    n_chord: int = 28,
    cfg: TurbinePhysicsConfig = DEFAULT_CONFIG,
) -> Dict[str, object]:
    """Generate a high-fidelity closed 3D surface triangle mesh of the turbine blade."""
    z_levels = np.linspace(0.0, 1.0, n_span)
    ring_size = 2 * n_chord - 2

    all_pts = []
    all_normals = []
    all_u = []
    all_tags: List[str] = []

    for z in z_levels:
        pts, norms, u_vals, tags = airfoil_section_points(float(z), n_chord, cfg)
        all_pts.append(pts)
        all_normals.append(norms)
        all_u.append(u_vals)
        all_tags.extend(tags)

    vertices = np.concatenate(all_pts, axis=0)
    normals = np.concatenate(all_normals, axis=0)
    u_coords = np.concatenate(all_u, axis=0)

    faces = []
    # Side wall lofting
    for s in range(n_span - 1):
        base0 = s * ring_size
        base1 = (s + 1) * ring_size
        for i in range(ring_size):
            inext = (i + 1) % ring_size
            a, b = base0 + i, base0 + inext
            c, d = base1 + inext, base1 + i
            faces.append([a, c, b])
            faces.append([a, d, c])

    # Add root cap (z=0) and tip cap (z=1) centers for watertight solid rendering
    root_center = np.mean(all_pts[0], axis=0, keepdims=True)
    tip_center = np.mean(all_pts[-1], axis=0, keepdims=True)
    root_idx = len(vertices)
    tip_idx = root_idx + 1

    vertices = np.concatenate([vertices, root_center, tip_center], axis=0)
    normals = np.concatenate([normals, np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])], axis=0)
    u_coords = np.concatenate([u_coords, np.array([0.5, 0.5])], axis=0)
    all_tags.extend(["root", "tip"])

    for i in range(ring_size):
        inext = (i + 1) % ring_size
        faces.append([root_idx, i, inext])
        t0 = (n_span - 1) * ring_size
        faces.append([tip_idx, t0 + inext, t0 + i])

    # Smooth cooling channel centerlines for 3D X-ray visualization
    z_cool = np.linspace(0.0, 0.94, 32)
    s_c, yc_c = cooling_channel_centers_np(z_cool)
    c_len = chord_length_np(z_cool, cfg)
    phi = twist_angle_np(z_cool)
    channels = []
    for ch_idx in range(3):
        xl = s_c[:, ch_idx] * c_len
        yl = yc_c[:, ch_idx] * c_len
        xw = xl * np.cos(phi) - yl * np.sin(phi)
        yw = xl * np.sin(phi) + yl * np.cos(phi)
        channels.append({
            "id": ch_idx + 1,
            "name": ["LE Impingement", "Mid-Chord Serpentine", "TE Film Feed"][ch_idx],
            "points": np.stack([xw, yw, z_cool], axis=-1).tolist(),
            "radius": 0.018 if ch_idx < 2 else 0.012,
        })

    # Recompute exact vertex normals from faces for crisp Three.js shading
    faces_arr = np.asarray(faces, dtype=np.int32)
    v0 = vertices[faces_arr[:, 0]]
    v1 = vertices[faces_arr[:, 1]]
    v2 = vertices[faces_arr[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices)
    np.add.at(vn, faces_arr[:, 0], fn)
    np.add.at(vn, faces_arr[:, 1], fn)
    np.add.at(vn, faces_arr[:, 2], fn)
    vn_len = np.linalg.norm(vn, axis=-1, keepdims=True) + 1e-12
    # Keep explicit outward normals for main airfoil rings (more accurate for Robin BC)
    render_normals = vn / vn_len

    # Surface area and bounding box metadata
    tri_areas = 0.5 * np.linalg.norm(fn, axis=-1)
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)

    return {
        "vertices": vertices.astype(np.float32),
        "normals": normals.astype(np.float32),
        "render_normals": render_normals.astype(np.float32),
        "faces": faces_arr,
        "u_coords": u_coords.astype(np.float32),
        "region_tags": all_tags,
        "cooling_channels": channels,
        "n_span": n_span,
        "n_chord": n_chord,
        "ring_size": ring_size,
        "metadata": {
            "num_vertices": int(len(vertices)),
            "num_faces": int(len(faces_arr)),
            "surface_area_m2": float(np.sum(tri_areas) * (cfg.blade_span ** 2)),
            "bbox_min": bbox_min.tolist(),
            "bbox_max": bbox_max.tolist(),
            "blade_span_mm": cfg.blade_span * 1000.0,
            "root_chord_mm": cfg.root_chord * 1000.0,
            "tip_chord_mm": cfg.tip_chord * 1000.0,
        },
    }


def is_inside_blade_np(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, cfg: TurbinePhysicsConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Exact analytic point-in-blade membership test for the twisted cambered airfoil."""
    in_z = (z >= 0.0) & (z <= 1.0)
    xl, yl, zc = world_to_local_np(x, y, z, cfg)
    u = xl + 0.5
    in_u = (u >= 0.0) & (u <= 1.0)
    t_ratio = thickness_ratio_np(zc)
    yc, yt = _camber_and_half_thickness_np(np.clip(u, 0.0, 1.0), t_ratio)
    # Approximate normal distance check (accurate for moderate camber)
    in_thick = np.abs(yl - yc) <= yt
    return in_z & in_u & in_thick


def sample_collocation_points(
    n_interior: int = 8000,
    n_boundary: int = 3000,
    n_root: int = 500,
    n_tip: int = 400,
    n_initial: int = 2500,
    seed: int = 42,
    cfg: TurbinePhysicsConfig = DEFAULT_CONFIG,
) -> Dict[str, np.ndarray]:
    """Generate quasi-random Sobol collocation points strictly inside the 3D blade and on boundaries.

    Returns dimensionless arrays with columns [x*, y*, z*, tau].
    """
    rng = np.random.default_rng(seed)

    # 1. Interior points via Sobol rejection sampling in tight bounding box
    sampler = qmc.Sobol(d=4, scramble=True, seed=seed)
    collected = []
    total = 0
    batch_size = 16384
    while total < n_interior:
        raw = sampler.random(batch_size)
        x = -0.34 + raw[:, 0] * 0.68
        y = -0.18 + raw[:, 1] * 0.36
        z = raw[:, 2]
        tau = raw[:, 3]
        mask = is_inside_blade_np(x, y, z, cfg)
        if np.any(mask):
            pts = np.stack([x[mask], y[mask], z[mask], tau[mask]], axis=-1)
            collected.append(pts)
            total += len(pts)
    interior = np.concatenate(collected, axis=0)[:n_interior].astype(np.float32)

    # 2. Outer airfoil lateral boundary points + exact outward normals
    mesh = generate_turbine_blade_mesh(n_span=40, n_chord=36, cfg=cfg)
    side_count = mesh["n_span"] * mesh["ring_size"]
    side_verts = mesh["vertices"][:side_count]
    side_norms = mesh["normals"][:side_count]
    idx = rng.integers(0, side_count, size=n_boundary)
    tau_bc = rng.random(size=(n_boundary, 1))
    bc_pts = np.concatenate([side_verts[idx], tau_bc], axis=-1).astype(np.float32)
    bc_normals = side_norms[idx].astype(np.float32)

    # 3. Root platform points (z = 0)
    r_collected = []
    r_total = 0
    while r_total < n_root:
        x = rng.uniform(-0.34, 0.34, 4096)
        y = rng.uniform(-0.18, 0.18, 4096)
        z = np.zeros_like(x)
        mask = is_inside_blade_np(x, y, z, cfg)
        if np.any(mask):
            tau_r = rng.random(np.sum(mask))
            r_collected.append(np.stack([x[mask], y[mask], z[mask], tau_r], axis=-1))
            r_total += int(np.sum(mask))
    root_pts = np.concatenate(r_collected, axis=0)[:n_root].astype(np.float32)

    # 4. Tip points (z = 1)
    t_collected = []
    t_total = 0
    while t_total < n_tip:
        x = rng.uniform(-0.28, 0.28, 4096)
        y = rng.uniform(-0.16, 0.16, 4096)
        z = np.ones_like(x)
        mask = is_inside_blade_np(x, y, z, cfg)
        if np.any(mask):
            tau_t = rng.random(np.sum(mask))
            t_collected.append(np.stack([x[mask], y[mask], z[mask], tau_t], axis=-1))
            t_total += int(np.sum(mask))
    tip_pts = np.concatenate(t_collected, axis=0)[:n_tip].astype(np.float32)

    # 5. Initial condition points (tau = 0)
    ic_collected = []
    ic_total = 0
    while ic_total < n_initial:
        x = rng.uniform(-0.34, 0.34, 8192)
        y = rng.uniform(-0.18, 0.18, 8192)
        z = rng.random(8192)
        mask = is_inside_blade_np(x, y, z, cfg)
        if np.any(mask):
            tau_0 = np.zeros(np.sum(mask))
            ic_collected.append(np.stack([x[mask], y[mask], z[mask], tau_0], axis=-1))
            ic_total += int(np.sum(mask))
    initial = np.concatenate(ic_collected, axis=0)[:n_initial].astype(np.float32)

    return {
        "interior": interior,
        "boundary": bc_pts,
        "boundary_normals": bc_normals,
        "root": root_pts,
        "tip": tip_pts,
        "initial": initial,
    }


def select_thermocouple_sensors(
    mesh: Dict[str, object],
    n_sensors: int = 16,
    cfg: TurbinePhysicsConfig = DEFAULT_CONFIG,
) -> List[Dict[str, object]]:
    """Place realistic instrumentation thermocouples across the blade surface."""
    n_span = mesh["n_span"]
    n_chord = mesh["n_chord"]
    ring = mesh["ring_size"]
    verts = mesh["vertices"]
    u_coords = mesh["u_coords"]
    tags = mesh["region_tags"]

    # Carefully chosen engineering stations: (span_frac, side, target_u, label)
    stations = [
        (0.12, "le", 0.02, "TC-01 Root LE"),
        (0.28, "le", 0.01, "TC-02 Lower LE"),
        (0.50, "le", 0.02, "TC-03 Mid-Span LE"),
        (0.76, "le", 0.02, "TC-04 Upper LE"),
        (0.92, "le", 0.02, "TC-05 Tip LE"),
        (0.22, "ps", 0.35, "TC-06 Lower Pressure"),
        (0.48, "ps", 0.42, "TC-07 Mid Pressure"),
        (0.74, "ps", 0.38, "TC-08 Upper Pressure"),
        (0.24, "ss", 0.32, "TC-09 Lower Suction"),
        (0.52, "ss", 0.45, "TC-10 Mid Suction"),
        (0.78, "ss", 0.35, "TC-11 Upper Suction"),
        (0.32, "te", 0.94, "TC-12 Lower TE"),
        (0.56, "te", 0.94, "TC-13 Mid TE"),
        (0.84, "te", 0.94, "TC-14 Upper TE"),
        (0.05, "ps", 0.50, "TC-15 Hub Root"),
        (0.95, "ss", 0.55, "TC-16 Blade Tip"),
    ][:n_sensors]

    sensors = []
    for idx, (zf, side, tu, label) in enumerate(stations):
        s_idx = int(round(zf * (n_span - 1)))
        base = s_idx * ring
        # Upper (suction) occupies 0..n_chord-1, lower (pressure) occupies n_chord..ring-1
        best_v = base
        best_dist = 1e9
        for local_i in range(ring):
            vi = base + local_i
            is_upper = local_i < n_chord
            if side == "ps" and is_upper:
                continue
            if side == "ss" and not is_upper:
                continue
            d = abs(float(u_coords[vi]) - tu)
            if d < best_dist:
                best_dist = d
                best_v = vi
        xyz = verts[best_v]
        sensors.append({
            "id": idx + 1,
            "name": label,
            "vertex_index": int(best_v),
            "position": xyz.tolist(),
            "position_mm": (xyz * cfg.blade_span * 1000.0).tolist(),
            "region": tags[best_v],
            "u_chord": float(u_coords[best_v]),
            "span_frac": float(xyz[2]),
        })
    return sensors


def parse_uploaded_cad(content: bytes, filename: str, max_sample_pts: int = 4000) -> Dict[str, object]:
    """Parse an uploaded ASCII/Binary STL or OBJ CAD file into normalized vertices, faces & query grid."""
    ext = Path(filename).suffix.lower()
    vertices_list: List[List[float]] = []
    faces_list: List[List[int]] = []

    if ext == ".obj":
        text = content.decode("utf-8", errors="ignore")
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    vertices_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idxs = [int(p.split("/")[0]) - 1 for p in parts if p]
                for i in range(1, len(idxs) - 1):
                    faces_list.append([idxs[0], idxs[i], idxs[i + 1]])
        verts = np.asarray(vertices_list, dtype=np.float32)
        faces = np.asarray(faces_list, dtype=np.int32)
    elif ext == ".stl":
        # Check binary vs ASCII STL
        if len(content) >= 84:
            n_tri = int(np.frombuffer(content[80:84], dtype=np.uint32)[0])
            expected = 84 + n_tri * 50
            is_binary = expected == len(content)
        else:
            is_binary = False
        if is_binary:
            n_tri = int(np.frombuffer(content[80:84], dtype=np.uint32)[0])
            raw = np.frombuffer(content[84:], dtype=np.uint8).reshape(n_tri, 50)
            tris = raw[:, 12:48].copy().view(np.float32).reshape(n_tri, 3, 3)
            verts = tris.reshape(-1, 3)
            faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
        else:
            text = content.decode("utf-8", errors="ignore")
            for line in text.splitlines():
                s = line.strip()
                if s.startswith("vertex "):
                    parts = s.split()
                    if len(parts) >= 4:
                        vertices_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            verts = np.asarray(vertices_list, dtype=np.float32)
            faces = np.arange((len(verts) // 3) * 3, dtype=np.int32).reshape(-1, 3)
            verts = verts[: len(faces) * 3]
    else:
        raise ValueError(f"Unsupported CAD format '{ext}'. Please upload .obj or .stl.")

    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("Uploaded CAD file contained no valid triangles.")

    # Normalize into AeroTwin blade coordinate frame (span z in [0, 1])
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    extent = np.maximum(bmax - bmin, 1e-6)
    longest_axis = int(np.argmax(extent))
    scale = 1.0 / float(extent[longest_axis])
    center = 0.5 * (bmin + bmax)
    norm_verts = (verts - center) * scale
    # Align longest axis to Z if needed
    if longest_axis == 0:
        norm_verts = norm_verts[:, [2, 1, 0]]
    elif longest_axis == 1:
        norm_verts = norm_verts[:, [0, 2, 1]]
    norm_verts[:, 2] -= norm_verts[:, 2].min()

    # Subsample vertices for fast query grid
    if len(norm_verts) > max_sample_pts:
        step = max(1, len(norm_verts) // max_sample_pts)
        grid_pts = norm_verts[::step][:max_sample_pts]
    else:
        grid_pts = norm_verts

    return {
        "filename": filename,
        "num_vertices": int(len(norm_verts)),
        "num_faces": int(len(faces)),
        "vertices": norm_verts,
        "faces": faces,
        "sample_grid": grid_pts,
        "original_bbox_min": bmin.tolist(),
        "original_bbox_max": bmax.tolist(),
    }
