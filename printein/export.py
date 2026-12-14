"""Exporters: multi-object 3MF (primary), per-chain STL (fallback), GLB preview.

The 3MF is written with lib3mf — Prusa's own library — as one object per chain
with a distinct colour, which is what lets PrusaSlicer assign a filament per
chain for the Core One's multi-material setup.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import zipfile
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as _xml_escape

import numpy as np
import trimesh

from .config import color_for_index, ligand_legend_color, MoleculeType
from .chains import Chain

# A built chain is the (Chain, repaired trimesh) pair produced by the pipeline.
BuiltChain = Tuple[Chain, trimesh.Trimesh]


# --------------------------------------------------------------------------
# 3MF (primary output)
# --------------------------------------------------------------------------
def object_colors(built: List[BuiltChain], params=None) -> List[tuple]:
    """The colour for each built object, in palette order.

    Chains and ligands take a palette entry by their position *in the
    structure*, which is what keeps a protein the same colour whether or not a
    drug was added after it — and now, whether or not a neighbouring chain was
    left out of the build. Excluding one chain used to shift every chain after
    it onto the next colour, which is a bad surprise for anyone who has already
    printed half the model in matching filament.

    An object that carries its own ``color`` — the display-stand parts — keeps
    that instead, because a legend swatch is only useful if it is *the same
    colour as the chain it names*, and the palette index of a stand part has
    nothing to do with the chain it refers to.
    """
    colors = []
    for i, (chain, mesh) in enumerate(built):
        own = getattr(chain, "color", None)
        if own is not None:
            colors.append(tuple(own))
            continue
        cpk = ligand_legend_color(chain, mesh, params)
        if cpk is not None:
            colors.append(cpk)
            continue
        # Falls back to the position for anything with no source index: a stand
        # part, or a Chain assembled by hand in a test.
        idx = getattr(chain, "index", None)
        colors.append(color_for_index(i if idx is None else idx))
    return colors


def _mesh_face_colors(mesh):
    """Return an ``(F, 3)`` float array of per-face RGB colours if present and valid."""
    meta = getattr(mesh, "metadata", None)
    if not isinstance(meta, dict):
        return None
    fc = meta.get("face_colors")
    if fc is None:
        return None
    try:
        if len(fc) == len(mesh.faces):
            return fc
    except Exception:
        return None
    return None


def write_3mf(built: List[BuiltChain], path: str) -> str:
    """Write a multi-object, per-chain-coloured 3MF. Returns ``path``.

    Falls back to a GLB with the same basename if lib3mf is unavailable, so the
    pipeline still yields a coloured multi-object file.
    """
    # Hard watertight gate (defence in depth): the pipeline already gates each
    # chain, but never let a non-manifold object into a 3MF regardless of caller.
    broken = [chain.label() for chain, mesh in built if not mesh.is_watertight]
    if broken:
        raise RuntimeError(
            "Refusing to write 3MF: non-watertight chain(s) "
            + ", ".join(broken) + ". Slicers reject non-manifold geometry."
        )

    try:
        import lib3mf
    except Exception:
        return _write_3mf_pure_python(built, path)

    wrapper = lib3mf.get_wrapper()
    model = wrapper.CreateModel()
    color_group = model.AddColorGroup()
    palette = object_colors(built)
    color_cache: Dict[str, int] = {}

    def _get_color_id(rgb) -> int:
        hx = _rgb_to_3mf_hex(rgb)
        if hx not in color_cache:
            color = wrapper.FloatRGBAToColor(float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
            color_cache[hx] = color_group.AddColor(color)
        return color_cache[hx]

    # The display stand is several solids — plate, tiles, lettering, one object
    # per legend colour — that are one *thing*. Left as loose build items they
    # arrive in the slicer as a dozen peers of the protein, and dragging the
    # stand aside means selecting all of them without catching a chain. Collected
    # into a components object they arrive as a single object with parts: one
    # click moves the whole stand, and each part still takes its own filament.
    stand_components = []

    for i, (chain, mesh) in enumerate(built):
        mesh_obj = model.AddMeshObject()
        mesh_obj.SetName(chain.object_name())

        vertices = []
        for v in mesh.vertices:
            pos = lib3mf.Position()
            pos.Coordinates = (float(v[0]), float(v[1]), float(v[2]))
            vertices.append(pos)
        triangles = []
        for f in mesh.faces:
            tri = lib3mf.Triangle()
            tri.Indices = (int(f[0]), int(f[1]), int(f[2]))
            triangles.append(tri)
        mesh_obj.SetGeometry(vertices, triangles)

        color_id = _get_color_id(palette[i])
        mesh_obj.SetObjectLevelProperty(color_group.GetResourceID(), color_id)

        face_cols = _mesh_face_colors(mesh)
        if face_cols is not None:
            try:
                cg_res = color_group.GetResourceID()
                for t_idx, rgb in enumerate(face_cols):
                    cid = _get_color_id(rgb)
                    prop = lib3mf.TriangleProperties()
                    prop.ResourceID = cg_res
                    prop.PropertyIDs = (cid, cid, cid)
                    mesh_obj.SetTriangleProperties(t_idx, prop)
            except Exception:
                pass  # fall back cleanly to object-level property on older lib3mf

        if getattr(chain, "mtype", None) == MoleculeType.STAND:
            stand_components.append(mesh_obj)
        else:
            model.AddBuildItem(mesh_obj, wrapper.GetIdentityTransform())

    if stand_components:
        try:
            group = model.AddComponentsObject()
            group.SetName("Display stand")
            for mesh_obj in stand_components:
                group.AddComponent(mesh_obj, wrapper.GetIdentityTransform())
            model.AddBuildItem(group, wrapper.GetIdentityTransform())
        except Exception:
            # Older lib3mf builds without components support: fall back to loose
            # items, which is what shipped before. Worse to handle, not broken.
            for mesh_obj in stand_components:
                model.AddBuildItem(mesh_obj, wrapper.GetIdentityTransform())

    writer = model.QueryWriter("3mf")
    writer.WriteToFile(path)
    return path


def _rgb_to_3mf_hex(rgb: Tuple[float, float, float]) -> str:
    r, g, b = (max(0, min(255, round(float(c) * 255))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}FF"


def _write_3mf_pure_python(built: List[BuiltChain], path: str) -> str:
    """Pure-Python 3MF writer (Core + Materials colorgroup), used when lib3mf is absent.

    Produces the same named objects, per-object colours, per-triangle CPK element
    colours and grouped ``Display stand`` components object that PrusaSlicer,
    Bambu Studio and OrcaSlicer expect, so 3MF export works natively on Apple
    Silicon / ARM hosts without lib3mf wheels.
    """
    palette = object_colors(built)
    color_list: List[str] = []
    hex_to_idx: Dict[str, int] = {}

    def _color_idx(rgb) -> int:
        hx = _rgb_to_3mf_hex(rgb)
        idx = hex_to_idx.get(hx)
        if idx is None:
            idx = len(color_list)
            color_list.append(hx)
            hex_to_idx[hx] = idx
        return idx

    obj_color_indices = [_color_idx(rgb) for rgb in palette]

    objects_xml: List[str] = []
    build_items: List[int] = []
    stand_ids: List[int] = []

    next_id = 2  # id="1" is reserved for the colorgroup
    for i, (chain, mesh) in enumerate(built):
        oid = next_id
        next_id += 1
        name = _xml_escape(str(chain.object_name()), {'"': "&quot;"})
        verts = mesh.vertices
        faces = mesh.faces
        v_lines = [
            f'          <vertex x="{float(v[0]):.5f}" y="{float(v[1]):.5f}" z="{float(v[2]):.5f}"/>'
            for v in verts
        ]
        face_cols = _mesh_face_colors(mesh)
        if face_cols is not None:
            t_lines = []
            for f, rgb in zip(faces, face_cols):
                cidx = _color_idx(rgb)
                t_lines.append(
                    f'          <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}" '
                    f'pid="1" p1="{cidx}"/>'
                )
        else:
            t_lines = [
                f'          <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}"/>'
                for f in faces
            ]
        obj_cidx = obj_color_indices[i]
        objects_xml.append(
            f'    <object id="{oid}" name="{name}" type="model" pid="1" pindex="{obj_cidx}">\n'
            f'      <mesh>\n'
            f'        <vertices>\n' + "\n".join(v_lines) + "\n"
            f'        </vertices>\n'
            f'        <triangles>\n' + "\n".join(t_lines) + "\n"
            f'        </triangles>\n'
            f'      </mesh>\n'
            f'    </object>'
        )
        if getattr(chain, "mtype", None) == MoleculeType.STAND:
            stand_ids.append(oid)
        else:
            build_items.append(oid)

    color_xml = [f'      <m:color color="{hx}"/>' for hx in color_list]

    if stand_ids:
        gid = next_id
        next_id += 1
        comp_lines = [f'        <component objectid="{cid}"/>' for cid in stand_ids]
        objects_xml.append(
            f'    <object id="{gid}" name="Display stand" type="model">\n'
            f'      <components>\n' + "\n".join(comp_lines) + "\n"
            f'      </components>\n'
            f'    </object>'
        )
        build_items.append(gid)

    build_xml = [f'    <item objectid="{oid}"/>' for oid in build_items]
    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US"\n'
        '  xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"\n'
        '  xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n'
        '  <resources>\n'
        '    <m:colorgroup id="1">\n' + "\n".join(color_xml) + "\n"
        '    </m:colorgroup>\n' + "\n".join(objects_xml) + "\n"
        '  </resources>\n'
        '  <build>\n' + "\n".join(build_xml) + "\n"
        '  </build>\n'
        '</model>\n'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        '</Types>\n'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0"'
        ' Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)
    return path


# --------------------------------------------------------------------------
# Separated print-bed layout & per-part bundle (reduces filament swaps)
# --------------------------------------------------------------------------
def group_printable_parts(
    built: List[BuiltChain],
) -> List[Tuple[str, List[BuiltChain]]]:
    """Partition ``built`` into independent printable groups.

    * Every protein / nucleic / ligand chain is its own single-colour group so
      it can be printed without per-layer colour changes.
    * Pinned stand columns (``part == "column"``) are their own single-colour
      groups, since they already attach after printing.
    * The display-stand base, tiles, plaque lettering and legend swatches stay
      rigidly grouped together as ``display_stand`` so the lettering remains
      registered to the apron.
    """
    groups: List[Tuple[str, List[BuiltChain]]] = []
    stand_plate_items: List[BuiltChain] = []
    stand_columns: List[BuiltChain] = []

    for chain, mesh in built:
        if getattr(chain, "mtype", None) == MoleculeType.STAND:
            if getattr(chain, "part", "") == "column":
                stand_columns.append((chain, mesh))
            else:
                stand_plate_items.append((chain, mesh))
        else:
            groups.append((chain.label(), [(chain, mesh)]))

    if stand_plate_items:
        groups.append(("display_stand", stand_plate_items))
    for chain, mesh in stand_columns:
        groups.append((chain.label(), [(chain, mesh)]))

    return groups


def _group_bounds(items: List[BuiltChain]) -> Tuple[np.ndarray, np.ndarray]:
    lows = np.min([m.bounds[0] for _, m in items], axis=0)
    highs = np.max([m.bounds[1] for _, m in items], axis=0)
    return lows, highs


def _translate_group(items: List[BuiltChain], delta: np.ndarray) -> List[BuiltChain]:
    out: List[BuiltChain] = []
    for chain, mesh in items:
        m = mesh.copy()
        if isinstance(getattr(mesh, "metadata", None), dict):
            m.metadata = dict(mesh.metadata)
        m.apply_translation(delta)
        out.append((chain, m))
    return out


def _rotation_to_neg_z(down_dir: np.ndarray) -> np.ndarray:
    """3x3 right-handed rotation matrix mapping unit ``down_dir`` to ``[0, 0, -1]``."""
    d = np.asarray(down_dir, dtype=float)
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        return np.eye(3)
    d = d / n
    target = np.array([0.0, 0.0, -1.0])
    dot = float(np.clip(np.dot(d, target), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3)
    if dot < -1.0 + 1e-9:
        # 180° flip about X maps +Z to -Z while staying right-handed.
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(d, target)
    axis = axis / float(np.linalg.norm(axis))
    angle = math.acos(dot)
    c, s = math.cos(angle), math.sin(angle)
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    K = np.array([
        [0.0, -az, ay],
        [az, 0.0, -ax],
        [-ay, ax, 0.0],
    ])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _ortho_basis(down_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(u, v, d)`` with ``d`` pointing toward the bed."""
    d = np.asarray(down_dir, dtype=float)
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-12 else np.array([0.0, 0.0, -1.0], dtype=float)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, d)
    u /= float(np.linalg.norm(u))
    v = np.cross(d, u)
    return u, v, d


def _planar_face_clusters(normals: np.ndarray, areas: np.ndarray,
                          top_k: int = 12) -> List[np.ndarray]:
    """Find largest planar normal clusters (e.g. cut faces, socket collars)."""
    if len(normals) == 0:
        return []
    q = np.round(normals * 12.0).astype(int) + 12
    keys = (q[:, 0] * 625) + (q[:, 1] * 25) + q[:, 2]
    _ukeys, inv = np.unique(keys, return_inverse=True)
    bin_areas = np.bincount(inv, weights=areas)
    top_bins = np.argsort(bin_areas)[::-1][:top_k]
    out: List[np.ndarray] = []
    wx = np.bincount(inv, weights=areas * normals[:, 0])
    wy = np.bincount(inv, weights=areas * normals[:, 1])
    wz = np.bincount(inv, weights=areas * normals[:, 2])
    for b in top_bins:
        vec = np.array([wx[b], wy[b], wz[b]], dtype=float)
        ln = float(np.linalg.norm(vec))
        if ln > 1e-9:
            out.append(vec / ln)
    return out


def _candidate_down_directions(mesh: trimesh.Trimesh,
                               normals: np.ndarray,
                               areas: np.ndarray) -> List[np.ndarray]:
    """Candidate downward unit vectors for support-minimizing orientation search."""
    raw: List[np.ndarray] = [np.array([0.0, 0.0, -1.0], dtype=float)]
    # 6 cardinal + 120 Fibonacci-sphere directions for uniform global coverage
    for ax in (
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
    ):
        raw.append(np.array(ax, dtype=float))

    n_fib = 120
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_fib):
        z = 1.0 - 2.0 * (i + 0.5) / n_fib
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        raw.append(np.array([r * math.cos(th), r * math.sin(th), z], dtype=float))

    # Top 24 convex-hull resting facets
    try:
        hull = mesh.convex_hull
        h_areas = np.asarray(hull.area_faces, dtype=float)
        h_normals = np.asarray(hull.face_normals, dtype=float)
        if len(h_areas) > 0:
            for idx in np.argsort(h_areas)[::-1][:24]:
                nv = h_normals[int(idx)]
                nl = float(np.linalg.norm(nv))
                if nl > 1e-9:
                    raw.append(nv / nl)
    except Exception:
        pass

    # Top planar mesh normal clusters (flat cuts, socket collars, slabs)
    raw.extend(_planar_face_clusters(normals, areas, top_k=12))

    # Deduplicate within ~4 degrees
    unique: List[np.ndarray] = []
    for d in raw:
        if all(float(np.dot(d, u)) < 0.9975 for u in unique):
            unique.append(d)
    return unique


def _ring_neighbors(center_dir: np.ndarray, tilt_deg: float,
                    n_ring: int = 8) -> List[np.ndarray]:
    """Sample ``n_ring`` unit vectors on a cone of half-angle ``tilt_deg`` around ``center_dir``."""
    u, v, d = _ortho_basis(center_dir)
    rad = math.radians(tilt_deg)
    c, s = math.cos(rad), math.sin(rad)
    out = []
    for k in range(n_ring):
        a = (2.0 * math.pi * k) / n_ring
        vec = c * d + s * (math.cos(a) * u + math.sin(a) * v)
        out.append(vec / float(np.linalg.norm(vec)))
    return out


def _build_edge_arrays(faces: np.ndarray, n_verts: int):
    """Build undirected edge pairs and active-vertex mask for floating-tip checks."""
    if len(faces) == 0 or len(faces) > 80000:
        return None, None, None
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e.sort(axis=1)
    edges = np.unique(e, axis=0)
    e0, e1 = edges[:, 0], edges[:, 1]
    has_edge = np.zeros(n_verts, dtype=bool)
    has_edge[e0] = True
    has_edge[e1] = True
    return e0, e1, has_edge


def _floating_islands(verts: np.ndarray, vh: np.ndarray, h_min: float,
                      e0: np.ndarray, e1: np.ndarray, has_edge: np.ndarray) -> Tuple[int, float]:
    """Count distinct hanging local-minimum islands above the bed and sum their heights."""
    is_min = has_edge.copy()
    is_min[e0[vh[e0] > vh[e1] + 1e-6]] = False
    is_min[e1[vh[e1] > vh[e0] + 1e-6]] = False
    tips = np.flatnonzero(is_min & ((vh - h_min) > 1.2))
    if len(tips) == 0:
        return 0, 0.0
    cells = np.round(verts[tips] / 3.0).astype(int)
    _uniq, first_idx = np.unique(cells, axis=0, return_index=True)
    heights = np.maximum(vh[tips[first_idx]] - h_min, 0.0)
    return int(len(first_idx)), float(np.sum(4.0 + 0.12 * heights))


def _evaluate_orientation(
    d: np.ndarray,
    verts: np.ndarray,
    s_centroids: np.ndarray,
    s_normals: np.ndarray,
    s_areas: np.ndarray,
    total_area: float,
    max_dim: float,
    model_com: np.ndarray,
    ovh_sin: float,
    edge_data,
    full_physics: bool = True,
) -> dict:
    """Compute physics-based FDM support & stability cost for downward vector ``d``."""
    u_ax, v_ax, d = _ortho_basis(d)
    vh = -(verts @ d)
    h_min = float(vh.min())
    h_span = max(1e-3, float(vh.max()) - h_min)

    fh = -(s_centroids @ d) - h_min
    cos_down = s_normals @ d  # +1 = straight toward bed

    on_bed = (fh <= 0.6) & (cos_down > 0.88)
    bed_area = float(np.sum(s_areas[on_bed]))

    overhang = (~on_bed) & (cos_down > ovh_sin)
    ovh_area = float(np.sum(s_areas[overhang])) if np.any(overhang) else 0.0
    trapped_area = 0.0
    base_pen = 0.0
    trap_extra = 0.0

    if np.any(overhang):
        ov_cos = cos_down[overhang]
        ov_fh = np.maximum(fh[overhang], 0.0)
        proj_area = s_areas[overhang] * ov_cos
        steep = 1.0 + 2.2 * ((ov_cos - ovh_sin) / max(1e-3, 1.0 - ovh_sin)) ** 2
        per_face_pen = proj_area * (steep + 1.4 * (ov_fh / max_dim))
        base_pen = float(np.sum(per_face_pen))

        if full_physics:
            up_mask = cos_down < -0.15
            if np.any(up_mask):
                ov_c = s_centroids[overhang]
                up_c = s_centroids[up_mask]
                all_c = s_centroids
                au = all_c @ u_ax
                av = all_c @ v_ax
                u0, v0 = float(au.min()), float(av.min())
                du = max(1e-3, float(au.max()) - u0)
                dv = max(1e-3, float(av.max()) - v0)
                grid_n = 32
                up_iu = np.clip(((up_c @ u_ax - u0) / du * (grid_n - 1)).astype(int), 0, grid_n - 1)
                up_iv = np.clip(((up_c @ v_ax - v0) / dv * (grid_n - 1)).astype(int), 0, grid_n - 1)
                up_min = np.full(grid_n * grid_n, np.inf, dtype=float)
                np.minimum.at(up_min, up_iu * grid_n + up_iv, np.maximum(fh[up_mask], 0.0))

                ov_iu = np.clip(((ov_c @ u_ax - u0) / du * (grid_n - 1)).astype(int), 0, grid_n - 1)
                ov_iv = np.clip(((ov_c @ v_ax - v0) / dv * (grid_n - 1)).astype(int), 0, grid_n - 1)
                is_trapped = up_min[ov_iu * grid_n + ov_iv] < (ov_fh - 1.0)
                if np.any(is_trapped):
                    trapped_area = float(np.sum(s_areas[overhang][is_trapped]))
                    trap_extra = 1.5 * float(np.sum(per_face_pen[is_trapped]))

    n_islands = 0
    island_pen = 0.0
    stab_pen = 0.0
    if full_physics:
        e0, e1, has_edge = edge_data
        if e0 is not None:
            n_islands, isl_weight = _floating_islands(verts, vh, h_min, e0, e1, has_edge)
            island_pen = isl_weight * (total_area * 0.008)

        bed_v_mask = (vh - h_min) <= 0.8
        if np.any(bed_v_mask):
            bv = verts[bed_v_mask]
            bu = bv @ u_ax
            bvv = bv @ v_ax
            cu = float(np.dot(model_com, u_ax))
            cv = float(np.dot(model_com, v_ax))
            dx = max(0.0, float(bu.min()) - cu, cu - float(bu.max()))
            dy = max(0.0, float(bvv.min()) - cv, cv - float(bvv.max()))
            if dx > 0.0 or dy > 0.0:
                stab_pen = 0.25 * total_area * (math.hypot(dx, dy) / max_dim)

    height_pen = 0.03 * total_area * (h_span / max_dim)
    score = base_pen + trap_extra - 0.45 * bed_area + island_pen + stab_pen + height_pen
    return {
        "score": float(score),
        "ovh_mm2": ovh_area,
        "trapped_mm2": trapped_area,
        "bed_mm2": bed_area,
        "islands": n_islands,
    }


def auto_orient_for_printing(mesh: trimesh.Trimesh,
                             overhang_deg: float = 45.0) -> trimesh.Trimesh:
    """Rotate a copy of ``mesh`` to minimize FDM support material without altering geometry.

    Uses a 2-stage global + local angular search across 120 Fibonacci sphere
    directions, 24 convex-hull resting facets, and 12 planar normal clusters,
    scoring steep overhang contact area, support tower volume, trapped
    model-on-model overhangs, floating local-minimum tips, and bed stability.
    """
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    if len(verts) == 0 or len(faces) == 0:
        return mesh.copy()

    ovh_deg = max(30.0, min(65.0, float(overhang_deg)))
    ovh_sin = math.sin(math.radians(ovh_deg))

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    valid = dbl_area > 1e-12
    if not np.any(valid):
        return mesh.copy()

    areas = 0.5 * dbl_area[valid]
    normals = cross[valid] / dbl_area[valid, None]
    centroids = (v0[valid] + v1[valid] + v2[valid]) / 3.0
    total_area = float(np.sum(areas))
    max_dim = float(max(verts.max(axis=0) - verts.min(axis=0))) or 1.0
    model_com = verts.mean(axis=0)

    # Sample up to 6,000 representative faces while conserving total surface area
    if len(areas) > 6000:
        step = max(1, len(areas) // 6000)
        s_areas = areas[::step]
        s_areas = s_areas * (total_area / float(np.sum(s_areas)))
        s_normals = normals[::step]
        s_centroids = centroids[::step]
    else:
        s_areas = areas
        s_normals = normals
        s_centroids = centroids

    edge_data = _build_edge_arrays(faces, len(verts))
    candidates = _candidate_down_directions(mesh, normals, areas)

    # Stage 1: fast global screening
    coarse = []
    for idx, d in enumerate(candidates):
        res = _evaluate_orientation(
            d, verts, s_centroids, s_normals, s_areas,
            total_area, max_dim, model_com, ovh_sin, edge_data, full_physics=False,
        )
        coarse.append((res["score"], idx, d))
    coarse.sort(key=lambda item: item[0])

    shortlist = [d for _sc, _i, d in coarse[:14]]
    orig_dir = np.array([0.0, 0.0, -1.0], dtype=float)

    # Stage 2: full physics + 2-ring local angular refinement
    evaluated = []
    for d in shortlist:
        m = _evaluate_orientation(
            d, verts, s_centroids, s_normals, s_areas,
            total_area, max_dim, model_com, ovh_sin, edge_data, full_physics=True,
        )
        evaluated.append((m["score"], d, m))
    evaluated.sort(key=lambda item: item[0])

    best_score, best_dir, best_m = evaluated[0]
    for _sc, seed_d, _m in evaluated[:3]:
        for nd in _ring_neighbors(seed_d, 7.0, 8):
            nm = _evaluate_orientation(
                nd, verts, s_centroids, s_normals, s_areas,
                total_area, max_dim, model_com, ovh_sin, edge_data, full_physics=True,
            )
            if nm["score"] < best_score:
                best_score, best_dir, best_m = nm["score"], nd, nm

    for nd in _ring_neighbors(best_dir, 2.5, 8):
        nm = _evaluate_orientation(
            nd, verts, s_centroids, s_normals, s_areas,
            total_area, max_dim, model_com, ovh_sin, edge_data, full_physics=True,
        )
        if nm["score"] < best_score:
            best_score, best_dir, best_m = nm["score"], nd, nm

    orig_m = _evaluate_orientation(
        orig_dir, verts, s_centroids, s_normals, s_areas,
        total_area, max_dim, model_com, ovh_sin, edge_data, full_physics=True,
    )
    # Keep exact original pose if rotation gains essentially nothing (< 1%)
    if orig_m["score"] <= best_score * 1.005 and abs(best_score - orig_m["score"]) < 0.01 * total_area:
        best_dir = orig_dir
        best_m = orig_m

    rot = _rotation_to_neg_z(best_dir)
    out = mesh.copy()
    if isinstance(getattr(mesh, "metadata", None), dict):
        out.metadata = dict(mesh.metadata)
    out.vertices = np.asarray(out.vertices, dtype=float) @ rot.T

    orig_ovh = orig_m["ovh_mm2"]
    opt_ovh = best_m["ovh_mm2"]
    red_pct = int(round(100.0 * (orig_ovh - opt_ovh) / orig_ovh)) if orig_ovh > 1.0 else 0
    ovh_frac = opt_ovh / max(total_area, 1e-6)
    if opt_ovh < 10.0 or ovh_frac < 0.03:
        level = "minimal"
    elif ovh_frac < 0.12:
        level = "low"
    elif ovh_frac < 0.25:
        level = "moderate"
    else:
        level = "high"

    summary = (
        f"overhang {orig_ovh / 100.0:.1f}->{opt_ovh / 100.0:.1f} cm^2"
        + (f" (-{red_pct}%)" if red_pct > 0 else "")
        + f", trapped {best_m['trapped_mm2'] / 100.0:.1f} cm^2"
        + f", {best_m['islands']} tip island(s) [{level} support]"
    )
    out.metadata["orient_stats"] = {
        "overhang_deg": round(ovh_deg, 1),
        "orig_overhang_cm2": round(orig_ovh / 100.0, 2),
        "opt_overhang_cm2": round(opt_ovh / 100.0, 2),
        "reduction_pct": red_pct,
        "orig_trapped_cm2": round(orig_m["trapped_mm2"] / 100.0, 2),
        "opt_trapped_cm2": round(best_m["trapped_mm2"] / 100.0, 2),
        "orig_islands": int(orig_m["islands"]),
        "opt_islands": int(best_m["islands"]),
        "bed_contact_cm2": round(best_m["bed_mm2"] / 100.0, 2),
        "support_level": level,
        "summary": summary,
    }
    return out


def drop_group_to_bed(
    items: List[BuiltChain], center_xy: bool = True, auto_orient: bool = False,
    overhang_deg: float = 45.0,
) -> List[BuiltChain]:
    """Return copies of ``items`` shifted rigidly onto ``z = 0`` (and optionally centred in XY).

    When ``auto_orient`` is true and the group is a single non-stand object
    (protein/nucleic/ligand chain), the mesh is first rotated via
    :func:`auto_orient_for_printing` to minimize overhangs on the build plate.
    """
    working = items
    if (auto_orient and len(items) == 1
            and getattr(items[0][0], "mtype", None) != MoleculeType.STAND):
        ch, m = items[0]
        working = [(ch, auto_orient_for_printing(m, overhang_deg=overhang_deg))]

    lows, highs = _group_bounds(working)
    if center_xy:
        dx = -0.5 * float(lows[0] + highs[0])
        dy = -0.5 * float(lows[1] + highs[1])
    else:
        dx = 0.0
        dy = 0.0
    dz = -float(lows[2])
    return _translate_group(working, np.array([dx, dy, dz], dtype=float))


def arrange_parts_on_bed(
    built: List[BuiltChain], gap_mm: float = 10.0, auto_orient: bool = False,
    overhang_deg: float = 45.0,
) -> List[BuiltChain]:
    """Lay out each chain and the display stand separately flat on ``z = 0``.

    Packs independent printable groups onto the XY plane with at least
    ``gap_mm`` clearance between their footprints, keeping every stand plaque
    piece aligned with its base plate. Ideal for sequential "Print by object"
    or dragging parts onto separate build plates with minimal filament swaps.
    """
    if not built:
        return []
    gap = max(1.0, float(gap_mm))
    groups = group_printable_parts(built)

    # Compute footprints and drop every group onto z = 0 with its min-corner at (0, 0)
    entries = []
    total_area = 0.0
    max_w = 0.0
    for idx, (name, items) in enumerate(groups):
        if (auto_orient and name != "display_stand" and len(items) == 1
                and getattr(items[0][0], "mtype", None) != MoleculeType.STAND):
            ch, m = items[0]
            pm = getattr(m, "metadata", None)
            if str(getattr(ch, "split_tag", "") or "").startswith("pin"):
                fvec = pm.get("pin_flat_normal") if isinstance(pm, dict) else None
                if fvec is not None:
                    fvec = np.asarray(fvec, dtype=np.float64)
                    fn = float(np.linalg.norm(fvec))
                    if fn > 1e-9:
                        R3 = _rotation_to_neg_z(fvec / fn)
                        T4 = np.eye(4)
                        T4[:3, :3] = R3
                        m_rot = m.copy()
                        m_rot.metadata = dict(pm) if isinstance(pm, dict) else {}
                        m_rot.apply_transform(T4)
                        items = [(ch, m_rot)]
            elif isinstance(pm, dict) and pm.get("cut_flat_normal") is not None:
                cvec = np.asarray(pm.get("cut_flat_normal"), dtype=np.float64)
                cn = float(np.linalg.norm(cvec))
                if cn > 1e-9:
                    R3 = _rotation_to_neg_z(cvec / cn)
                    T4 = np.eye(4)
                    T4[:3, :3] = R3
                    m_rot = m.copy()
                    m_rot.metadata = dict(pm)
                    m_rot.apply_transform(T4)
                    items = [(ch, m_rot)]
                else:
                    items = [(ch, auto_orient_for_printing(m, overhang_deg=overhang_deg))]
            else:
                items = [(ch, auto_orient_for_printing(m, overhang_deg=overhang_deg))]
        lows, highs = _group_bounds(items)
        ext = highs - lows
        w, d = float(ext[0]), float(ext[1])
        shifted = _translate_group(items, np.array([-lows[0], -lows[1], -lows[2]], dtype=float))
        entries.append((idx, name, w, d, shifted))
        total_area += (w + gap) * (d + gap)
        if w > max_w:
            max_w = w

    # Shelf bin-packing (tallest depth first) into a roughly square bed footprint
    target_w = max(max_w, math.sqrt(total_area) * 1.15)
    order = sorted(entries, key=lambda e: (-e[3], -e[2], e[0]))

    placed: List[Tuple[int, List[BuiltChain]]] = []
    cursor_x = 0.0
    cursor_y = 0.0
    row_depth = 0.0

    for idx, _name, w, d, items in order:
        if cursor_x > 0.0 and cursor_x + w > target_w:
            cursor_x = 0.0
            cursor_y += row_depth + gap
            row_depth = 0.0
        moved = _translate_group(items, np.array([cursor_x, cursor_y, 0.0], dtype=float))
        placed.append((idx, moved))
        cursor_x += w + gap
        if d > row_depth:
            row_depth = d

    # Restore original chain/stand order and centre the full layout around (0, 0) in XY
    placed.sort(key=lambda p: p[0])
    arranged = [pair for _idx, grp in placed for pair in grp]
    lows, highs = _group_bounds(arranged)
    cx = -0.5 * float(lows[0] + highs[0])
    cy = -0.5 * float(lows[1] + highs[1])
    return _translate_group(arranged, np.array([cx, cy, 0.0], dtype=float))


def write_separated_zip(
    built: List[BuiltChain],
    path: str,
    stem: str = "model",
    gap_mm: float = 10.0,
    auto_orient: bool = True,
    overhang_deg: float = 45.0,
    connections=None,
    markers=None,
    params=None,
) -> str:
    """Write a print-efficient bundle with every chain & the display stand separated.

    Contents:
      * ``<stem>_separated_plate.3mf`` — all parts laid out flat on ``z = 0``
        spaced apart by ``gap_mm`` (ready for "Print by object" / multi-plate).
      * ``ASSEMBLY_GUIDE.png`` — visual 4-panel rebuild map, exploded joint view,
        print-bed numbering, and linear reassembly check.
      * ``parts/<label>.3mf`` and ``parts/<label>.stl`` — one standalone file
        per chain / ligand / pinned stand column, centred at ``(0, 0)`` on
        ``z = 0`` so each filament colour prints with zero colour swaps.
      * ``parts/display_stand.3mf`` (+ ``parts/stand/*.stl``) — when a display
        stand is present, separated completely from the molecule chains with
        its plaque lettering kept aligned on ``z = 0``.
      * ``PARTS.txt`` — manifest of parts, filament colours, dimensions, and build order.
    """
    from . import assembly_guide

    tmp = tempfile.mkdtemp(prefix="printein_sep_")
    try:
        groups = group_printable_parts(built)
        palette = object_colors(built, params=params)
        color_by_id = {id(chain): rgb for (chain, _m), rgb in zip(built, palette)}

        plate_3mf = os.path.join(tmp, f"{stem}_separated_plate.3mf")
        arranged = arrange_parts_on_bed(
            built, gap_mm=gap_mm, auto_orient=auto_orient, overhang_deg=overhang_deg
        )
        write_3mf(arranged, plate_3mf)

        reassembly = assembly_guide.check_reassemblability(built, connections, markers)
        steps = assembly_guide.assembly_steps(built, reassembly)
        guide_png = os.path.join(tmp, "ASSEMBLY_GUIDE.png")
        try:
            assembly_guide.render_assembly_guide(
                built, arranged, guide_png, stem=stem,
                connections=connections, markers=markers,
                reassembly=reassembly, params=params,
            )
        except Exception:
            guide_png = None

        orient_note = (
            f"auto-oriented for minimal supports (>{overhang_deg:.0f} deg overhang)"
            if auto_orient else "original model orientation"
        )
        manifest_lines = [
            f"printein separated parts bundle — {stem}",
            "=" * 56,
            "",
            "Tip: Print each file under parts/ one filament colour at a time for",
            "ZERO per-layer toolchanges, or open the separated plate 3MF and enable",
            '"Print by object" / move parts onto separate build plates in your slicer.',
            "Slicer tip: Use Tree / Organic supports with 'On build plate only' for",
            "cleanest removal on any remaining underside curves.",
            "",
            f"Plate layout: {stem}_separated_plate.3mf  (gap {gap_mm:.0f} mm, {orient_note})",
            f"Reassembly check: {reassembly.get('summary', '')}",
            "",
            "Individual parts (each centred on z = 0):",
        ]

        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(plate_3mf, arcname=os.path.basename(plate_3mf))
            if guide_png and os.path.isfile(guide_png):
                zf.write(guide_png, arcname="ASSEMBLY_GUIDE.png")

            for group_name, items in groups:
                dropped = drop_group_to_bed(
                    items, center_xy=True, auto_orient=auto_orient, overhang_deg=overhang_deg
                )
                lows, highs = _group_bounds(dropped)
                sx, sy, sz = (float(highs[k] - lows[k]) for k in range(3))

                if group_name == "display_stand":
                    stand_3mf = os.path.join(tmp, "display_stand.3mf")
                    write_3mf(dropped, stand_3mf)
                    zf.write(stand_3mf, arcname="parts/display_stand.3mf")
                    for ch, m in dropped:
                        stl_p = os.path.join(tmp, f"{ch.label()}.stl")
                        m.export(stl_p)
                        zf.write(stl_p, arcname=f"parts/stand/{ch.label()}.stl")
                    manifest_lines.append(
                        f"  - parts/display_stand.3mf  ({len(dropped)} sub-parts aligned; "
                        f"{sx:.1f} x {sy:.1f} x {sz:.1f} mm)"
                    )
                else:
                    ch, m = dropped[0]
                    meta_m = getattr(m, "metadata", None)
                    cpk_els = meta_m.get("cpk_elements") if isinstance(meta_m, dict) else None
                    if cpk_els:
                        tag = "CPK: " + ", ".join(cpk_els)
                    else:
                        rgb = color_by_id.get(id(items[0][0]), (0.7, 0.7, 0.7))
                        tag = _rgb_to_3mf_hex(rgb)[:7]
                    part_3mf = os.path.join(tmp, f"{group_name}.3mf")
                    part_stl = os.path.join(tmp, f"{group_name}.stl")
                    write_3mf([(ch, m)], part_3mf)
                    m.export(part_stl)
                    zf.write(part_3mf, arcname=f"parts/{group_name}.3mf")
                    zf.write(part_stl, arcname=f"parts/{group_name}.stl")
                    ostats = meta_m.get("orient_stats") if isinstance(meta_m, dict) else None
                    onote = f" — {ostats['summary']}" if isinstance(ostats, dict) and ostats.get("summary") else ""
                    manifest_lines.append(
                        f"  - parts/{group_name}.3mf / .stl  [{tag}]  "
                        f"{ch.display_name()}  ({sx:.1f} x {sy:.1f} x {sz:.1f} mm){onote}"
                    )

            if steps:
                manifest_lines.extend(["", "Recommended rebuild sequence:"])
                manifest_lines.extend(f"  {s}" for s in steps)
            if reassembly.get("warnings"):
                manifest_lines.extend(["", "Reassembly warnings:"])
                manifest_lines.extend(f"  ! {w}" for w in reassembly["warnings"])

            zf.writestr("PARTS.txt", "\n".join(manifest_lines) + "\n")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return path


# --------------------------------------------------------------------------
# STL (per-chain fallback)
# --------------------------------------------------------------------------
def write_stls(built: List[BuiltChain], out_dir: str) -> List[str]:
    """Write one STL per chain into ``out_dir``; return the list of paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for chain, mesh in built:
        p = os.path.join(out_dir, f"{chain.label()}.stl")
        mesh.export(p)
        paths.append(p)
    return paths


def write_stl_zip(built: List[BuiltChain], path: str) -> str:
    """Bundle per-chain STLs into a single zip for easy download.

    The scratch directory holding the loose STLs is removed once they are in
    the zip.  It used to be left behind: every STL export leaked one
    ``printein_stl_*`` directory of full-resolution meshes into the system
    temp directory, where nothing swept it -- ``_sweep_output_root`` only ever
    looks inside ``OUTPUT_ROOT``.  In the container that directory is part of
    the writable layer, i.e. the host disk, and it was half of what filled it
    on 2026-09-02.
    """
    tmp = tempfile.mkdtemp(prefix="printein_stl_")
    try:
        paths = write_stls(built, tmp)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in paths:
                zf.write(p, arcname=os.path.basename(p))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return path


# --------------------------------------------------------------------------
# GLB (interactive preview)
# --------------------------------------------------------------------------
# Bright marker colours for preview highlights (never part of printable 3MF/STL).
_MAGNET_MARKER_RGBA = np.array([255, 0, 230, 255], dtype=np.uint8)
_SNAP_MARKER_RGBA = np.array([0, 210, 220, 255], dtype=np.uint8)


def _marker_geoms(markers):
    """Bright placeholder solids showing where magnets or snap locks sit (preview only)."""
    geoms = []
    for mk in markers or []:
        center = np.asarray(mk["center"], float)
        axis = np.asarray(mk["axis"], float)
        height = 2.0 * float(mk["thickness"])
        transform = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], axis)
        transform[:3, 3] = center
        if mk.get("shape") == "square":
            d = float(mk["diameter"])
            g = trimesh.creation.box(extents=(d, d, height), transform=transform)
        else:
            g = trimesh.creation.cylinder(
                radius=float(mk["diameter"]) / 2.0, height=height, transform=transform)
        rgba = _SNAP_MARKER_RGBA if mk.get("kind") == "snap_lock" else _MAGNET_MARKER_RGBA
        g.visual = trimesh.visual.ColorVisuals(mesh=g, face_colors=rgba)
        geoms.append(g)
    return geoms


def build_scene(built: List[BuiltChain], markers=None) -> trimesh.Scene:
    """Assemble a coloured trimesh.Scene (one node per chain) for preview.

    ``markers`` (magnet placements from the connections pass) are added as bright
    highlight solids so the user can see where magnets will sit — preview only,
    never part of the printable 3MF/STL.
    """
    scene = trimesh.Scene()
    palette = object_colors(built)
    for i, (chain, mesh) in enumerate(built):
        m = mesh.copy()
        face_cols = _mesh_face_colors(mesh)
        if face_cols is not None:
            rgb_arr = np.clip(np.asarray(face_cols, float), 0.0, 1.0)
            alpha = np.ones((len(rgb_arr), 1), dtype=float)
            rgba = (np.hstack([rgb_arr, alpha]) * 255.0).astype(np.uint8)
        else:
            r, g, b = palette[i]
            rgba = (np.array([r, g, b, 1.0]) * 255).astype(np.uint8)
        m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=rgba)
        scene.add_geometry(m, node_name=chain.label(), geom_name=chain.label())
    for k, geom in enumerate(_marker_geoms(markers)):
        name = f"magnet_{k}"
        scene.add_geometry(geom, node_name=name, geom_name=name)
    return scene


def write_glb(built: List[BuiltChain], path: str, markers=None) -> str:
    """Export a coloured GLB (used by the preview), with optional magnet markers."""
    scene = build_scene(built, markers=markers)
    scene.export(path)
    return path
