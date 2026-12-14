"""Reassembly verification and visual assembly guide generation.

When a complex is printed as separate pieces (per chain, ligand, and stand),
this module checks that touching pieces can physically slide/mate back together
without colliding, and renders a multi-panel ``ASSEMBLY_GUIDE.png`` showing:

1. The assembled complex with numbered part callouts.
2. An exploded assembly diagram with mating axes & joint types.
3. The separated z = 0 print-bed map matching the exported plate.
4. A numbered parts table and step-by-step reassembly sequence.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_closing, binary_erosion
from scipy.spatial import cKDTree

from .config import MoleculeType, color_for_index, ligand_legend_color, _palette_index


# ---------------------------------------------------------------------------
# Helpers & typography
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, float)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=float)


def _load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _part_rgb(chain, mesh, idx: int, params=None) -> Tuple[float, float, float]:
    own = getattr(chain, "color", None)
    if own is not None:
        return tuple(float(c) for c in own[:3])
    cpk = ligand_legend_color(chain, mesh, params)
    if cpk is not None:
        return cpk
    pidx = getattr(chain, "index", None)
    return color_for_index(idx if pidx is None else int(pidx))


def _rgb_255(rgb: Sequence[float]) -> Tuple[int, int, int]:
    return tuple(max(0, min(255, int(round(float(c) * 255)))) for c in rgb[:3])


def _sample_points(mesh, limit: int = 400, seed: int = 0) -> np.ndarray:
    verts = np.asarray(mesh.vertices, float)
    if len(verts) <= limit:
        return verts
    idx = np.random.default_rng(seed).choice(len(verts), limit, replace=False)
    return verts[idx]


def _fibonacci_directions(n: int = 92) -> np.ndarray:
    """Return ``n`` well-spaced unit directions over the unit sphere."""
    n = max(12, int(n))
    ga = np.pi * (3.0 - np.sqrt(5.0))
    dirs = []
    for i in range(n):
        y = 1.0 - (i / float(n - 1)) * 2.0
        r = float(np.sqrt(max(0.0, 1.0 - y * y)))
        theta = ga * i
        dirs.append(_unit([np.cos(theta) * r, y, np.sin(theta) * r]))
    return np.array(dirs, dtype=float)


_FIBONACCI_DIRS = _fibonacci_directions(92)


def _zbuf_blocked_metrics(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    direction: np.ndarray,
    cell: float,
    tol: float = 0.8,
) -> Tuple[float, float]:
    """Return ``(blocked_area_fraction, max_penetration_mm)`` when sliding B along ``direction``.

    Uses an exact 2D orthographic z-buffer onto the plane perpendicular to
    ``direction``: if any point of stationary solid A has a higher projection
    along ``direction`` than a point of moving solid B in the same column (by
    more than ``tol`` mm), translating B straight along ``+direction`` to
    infinity must intersect A.
    """
    d = _unit(direction)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, ref)
    e1 /= float(np.linalg.norm(e1)) or 1.0
    e2 = np.cross(d, e1)

    bx = verts_b @ e1
    by = verts_b @ e2
    bz = verts_b @ d
    x0, x1 = float(bx.min()), float(bx.max())
    y0, y1 = float(by.min()), float(by.max())

    c = max(0.35, float(cell))
    span_x = max(c, x1 - x0)
    span_y = max(c, y1 - y0)
    nx = int(np.ceil(span_x / c)) + 1
    ny = int(np.ceil(span_y / c)) + 1
    if max(nx, ny) > 220:
        c = max(span_x, span_y) / 219.0
        nx = max(1, int(np.ceil(span_x / c)) + 1)
        ny = max(1, int(np.ceil(span_y / c)) + 1)

    ax = verts_a @ e1
    ay = verts_a @ e2
    in_a = (ax >= x0) & (ax <= x1) & (ay >= y0) & (ay <= y1)
    if not np.any(in_a):
        return 0.0, 0.0

    az = verts_a[in_a] @ d
    aix = np.clip(((ax[in_a] - x0) / c).astype(np.int32), 0, nx - 1)
    aiy = np.clip(((ay[in_a] - y0) / c).astype(np.int32), 0, ny - 1)
    bix = np.clip(((bx - x0) / c).astype(np.int32), 0, nx - 1)
    biy = np.clip(((by - y0) / c).astype(np.int32), 0, ny - 1)

    a_max = np.full((nx, ny), -np.inf, dtype=float)
    np.maximum.at(a_max, (aix, aiy), az)
    b_min = np.full((nx, ny), np.inf, dtype=float)
    np.minimum.at(b_min, (bix, biy), bz)

    b_occ = np.isfinite(b_min)
    b_count = int(np.count_nonzero(b_occ))
    if b_count == 0:
        return 0.0, 0.0
    raw_ov = b_occ & np.isfinite(a_max) & ((a_max - b_min) > tol)
    if not np.any(raw_ov):
        return 0.0, 0.0
    if nx >= 4 and ny >= 4:
        ov = binary_erosion(binary_closing(raw_ov))
        if not np.any(ov):
            return 0.0, 0.0
    else:
        ov = raw_ov
    blocked_frac = float(np.count_nonzero(ov)) / float(b_count)
    max_depth = float(np.max(a_max[ov] - b_min[ov]))
    return blocked_frac, max_depth


def is_pair_linearly_clear(
    mesh_a,
    mesh_b,
    extra_dirs: Optional[Sequence[np.ndarray]] = None,
    max_verts: int = 25000,
) -> Tuple[bool, np.ndarray, float, float]:
    """Check if two meshes can be linearly separated without collision to infinity.

    Always projects the smaller part against the larger stationary host so thin
    peptides/ligands or curved pockets cannot sneak past coarse distance caps.
    Returns ``(clear, best_direction, best_blocked_frac, best_depth_mm)`` where
    ``best_direction`` points along B's exit relative to A when A is larger.
    """
    va_all = np.asarray(getattr(mesh_a, "vertices", mesh_a), dtype=float)
    vb_all = np.asarray(getattr(mesh_b, "vertices", mesh_b), dtype=float)
    if len(va_all) == 0 or len(vb_all) == 0:
        return True, np.array([0.0, 0.0, 1.0], dtype=float), 0.0, 0.0

    va = va_all[::max(1, len(va_all) // max_verts)] if len(va_all) > max_verts else va_all
    vb = vb_all[::max(1, len(vb_all) // max_verts)] if len(vb_all) > max_verts else vb_all

    # Move whichever part has smaller bounding-box volume relative to the larger
    ext_a = np.maximum(0.1, va.max(axis=0) - va.min(axis=0))
    ext_b = np.maximum(0.1, vb.max(axis=0) - vb.min(axis=0))
    vol_a = float(np.prod(ext_a))
    vol_b = float(np.prod(ext_b))

    swapped = vol_a < vol_b
    if swapped:
        stat_v, mov_v, mov_ext = vb, va, ext_a
    else:
        stat_v, mov_v, mov_ext = va, vb, ext_b

    com_stat = stat_v.mean(axis=0)
    com_mov = mov_v.mean(axis=0)
    cvec = _unit(com_mov - com_stat)

    cand_dirs: List[np.ndarray] = []
    if extra_dirs:
        for ax in extra_dirs:
            u = _unit(ax)
            cand_dirs.append(-u if swapped else u)
            cand_dirs.append(u if swapped else -u)
    cand_dirs.append(cvec)
    cand_dirs.append(-cvec)
    for u in _FIBONACCI_DIRS:
        if not any(float(np.dot(u, d)) > 0.975 for d in cand_dirs):
            cand_dirs.append(u)

    min_ext_mov = float(np.min(mov_ext))
    cell = min(1.5, max(0.35, min_ext_mov / 10.0))

    best_dir = cvec
    best_frac = 1.0
    best_depth = 1e9
    for d in cand_dirs:
        frac, dep = _zbuf_blocked_metrics(stat_v, mov_v, d, cell=cell, tol=0.8)
        if frac == 0.0:
            best_dir, best_frac, best_depth = d, 0.0, 0.0
            break
        if (frac, dep) < (best_frac, best_depth):
            best_dir, best_frac, best_depth = d, frac, dep

    small_part = min_ext_mov < 12.0
    blocked = (
        (best_frac >= 0.04 and best_depth >= 3.0)
        or (best_frac >= 0.02 and best_depth >= 12.0)
        or (small_part and best_frac >= 0.06 and best_depth >= 1.5)
    )
    clear = not blocked
    out_dir = -best_dir if swapped else best_dir
    return clear, _unit(out_dir), float(best_frac), float(best_depth)


# ---------------------------------------------------------------------------
# Reassembly clearance check
# ---------------------------------------------------------------------------
def _marker_pair_axes(parts, markers) -> Dict[Tuple[int, int], List[Tuple[str, np.ndarray]]]:
    """Associate each preview marker with the two nearest non-stand parts."""
    out: Dict[Tuple[int, int], List[Tuple[str, np.ndarray]]] = {}
    if not markers or len(parts) < 2:
        return out
    trees = [cKDTree(_sample_points(m, 350, seed=k)) for k, (_i, _c, m) in enumerate(parts)]
    for mk in markers:
        ctr = np.asarray(mk.get("center", [0.0, 0.0, 0.0]), float)
        axis = _unit(mk.get("axis", [0.0, 0.0, 1.0]))
        kind = str(mk.get("kind") or "magnet")
        dists = []
        for k, tr in enumerate(trees):
            d, _ = tr.query(ctr, k=1)
            dists.append((float(d), k))
        dists.sort()
        i, j = dists[0][1], dists[1][1]
        if i > j:
            i, j = j, i
            axis = -axis
        out.setdefault((i, j), []).append((kind, axis))
    return out


def _conn_pair_label(connections, cid_a: str, cid_b: str, src_a, src_b) -> str:
    for c in connections or []:
        if src_a is not None and src_b is not None and c.get("ai") is not None and c.get("bi") is not None:
            if {c["ai"], c["bi"]} == {src_a, src_b}:
                return str(c.get("method") or "fit")
        elif {c.get("a"), c.get("b")} == {cid_a, cid_b}:
            return str(c.get("method") or "fit")
    return "fit"


def check_reassemblability(
    assembled_built: Sequence[Tuple[object, object]],
    connections=None,
    markers=None,
) -> dict:
    """Verify whether touching separated parts have a collision-free assembly path."""
    mol_parts = [
        (i, ch, mesh)
        for i, (ch, mesh) in enumerate(assembled_built)
        if getattr(ch, "mtype", None) != MoleculeType.STAND
        and not str(getattr(ch, "split_tag", "") or "").startswith("pin")
        and mesh is not None and len(getattr(mesh, "faces", ())) > 0
    ]
    if len(mol_parts) < 2:
        return {
            "all_clear": True,
            "pairs": [],
            "warnings": [],
            "summary": "Single molecular part — no complex reassembly needed.",
        }

    marker_axes = _marker_pair_axes(mol_parts, markers)
    surf_clouds = [_sample_points(m, 500, seed=k) for k, (_i, _c, m) in enumerate(mol_parts)]
    trees = [cKDTree(pts) for pts in surf_clouds]

    pairs = []
    warnings = []
    for a_pos in range(len(mol_parts)):
        orig_a, ch_a, m_a = mol_parts[a_pos]
        for b_pos in range(a_pos + 1, len(mol_parts)):
            orig_b, ch_b, m_b = mol_parts[b_pos]
            # Bounding-box proximity guard
            if np.any(m_a.bounds[0] - 3.0 > m_b.bounds[1]) or np.any(m_b.bounds[0] - 3.0 > m_a.bounds[1]):
                if (a_pos, b_pos) not in marker_axes:
                    continue
            dists, _ = trees[b_pos].query(surf_clouds[a_pos], k=1)
            min_gap = float(dists.min()) if len(dists) else 999.0
            mk_list = marker_axes.get((a_pos, b_pos), [])
            if min_gap > 2.5 and not mk_list:
                continue

            extra_axes = [ax for _kind, ax in mk_list] if mk_list else None
            clear, best_dir, _best_frac, _best_depth = is_pair_linearly_clear(
                m_a, m_b, extra_dirs=extra_axes
            )

            jtype = (
                mk_list[0][0]
                if mk_list
                else _conn_pair_label(
                    connections,
                    getattr(ch_a, "chain_id", ""),
                    getattr(ch_b, "chain_id", ""),
                    getattr(ch_a, "index", None),
                    getattr(ch_b, "index", None),
                )
            )
            if jtype == "none":
                jtype = "fit"

            note = "Clear slide-in path" if clear else "Tight pocket / interlocked"
            if not clear:
                warnings.append(
                    f"Reassembly caution: {ch_a.display_name()} and {ch_b.display_name()} "
                    f"interlock tightly — check insertion clearance or enable Split host / Magnets / Snap-fit."
                )

            pairs.append({
                "a": orig_a,
                "b": orig_b,
                "a_pos": a_pos,
                "b_pos": b_pos,
                "a_name": ch_a.display_name(),
                "b_name": ch_b.display_name(),
                "joint_type": jtype,
                "clear": clear,
                "direction": [round(float(v), 4) for v in best_dir],
                "note": note,
            })

    all_clear = all(p["clear"] for p in pairs)
    if not pairs:
        summary = "Parts are spatially separate (or stand-mounted)."
    elif all_clear:
        summary = f"All {len(pairs)} interface(s) have a clear linear assembly path."
    else:
        n_tight = sum(1 for p in pairs if not p["clear"])
        summary = f"{n_tight} of {len(pairs)} interface(s) interlock tightly — review guide."
    return {
        "all_clear": all_clear,
        "pairs": pairs,
        "warnings": warnings,
        "summary": summary,
    }


def assembly_steps(
    assembled_built: Sequence[Tuple[object, object]],
    reassembly: dict,
) -> List[str]:
    """Generate a numbered, plain-English assembly order for the printed parts."""
    mol = [
        (k, ch, m)
        for k, (ch, m) in enumerate(assembled_built)
        if getattr(ch, "mtype", None) != MoleculeType.STAND
    ]
    has_stand = any(getattr(c, "mtype", None) == MoleculeType.STAND for c, _m in assembled_built)
    if not mol:
        return []

    num_by_orig = {k: idx + 1 for idx, (k, _ch, _m) in enumerate(mol)}
    name_by_orig = {k: ch.display_name() for k, ch, _m in mol}
    is_lig = {k: getattr(ch, "mtype", None) == MoleculeType.LIGAND for k, ch, _m in mol}

    def _size_key(item):
        k, ch, m = item
        ext = m.bounds[1] - m.bounds[0]
        return (1 if is_lig[k] else 0, -float(ext[0] * ext[1] * ext[2]))

    root_k = min(mol, key=_size_key)[0]
    steps = [f"1. Start with base part #{num_by_orig[root_k]} ({name_by_orig[root_k]})."]

    adj: Dict[int, List[Tuple[int, dict]]] = {k: [] for k, _c, _m in mol}
    for p in reassembly.get("pairs", []):
        adj[p["a"]].append((p["b"], p))
        adj[p["b"]].append((p["a"], p))

    seen = {root_k}
    q = deque([root_k])
    verb_map = {
        "snap_lock": "Click snap-fit key into lock",
        "magnet": "Insert magnets and snap together",
        "bridge": "Mate across bridge joint",
    }

    while len(seen) < len(mol):
        if not q:
            rem = [item[0] for item in sorted(mol, key=_size_key) if item[0] not in seen]
            if not rem:
                break
            nxt = rem[0]
            seen.add(nxt)
            q.append(nxt)
            steps.append(f"{len(steps) + 1}. Position part #{num_by_orig[nxt]} ({name_by_orig[nxt]}).")
            continue
        cur = q.popleft()
        for nb, pair in adj.get(cur, []):
            if nb in seen:
                continue
            seen.add(nb)
            q.append(nb)
            jtype = pair.get("joint_type", "fit")
            verb = verb_map.get(jtype, "Seat into pocket / mate")
            warn = " (tight fit)" if not pair.get("clear", True) else ""
            steps.append(
                f"{len(steps) + 1}. {verb}: attach #{num_by_orig[nb]} ({name_by_orig[nb]}) "
                f"to #{num_by_orig[cur]}{warn}."
            )

    if has_stand:
        steps.append(
            f"{len(steps) + 1}. Assemble display stand (pins/columns if separate) and seat complex onto cradles."
        )
    return steps


# ---------------------------------------------------------------------------
# Fast 3D triangle rasterizer & multi-panel PNG composer
# ---------------------------------------------------------------------------
def _cam_basis(az_deg: float, el_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    fwd = _unit([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el)])
    up0 = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(fwd, up0)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        right = _unit(right)
    up = _unit(np.cross(right, fwd))
    return right, up, fwd


def _render_meshes_into_box(
    draw: ImageDraw.ImageDraw,
    items: Sequence[Tuple[object, object, Tuple[float, float, float]]],
    box: Tuple[int, int, int, int],
    basis: Tuple[np.ndarray, np.ndarray, np.ndarray],
    max_faces_per_part: int = 2400,
    pad: int = 26,
) -> Optional[Tuple[float, float, float, float]]:
    """Project and draw shaded meshes inside ``box = (x0, y0, x1, y1)``."""
    right, up, fwd = basis
    if not items:
        return None

    all_u = []
    all_v = []
    prepared = []
    for _ch, mesh, base_rgb in items:
        verts = np.asarray(mesh.vertices, float)
        faces = np.asarray(mesh.faces, int)
        if len(verts) == 0 or len(faces) == 0:
            continue

        meta = getattr(mesh, "metadata", None)
        fc = meta.get("face_colors") if isinstance(meta, dict) else None
        if fc is not None and len(fc) != len(faces):
            fc = None

        if len(faces) > max_faces_per_part:
            step = max(1, len(faces) // max_faces_per_part)
            faces = faces[::step]
            if fc is not None:
                fc = fc[::step]

        u_v = verts @ right
        v_v = verts @ up
        d_v = verts @ fwd
        all_u.append(u_v)
        all_v.append(v_v)

        tri = verts[faces]
        e1 = tri[:, 1] - tri[:, 0]
        e2 = tri[:, 2] - tri[:, 0]
        fn = np.cross(e1, e2)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.divide(fn, np.maximum(fn_len, 1e-9))

        # Keep faces pointing toward camera (dot(fn, fwd) < 0)
        vis = (fn @ fwd) < 0.02
        if not np.any(vis):
            continue
        faces_vis = faces[vis]
        fn_vis = fn[vis]
        d_tri = d_v[faces_vis].mean(axis=1)

        l1 = _unit([-0.35, -0.50, 0.78])
        l2 = _unit([0.60, 0.25, 0.45])
        shade = (
            0.36
            + 0.52 * np.maximum(0.0, fn_vis @ l1)
            + 0.16 * np.maximum(0.0, fn_vis @ l2)
        )
        if fc is not None:
            rgb_tri = np.clip(np.asarray(fc[vis], float), 0.0, 1.0)
        else:
            rgb_tri = np.broadcast_to(np.asarray(base_rgb, float), (len(faces_vis), 3))

        cols = np.clip(rgb_tri * shade[:, None] * 255.0, 0, 255).astype(np.uint8)
        prepared.append((u_v, v_v, faces_vis, d_tri, cols))

    if not all_u or not prepared:
        return None

    u_cat = np.concatenate(all_u)
    v_cat = np.concatenate(all_v)
    u_min, u_max = float(u_cat.min()), float(u_cat.max())
    v_min, v_max = float(v_cat.min()), float(v_cat.max())
    span_u = max(1e-3, u_max - u_min)
    span_v = max(1e-3, v_max - v_min)

    x0, y0, x1, y1 = box
    w_box = max(20, (x1 - x0) - 2 * pad)
    h_box = max(20, (y1 - y0) - 2 * pad)
    scale = min(w_box / span_u, h_box / span_v)
    cx = 0.5 * (x0 + x1) - scale * 0.5 * (u_min + u_max)
    cy = 0.5 * (y0 + y1) + scale * 0.5 * (v_min + v_max)

    # Combine triangles across all items in the panel for global painter's sort
    polys = []
    depths = []
    colors = []
    for u_v, v_v, faces_vis, d_tri, cols in prepared:
        sx = cx + scale * u_v
        sy = cy - scale * v_v
        pts = np.stack([sx[faces_vis], sy[faces_vis]], axis=2)
        polys.append(pts)
        depths.append(d_tri)
        colors.append(cols)

    all_pts = np.concatenate(polys, axis=0)
    all_depths = np.concatenate(depths, axis=0)
    all_cols = np.concatenate(colors, axis=0)

    order = np.argsort(-all_depths, kind="mergesort")
    pts_sorted = all_pts[order].tolist()
    cols_sorted = [tuple(c) for c in all_cols[order].tolist()]

    for tri_pts, rgb in zip(pts_sorted, cols_sorted):
        flat = [
            (tri_pts[0][0], tri_pts[0][1]),
            (tri_pts[1][0], tri_pts[1][1]),
            (tri_pts[2][0], tri_pts[2][1]),
        ]
        draw.polygon(flat, fill=rgb)

    return (cx, cy, scale, 0.0)


def _proj_pt(pt: np.ndarray, basis: Tuple[np.ndarray, np.ndarray, np.ndarray], proj_meta) -> Tuple[float, float]:
    right, up, _fwd = basis
    cx, cy, scale, _ = proj_meta
    u = float(np.dot(pt, right))
    v = float(np.dot(pt, up))
    return cx + scale * u, cy - scale * v


def _draw_badge(draw: ImageDraw.ImageDraw, x: float, y: float, label: str,
                fill_rgb: Tuple[int, int, int], font, radius: int = 12) -> None:
    draw.ellipse((x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
                 fill=(255, 255, 255))
    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                 fill=fill_rgb, outline=(32, 36, 42), width=2)
    lum = 0.299 * fill_rgb[0] + 0.587 * fill_rgb[1] + 0.114 * fill_rgb[2]
    fg = (20, 24, 28) if lum > 155 else (255, 255, 255)
    draw.text((x, y), label, fill=fg, font=font, anchor="mm")


def _spread_badge_positions(raw_pts: List[Tuple[float, float]], min_dist: float = 28.0) -> List[Tuple[float, float]]:
    pts = [list(p) for p in raw_pts]
    n = len(pts)
    for _ in range(18):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = pts[j][0] - pts[i][0]
                dy = pts[j][1] - pts[i][1]
                d = math.hypot(dx, dy)
                if d < min_dist:
                    ux, uy = (dx / d, dy / d) if d > 1e-3 else (1.0, 0.25)
                    push = 0.5 * (min_dist - d) + 0.5
                    pts[i][0] -= ux * push
                    pts[i][1] -= uy * push
                    pts[j][0] += ux * push
                    pts[j][1] += uy * push
                    moved = True
        if not moved:
            break
    return [(p[0], p[1]) for p in pts]


def _draw_dashed_arrow(draw: ImageDraw.ImageDraw, p0: Tuple[float, float], p1: Tuple[float, float],
                       color: Tuple[int, int, int], width: int = 2) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 4.0:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    dash = 7.0
    gap = 5.0
    pos = 0.0
    while pos < dist - 4.0:
        end = min(pos + dash, dist - 4.0)
        draw.line((x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end),
                  fill=color, width=width)
        pos += dash + gap
    ah = 8.0
    px, py = -uy, ux
    tip = (x1, y1)
    left = (x1 - ux * ah + px * ah * 0.45, y1 - uy * ah + py * ah * 0.45)
    right = (x1 - ux * ah - px * ah * 0.45, y1 - uy * ah - py * ah * 0.45)
    draw.polygon([tip, left, right], fill=color)


def render_assembly_guide(
    assembled_built: Sequence[Tuple[object, object]],
    separated_built: Sequence[Tuple[object, object]],
    path: str,
    stem: str = "model",
    connections=None,
    markers=None,
    reassembly: Optional[dict] = None,
    params=None,
) -> str:
    """Render a 4-panel visual assembly & print-bed guide PNG to ``path``."""
    if reassembly is None:
        reassembly = check_reassemblability(assembled_built, connections, markers)

    mol_entries = [
        (i, ch, mesh, _part_rgb(ch, mesh, i, params))
        for i, (ch, mesh) in enumerate(assembled_built)
        if getattr(ch, "mtype", None) != MoleculeType.STAND
        and mesh is not None and len(getattr(mesh, "faces", ())) > 0
    ]

    W, H = 1600, 1120
    bg = (246, 248, 250)
    card_bg = (255, 255, 255)
    border = (212, 218, 226)
    ink = (28, 33, 40)
    muted = (96, 106, 118)
    accent = (38, 138, 96)
    warn_col = (196, 110, 24)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(15, bold=False)
    f_h = _load_font(17, bold=True)
    f_b = _load_font(14, bold=True)
    f_s = _load_font(13, bold=False)
    f_badge = _load_font(13, bold=True)

    # Header bar
    draw.rectangle((0, 0, W, 68), fill=card_bg)
    draw.line((0, 68, W, 68), fill=border, width=2)
    draw.text((28, 14), f"{stem} — Assembly & Print Bed Guide", fill=ink, font=f_title)
    n_mol = len(mol_entries)
    n_stand = sum(1 for c, _m in assembled_built if getattr(c, "mtype", None) == MoleculeType.STAND)
    sub_txt = f"{n_mol} molecular part(s)" + (f" + {n_stand} stand piece(s)" if n_stand else "")
    draw.text((28, 44), sub_txt, fill=muted, font=f_s)

    # Reassembly status pill on top right
    all_clear = bool(reassembly.get("all_clear", True))
    pill_col = accent if all_clear else warn_col
    pill_txt = ("✓ " if all_clear else "⚠ ") + str(reassembly.get("summary") or "Checked")
    tw = draw.textlength(pill_txt, font=f_b)
    px0 = max(560, W - 28 - int(tw) - 28)
    draw.rounded_rectangle((px0, 18, W - 24, 52), radius=17, fill=(235, 248, 242) if all_clear else (254, 244, 232),
                           outline=pill_col, width=2)
    draw.text(((px0 + W - 24) / 2, 35), pill_txt, fill=pill_col, font=f_b, anchor="mm")

    # 4 Panel frames
    p1 = (24, 86, 788, 588)     # Top-Left: Assembled 3D
    p2 = (812, 86, 1576, 588)   # Top-Right: Exploded Assembly
    p3 = (24, 608, 788, 1096)   # Bottom-Left: Print Bed z=0
    p4 = (812, 608, 1576, 1096) # Bottom-Right: Parts & Steps

    has_auto_orient = any(
        isinstance(getattr(m, "metadata", None), dict) and bool(m.metadata.get("orient_stats"))
        for _c, m in separated_built
    )
    p3_hint = (
        "Top-down z = 0 plate · auto-oriented for min supports (#ID)"
        if has_auto_orient else
        "Top-down plate layout — match #ID to plate pieces"
    )
    for box, title, hint in (
        (p1, "1. Assembled Complex", "Final target shape with numbered part IDs"),
        (p2, "2. Exploded Assembly & Joint Axes", "Slide parts together along dashed vectors"),
        (p3, "3. Separated Print Bed (z = 0)", p3_hint),
        (p4, "4. Parts List & Build Order", "Recommended print-to-desk assembly sequence"),
    ):
        draw.rounded_rectangle(box, radius=12, fill=card_bg, outline=border, width=2)
        draw.text((box[0] + 18, box[1] + 14), title, fill=ink, font=f_h)
        draw.text((box[0] + 18, box[1] + 36), hint, fill=muted, font=f_s)
        draw.line((box[0] + 12, box[1] + 58, box[2] - 12, box[1] + 58), fill=(232, 236, 242), width=1)

    if not mol_entries:
        img.save(path, format="PNG")
        return path

    iso_basis = _cam_basis(-34.0, 26.0)

    # ---- Panel 1: Assembled 3D view + callout badges ----
    p1_view = (p1[0] + 12, p1[1] + 62, p1[2] - 12, p1[3] - 12)
    p1_items = [(ch, m, rgb) for _orig, ch, m, rgb in mol_entries]
    proj1 = _render_meshes_into_box(draw, p1_items, p1_view, iso_basis)
    if proj1 is not None:
        raw_c1 = []
        for _orig, _ch, m, _rgb in mol_entries:
            cent = np.asarray(m.vertices, float).mean(axis=0)
            raw_c1.append(_proj_pt(cent, iso_basis, proj1))
        spread1 = _spread_badge_positions(raw_c1, min_dist=28.0)
        for idx, ((_orig, _ch, _m, rgb), rpt, spt) in enumerate(zip(mol_entries, raw_c1, spread1)):
            if math.hypot(spt[0] - rpt[0], spt[1] - rpt[1]) > 8:
                draw.line((rpt[0], rpt[1], spt[0], spt[1]), fill=(70, 76, 84), width=2)
            _draw_badge(draw, spt[0], spt[1], str(idx + 1), _rgb_255(rgb), f_badge, radius=12)

    # ---- Panel 2: Exploded Assembly View + Joint Arrows ----
    p2_view = (p2[0] + 12, p2[1] + 62, p2[2] - 12, p2[3] - 12)
    all_verts = np.concatenate([np.asarray(m.vertices, float) for _o, _c, m, _r in mol_entries], axis=0)
    g_center = all_verts.mean(axis=0)
    g_span = float(np.max(all_verts.max(axis=0) - all_verts.min(axis=0)))
    explode_dist = max(14.0, g_span * 0.34)

    # Compute per-part explosion shift using verified pull-out vectors when available
    shifts: Dict[int, np.ndarray] = {}
    for orig, _ch, m, _rgb in mol_entries:
        cent = np.asarray(m.vertices, float).mean(axis=0)
        vec = cent - g_center
        if float(np.linalg.norm(vec)) < 1e-3:
            vec = np.array([1.0, 0.0, 0.0])
        shifts[orig] = _unit(vec) * explode_dist

    # Anchor largest part at origin and pull attached neighbours along their pair vector
    root_orig = max(mol_entries, key=lambda it: len(it[2].vertices))[0]
    shifts[root_orig] = np.zeros(3, dtype=float)
    for pair in reassembly.get("pairs", []):
        a_o, b_o = pair["a"], pair["b"]
        d_vec = np.asarray(pair.get("direction", [1.0, 0.0, 0.0]), float)
        if b_o == root_orig:
            shifts[a_o] = -_unit(d_vec) * explode_dist
        elif a_o == root_orig:
            shifts[b_o] = _unit(d_vec) * explode_dist

    exploded_items = []
    exploded_centers: Dict[int, np.ndarray] = {}
    for orig, ch, m, rgb in mol_entries:
        sh = shifts.get(orig, np.zeros(3))
        mc = m.copy()
        mc.vertices = np.asarray(mc.vertices, float) + sh[None, :]
        exploded_items.append((ch, mc, rgb))
        exploded_centers[orig] = np.asarray(mc.vertices, float).mean(axis=0)

    proj2 = _render_meshes_into_box(draw, exploded_items, p2_view, iso_basis)
    if proj2 is not None:
        raw_c2 = [_proj_pt(exploded_centers[o], iso_basis, proj2) for o, _c, _m, _r in mol_entries]
        spread2 = _spread_badge_positions(raw_c2, min_dist=28.0)
        for pair in reassembly.get("pairs", []):
            pa = _proj_pt(exploded_centers[pair["a"]], iso_basis, proj2)
            pb = _proj_pt(exploded_centers[pair["b"]], iso_basis, proj2)
            arr_col = (14, 152, 168) if pair.get("joint_type") == "snap_lock" else (
                (176, 48, 160) if pair.get("joint_type") == "magnet" else (90, 104, 120)
            )
            _draw_dashed_arrow(draw, pb, pa, arr_col, width=2)
            mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
            jlbl = {"snap_lock": "Snap", "magnet": "Magnet", "bridge": "Bridge"}.get(
                pair.get("joint_type", "fit"), "Fit"
            )
            draw.rounded_rectangle((mx - 22, my - 9, mx + 22, my + 9), radius=5,
                                   fill=(255, 255, 255), outline=arr_col, width=1)
            draw.text((mx, my), jlbl, fill=arr_col, font=_load_font(11, bold=True), anchor="mm")

        for idx, ((_o, _c, _m, rgb), spt) in enumerate(zip(mol_entries, spread2)):
            _draw_badge(draw, spt[0], spt[1], str(idx + 1), _rgb_255(rgb), f_badge, radius=12)

    # ---- Panel 3: Top-down Print Bed Map (z = 0) ----
    p3_view = (p3[0] + 12, p3[1] + 62, p3[2] - 12, p3[3] - 14)
    top_basis = _cam_basis(0.0, 89.9)
    bed_items = []
    bed_mol_entries = []
    idx_by_chain = {id(ch): idx + 1 for idx, (_o, ch, _m, _r) in enumerate(mol_entries)}
    # Match separated items back by original chain index/label if copied
    label_to_num = {}
    for idx, (_o, ch, _m, _r) in enumerate(mol_entries):
        label_to_num.setdefault(ch.label(), []).append(idx + 1)
    used_counts: Dict[str, int] = {}
    orient_by_num: Dict[int, dict] = {}

    for k, (ch, mesh) in enumerate(separated_built):
        if mesh is None or len(getattr(mesh, "faces", ())) == 0:
            continue
        is_stand = getattr(ch, "mtype", None) == MoleculeType.STAND
        rgb = (0.44, 0.48, 0.54) if is_stand else _part_rgb(ch, mesh, k, params)
        bed_items.append((ch, mesh, rgb))
        if not is_stand:
            lbl = ch.label()
            cidx = used_counts.get(lbl, 0)
            used_counts[lbl] = cidx + 1
            num_list = label_to_num.get(lbl, [])
            part_num = num_list[cidx] if cidx < len(num_list) else (idx_by_chain.get(id(ch)) or k + 1)
            bed_mol_entries.append((part_num, ch, mesh, rgb))
            s_meta = getattr(mesh, "metadata", None)
            if isinstance(s_meta, dict) and isinstance(s_meta.get("orient_stats"), dict):
                orient_by_num[part_num] = s_meta["orient_stats"]

    proj3 = _render_meshes_into_box(draw, bed_items, p3_view, top_basis, max_faces_per_part=1800)
    if proj3 is not None:
        raw_c3 = []
        for _num, _ch, m, _rgb in bed_mol_entries:
            cent = np.asarray(m.vertices, float).mean(axis=0)
            raw_c3.append(_proj_pt(cent, top_basis, proj3))
        spread3 = _spread_badge_positions(raw_c3, min_dist=26.0)
        for (pnum, _ch, _m, rgb), spt in zip(bed_mol_entries, spread3):
            _draw_badge(draw, spt[0], spt[1], f"#{pnum}", _rgb_255(rgb), f_badge, radius=13)

    # ---- Panel 4: Parts Table & Build Steps ----
    y_cur = p4[1] + 68
    x_left = p4[0] + 18
    x_right = p4[2] - 18

    draw.text((x_left, y_cur), "Parts Key", fill=ink, font=f_b)
    y_cur += 22
    max_parts_shown = min(len(mol_entries), 10)
    for idx in range(max_parts_shown):
        _o, ch, m, rgb = mol_entries[idx]
        ext = m.bounds[1] - m.bounds[0]
        c255 = _rgb_255(rgb)
        _draw_badge(draw, x_left + 12, y_cur + 9, str(idx + 1), c255, f_badge, radius=10)
        meta = getattr(m, "metadata", None)
        is_cpk = isinstance(meta, dict) and bool(meta.get("cpk_elements"))
        nm = ch.display_name() + (" [CPK]" if is_cpk else "")
        st = orient_by_num.get(idx + 1)
        max_nm = 28 if st else 38
        if len(nm) > max_nm:
            nm = nm[:max_nm - 3] + "…"
        dims = f"{ext[0]:.0f}×{ext[1]:.0f}×{ext[2]:.0f} mm"
        if st:
            red = float(st.get("reduction_pct", 0.0))
            sup = str(st.get("support_level", ""))
            if red >= 5.0:
                dims += f" · -{red:.0f}% ovh ({sup})"
            elif sup:
                dims += f" · {sup}"
        draw.text((x_left + 30, y_cur + 1), nm, fill=ink, font=f_s)
        draw.text((x_right, y_cur + 1), dims, fill=muted, font=f_s, anchor="ra")
        y_cur += 22

    if len(mol_entries) > max_parts_shown:
        draw.text((x_left + 30, y_cur), f"…and {len(mol_entries) - max_parts_shown} more part(s)", fill=muted, font=f_s)
        y_cur += 20

    y_cur += 10
    draw.line((x_left, y_cur, x_right, y_cur), fill=(232, 236, 242), width=1)
    y_cur += 10
    draw.text((x_left, y_cur), "Recommended Rebuild Sequence", fill=ink, font=f_b)
    y_cur += 22

    steps = assembly_steps(assembled_built, reassembly)
    max_chars = 84
    for st in steps:
        if y_cur > p4[3] - 32:
            break
        words = st.split()
        line = ""
        for w in words:
            cand = (line + " " + w).strip()
            if len(cand) > max_chars and line:
                draw.text((x_left, y_cur), line, fill=muted, font=f_s)
                y_cur += 17
                line = "   " + w
            else:
                line = cand
        if line and y_cur <= p4[3] - 20:
            draw.text((x_left, y_cur), line, fill=muted, font=f_s)
            y_cur += 19

    img.save(path, format="PNG")
    return path
