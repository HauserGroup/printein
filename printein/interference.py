"""Resolve interpenetration between separately-built chain solids.

Every chain is meshed **independently from its own atoms**, so at a binding
interface the two solids necessarily overlap: each one's surface is built as if
the other were not there, and both bulge into the shared space.  On screen that
looks right — it is what the complex actually looks like — but the two objects
cannot be printed and assembled, because each occupies volume the other needs.

This pass makes the set of solids *physically disjoint* before anything else
touches them.  It runs whether or not the parts are being connected: two objects
that are simply printed and handed to the user still have to fit together.

**Why the probe radius cannot do this job.**  The SES field is
``EDT(atoms grown by p) − p``; on a convex patch those cancel exactly, leaving a
surface at ``vdW + padding`` regardless of ``p``.  An interface is convex-facing
on both sides, so lowering the probe radius does not move it — it only carves
into concave pockets, opening crevices and risking pinched, non-manifold necks.
Interference is a boolean problem and is solved here with booleans.

**Who gives up the material.**  Under :attr:`InterferenceRule.AUTO`:

* **ligand ↔ anything** — the ligand keeps its true shape and its host is carved.
  This is the whole point of printing a bound ligand: the pocket comes out as an
  exact negative of the drug, so it lifts out and drops back in and you can see
  why it fits.  Carving the ligand instead would take a bite out of the one
  object small enough that a bite destroys it.
* **nucleic ↔ protein** — the nucleic acid keeps its true shape and the protein
  is carved.  This matches the biology (DNA sits in a groove) and it reads as
  intentional: the protein ends up with a socket that is an exact negative of
  the duplex, like a mould, rather than both parts looking bitten.
* **same type** — the larger part keeps its shape and the smaller one is carved,
  which is deterministic and keeps the dominant subunit intact.

:attr:`InterferenceRule.SYMMETRIC` instead has *both* parts retreat out of the
shared volume.  Neither is deformed by the other's shape, at the cost of a gap
where they used to interpenetrate (the connector socket bridges it).  Ligands are
excluded from it and keep their shape either way — see :func:`_carve_target`.

**Clearance.**  Carving with a plain subtraction gives a zero-clearance mate:
geometrically perfect, but FDM parts print a little oversize and would bind.  So
the tool is the *other* part grown by ``fit_clearance_mm`` first.  A true
Minkowski dilation is far too slow here (tens of seconds on a protein-sized
mesh), so the growth is a union of six translated copies — exact along the axes
and a little under between them, which at a 0.1–0.3 mm clearance is well inside
print tolerance.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

_LOG = logging.getLogger(__name__)

from .config import (
    PrintParams, MoleculeType, InterferenceRule, BuriedLigandMode,
    SplitBlockingMode, MagnetShape,
)
from .chains import Chain
from .representations import _manifold


#: Unit directions used to approximate a spherical dilation by a union of
#: translated copies.  Six axis directions, not the fourteen that adding the cube
#: corners would give: this union is the single most expensive thing in the whole
#: pass (it was 8 s of a 24 s build on a five-chain complex, because each call
#: unions that many copies of a large mesh), and the corners more than double it
#: to buy accuracy that a print clearance does not need.
_DILATE_DIRS: np.ndarray = np.array(
    [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
    dtype=float,
)

#: Overlap fragments below this fraction of the largest one are numerical
#: slivers along the interface rim, not real interpenetration lobes.  They are
#: still carved away (the carve uses the whole overlap solid); they are just not
#: offered as connector seats.
_PIECE_MIN_FRACTION = 0.05

#: Never offer more than this many seats from one interface, however finely the
#: overlap decomposes.
_MAX_PIECES = 12

#: Overlaps smaller than this (mm³) are carved away but not reported.  Booleans
#: on organic meshes leave sub-cubic-millimetre slivers wherever two surfaces
#: were built to meet exactly — a collar face against its opposite number, say —
#: and listing those as findings would bury the real ones.
_REPORT_MIN_MM3 = 0.5


# --------------------------------------------------------------------------
# Small manifold helpers
# --------------------------------------------------------------------------
def _volume(man) -> float:
    """Enclosed volume of a manifold, tolerant of ``volume`` being a property.

    ``manifold3d`` has shipped ``Manifold.volume`` both ways across releases and
    this is called often enough that going via a trimesh conversion (what
    :func:`_manifold.volume` does) would be wasteful.
    """
    if man is None or man.is_empty():
        return 0.0
    try:
        v = man.volume
        return float(abs(v() if callable(v) else v))
    except Exception:
        return _manifold.volume(man)


def _components(man) -> int:
    try:
        return len(man.decompose())
    except Exception:
        return 1


#: Six axis directions grow an axis-facing surface by the full amount and a
#: corner-facing one by ``cos(54.7°) ≈ 0.58``, so the requested amount is scaled
#: up to put the spread either side of nominal rather than all below it.  At the
#: default 0.15 mm clearance that is 0.11 mm at the tightest and 0.19 mm at the
#: loosest — both comfortably inside what an FDM mating surface cares about, and
#: the anisotropy is invisible on an organic shape.
_DILATE_COMPENSATION = 1.25


def dilate(man, amount: float):
    """Grow ``man`` outward by roughly ``amount`` mm in every direction.

    Union of translated copies (see the module docstring) — orders of magnitude
    faster than a true Minkowski sum and accurate enough for a print clearance.
    Returns ``man`` unchanged for a non-positive amount.
    """
    if man is None or amount <= 0.0 or man.is_empty():
        return man
    offsets = _DILATE_DIRS * (float(amount) * _DILATE_COMPENSATION)
    return _manifold.union([man.translate(tuple(v)) for v in offsets])


def _centroid_and_extent(man) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """``(centre of mass, thin-axis unit vector)`` of one overlap fragment.

    An interference lobe is a *lens*: wide across the interface, thin through
    it.  Its smallest principal direction is therefore the interface normal, and
    it is far better conditioned than any single nearest-point pair — which is
    the whole reason a seat derived from the overlap sits square.  The sign is
    arbitrary here; the caller orients it.
    """
    try:
        mesh = _manifold.to_trimesh(man)
    except Exception:
        return None, None
    verts = np.asarray(mesh.vertices, float)
    if len(verts) < 4:
        return None, None
    try:
        center = np.asarray(mesh.center_mass, float)
    except Exception:
        center = verts.mean(axis=0)
    try:
        _u, _s, vh = np.linalg.svd(verts - verts.mean(axis=0), full_matrices=False)
    except Exception:
        return center, None
    if len(vh) < 3:
        return center, None
    thin = vh[-1]
    n = float(np.linalg.norm(thin))
    return center, (thin / n if n > 1e-12 else None)


# --------------------------------------------------------------------------
# Overlap detection
# --------------------------------------------------------------------------
@dataclass
class OverlapPiece:
    """One connected lobe of interpenetration between two chains."""

    center: np.ndarray          # centre of mass of the lobe
    normal: np.ndarray          # interface normal (thin axis), sign unset
    volume: float               # mm³ of shared material


@dataclass
class Overlap:
    """All the interpenetration between one pair of chains."""

    i: int
    j: int
    solid: object = None        # the intersection manifold
    volume: float = 0.0
    pieces: List[OverlapPiece] = field(default_factory=list)
    #: Bounding box of every connected lobe, *unfiltered* — the carve has to
    #: cover all of them, including the slivers that are too small to be worth
    #: offering as a connector seat.
    boxes: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"a": self.i, "b": self.j, "volume_mm3": round(self.volume, 2),
                "lobes": len(self.pieces)}


def _bounds(man):
    """``(lo, hi)`` of a manifold's bounding box, or ``None`` if unavailable."""
    try:
        bb = man.bounding_box()
        return np.array(bb[:3], float), np.array(bb[3:], float)
    except Exception:
        return None


def _boxes_disjoint(a, b) -> bool:
    """True if two ``(lo, hi)`` boxes provably cannot intersect."""
    if a is None or b is None:
        return False            # unknown: fall through to the real boolean
    return bool(np.any(a[1] < b[0]) or np.any(b[1] < a[0]))


def pair_overlaps(mans, want_pieces: bool = True,
                  want_boxes: Optional[bool] = None) -> List[Overlap]:
    """Every interpenetrating pair among ``mans``, with its shared solid.

    ``want_boxes`` asks for each lobe's bounding box without the rest of the
    measurement — that is what the carve localises on, and it is cheap.
    Defaults to following ``want_pieces``, which is what every existing caller
    expects.

    ``want_pieces`` decomposes each overlap into connected lobes and measures
    them, which is what the connector pass uses to seat magnets exactly where
    the parts currently collide — the natural joint positions that the old
    nearest-point search could never find (an unsigned distance reads a deeply
    buried vertex as *far away*, so the deepest contact scored worst).

    Pairs whose bounding boxes do not touch are skipped without a boolean.  That
    is free correctness — two solids inside disjoint boxes cannot share a point —
    and it stops the quadratic cost from mattering.  It matters now because
    ligands multiplied the object count: a haemoglobin with its four haems is 8
    objects, so 28 pairs instead of 6, and all but a handful are a protein and a
    drug at opposite ends of the model.
    """
    # Boxes default to following want_pieces, so a caller that never asked
    # sees exactly what it always did.
    boxes_wanted = want_pieces if want_boxes is None else bool(want_boxes)
    out: List[Overlap] = []
    n = len(mans)
    boxes = [_bounds(m) for m in mans]
    for i in range(n):
        for j in range(i + 1, n):
            if _boxes_disjoint(boxes[i], boxes[j]):
                continue
            try:
                solid = _manifold.intersection(mans[i], mans[j])
            except Exception:
                continue
            if solid is None or solid.is_empty():
                continue
            ov = Overlap(i=i, j=j, solid=solid, volume=_volume(solid))
            if ov.volume <= 0.0:
                continue
            if want_pieces:
                ov.pieces, ov.boxes = _measure_pieces(solid)
            elif boxes_wanted:
                ov.boxes = _lobe_boxes(solid)
            out.append(ov)
    return out


def _lobe_boxes(solid) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Just the bounding box of every lobe — no centroids, no principal axes.

    This is the half of :func:`_measure_pieces` the *carve* needs.  The other
    half — a centroid and a thin axis per lobe, each costing a mesh conversion
    and an SVD — is for the connector seat search, and the two were tied to one
    flag.  Switching the expensive measurement off therefore also emptied
    ``ov.boxes``, and :func:`_carve_tool` silently lost its entire localisation:
    with no boxes it falls back to a single box around the whole overlap, which
    its own docstring explains saves nothing on a duplex.  The local solid then
    grows from a few thousand triangles toward the whole chain, and the dilation
    with it — measured 250ms against 2,750ms.
    """
    try:
        chunks = solid.decompose() or [solid]
    except Exception:
        chunks = [solid]
    boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    for chunk in chunks:
        if chunk is None or chunk.is_empty():
            continue
        if _volume(chunk) <= 0.0:
            continue
        try:
            bb = chunk.bounding_box()
            boxes.append((np.array(bb[:3], float), np.array(bb[3:], float)))
        except Exception:
            pass
    return boxes


def _measure_pieces(solid):
    """``(seat candidates, every lobe's bounding box)`` for one overlap solid."""
    try:
        chunks = solid.decompose() or [solid]
    except Exception:
        chunks = [solid]
    sized: List[Tuple[float, object]] = []
    boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    for chunk in chunks:
        if chunk is None or chunk.is_empty():
            continue
        vol = _volume(chunk)
        if vol <= 0.0:
            continue
        try:
            bb = chunk.bounding_box()
            boxes.append((np.array(bb[:3], float), np.array(bb[3:], float)))
        except Exception:
            pass
        sized.append((vol, chunk))
    if not sized:
        return [], boxes
    # Rank on volume, then measure only what survives.  Volume comes straight
    # from the kernel; a centroid and a principal axis cost a mesh conversion and
    # an SVD each.  The two lines below have always thrown most of that away — a
    # 50-base-pair duplex interferes at every rung, so ~50 lobes were measured in
    # full and 12 were kept.
    sized.sort(key=lambda t: -t[0])
    cutoff = sized[0][0] * _PIECE_MIN_FRACTION
    measured: List[OverlapPiece] = []
    for vol, chunk in sized[:_MAX_PIECES]:
        if vol < cutoff:
            break
        center, normal = _centroid_and_extent(chunk)
        if center is None:
            continue
        measured.append(OverlapPiece(center=center, normal=normal, volume=vol))
    return measured, boxes


# --------------------------------------------------------------------------
# Carving
# --------------------------------------------------------------------------
def _carve_target(chain_a: Chain, chain_b: Chain, vol_a: float, vol_b: float,
                  rule: InterferenceRule) -> str:
    """Which side gives up the shared volume: ``"a"``, ``"b"`` or ``"both"``."""
    a_lig = chain_a.mtype == MoleculeType.LIGAND
    b_lig = chain_b.mtype == MoleculeType.LIGAND
    # A ligand is exempt from SYMMETRIC too, and not as a convenience: symmetric
    # retreat means "both parts give up half the shared volume", and a ligand
    # sitting *inside* its host shares essentially its whole volume, so its half
    # is a bite out of a 20-atom molecule.  The socket-shaped-like-the-drug result
    # is the only useful one, so the rule that produces it is not optional.  Two
    # ligands against each other is not a real configuration (they would be one
    # residue), and if it happens the larger still wins below.
    if a_lig != b_lig:
        return "b" if a_lig else "a"
    if rule == InterferenceRule.SYMMETRIC:
        return "both"
    a_nuc = chain_a.mtype == MoleculeType.NUCLEIC
    b_nuc = chain_b.mtype == MoleculeType.NUCLEIC
    if a_nuc and not b_nuc:
        return "b"          # nucleic keeps its shape; carve the protein
    if b_nuc and not a_nuc:
        return "a"
    return "a" if vol_a < vol_b else "b"     # same type: the larger one wins


def _box(lo, hi):
    """An axis-aligned box manifold spanning ``lo``..``hi``."""
    size = np.asarray(hi, float) - np.asarray(lo, float)
    center = 0.5 * (np.asarray(hi, float) + np.asarray(lo, float))
    return _manifold.Manifold.cube(tuple(size), center=True).translate(tuple(center))


#: Ceiling on how many separate regions one carve is split into.  Each region
#: costs three booleans, so past a handful the per-region saving is swamped;
#: adjacent lobes are merged until the count is under this.
_MAX_CARVE_REGIONS = 4

#: How far past the interference the carve region reaches (mm).  This is not
#: slack — it is the difference between "remove the shared volume" and "apply the
#: clearance".  Two parts come within the clearance of each other over a patch
#: much wider than the volume they actually share, and the thin features on that
#: flank are exactly what fouls a joint later: trim them and the connector seats;
#: leave them and the socket's approach cut has to sever them instead, which the
#: watertight gate then refuses.  Sized to a typical magnet radius.
_REGION_MARGIN_MM = 3.0


def _merge_boxes(boxes, pad: float, limit: int):
    """Fuse boxes that are within ``pad`` of each other, down to ``limit`` of them.

    A DNA duplex interferes at every base pair, so the raw lobe list is long and
    strung out along the helix — and a box per rung is the wrong trade, because
    each region carries its own clip/grow/clip and the overhead beats the saving.
    Merging first collapses that stripe into one region while still keeping two
    genuinely separate binding sites apart, which is where the locality actually
    pays.
    """
    merged = [(lo.copy(), hi.copy()) for lo, hi in boxes]
    changed = True
    while changed and len(merged) > 1:
        changed = False
        out = []
        for lo, hi in merged:
            for k, (olo, ohi) in enumerate(out):
                if np.all(lo - pad <= ohi) and np.all(hi + pad >= olo):
                    out[k] = (np.minimum(olo, lo), np.maximum(ohi, hi))
                    changed = True
                    break
            else:
                out.append((lo, hi))
        merged = out
    while len(merged) > limit:
        # Still too many: fold the two closest together and try again.
        best, pair = np.inf, (0, 1)
        for a in range(len(merged)):
            for b in range(a + 1, len(merged)):
                ca = 0.5 * (merged[a][0] + merged[a][1])
                cb = 0.5 * (merged[b][0] + merged[b][1])
                d = float(np.linalg.norm(ca - cb))
                if d < best:
                    best, pair = d, (a, b)
        a, b = pair
        merged[a] = (np.minimum(merged[a][0], merged[b][0]),
                     np.maximum(merged[a][1], merged[b][1]))
        merged.pop(b)
    return merged


#: How many times :func:`_carve_tool` fell back to dilating a whole chain.
#:
#: Each of those is a six-copy union of a full-size solid -- measured at 2.75s on
#: a 70k-triangle chain, against ~250ms for the localised tool it stands in for
#: -- and it happens inside a swallowed exception, so today it costs three
#: seconds with no note, no warning and nothing in the report.  If this is ever
#: non-zero there is a bigger problem in this module than anything else in it.
CARVE_FALLBACKS = 0


def _carve_fallback(why: str):
    """Count and announce a whole-chain dilation. Returns nothing."""
    global CARVE_FALLBACKS
    CARVE_FALLBACKS += 1
    _LOG.warning("interference: carve fell back to dilating a whole chain "
                 "(%s); this is slow and should not happen", why)


def _carve_tool(keeper, ov: "Overlap", amount: float):
    """The cutting tool for one carve: ``keeper`` grown by ``amount``, localised.

    Growing a whole chain and subtracting it is correct but slow, and slow for a
    specific reason: two molecular surfaces that bind run *parallel and close*
    over a wide patch, which is the worst case for a boolean kernel — it is the
    configuration with the most near-coincident faces to resolve.  Over the full
    length of a DNA duplex that costs seconds per pair.

    Nothing outside the interference needs cutting, so the work is confined to
    the lobes.  Per *lobe*, not per interface: a duplex interferes at every base
    pair, so a single box around the whole overlap would still span the entire
    helix and save nothing, while a box per rung is genuinely small.

    Each region is handled the same way — clip the keeper to a generous box (so
    the grown result is still correct at the boundary), grow it there, then clip
    back to a tight one.  Inside the tight box that is exactly the full
    dilation; outside it the tool is empty.  Every lobe of shared volume lies
    inside its own tight box by construction, so the fit guarantee is untouched;
    all that is skipped is clearance in places the parts never contested.
    """
    tight = max(amount, 0.0) + _REGION_MARGIN_MM
    loose = tight + max(amount, 0.0) + 1.0

    regions = ov.boxes
    if regions:
        regions = _merge_boxes(regions, 2.0 * loose, _MAX_CARVE_REGIONS)
    if not regions:
        try:
            bb = ov.solid.bounding_box()
            regions = [(np.array(bb[:3], float), np.array(bb[3:], float))]
        except Exception:
            _carve_fallback("no bounding box for the overlap")
            return dilate(keeper, amount)
    tools = []
    for lo, hi in regions:
        try:
            local = _manifold.intersection(keeper, _box(lo - loose, hi + loose))
            if local.is_empty():
                continue
            tools.append(_manifold.intersection(dilate(local, amount),
                                                _box(lo - tight, hi + tight)))
        except Exception:
            _carve_fallback("localised tool failed")
            return dilate(keeper, amount)
    if not tools:
        return None
    try:
        return _manifold.union(tools)
    except Exception:
        _carve_fallback("union of localised tools failed")
        return dilate(keeper, amount)


def _subtract(man, tool, allow_split: bool = True):
    """``man - tool``, or ``None`` if the cut is not one we are willing to make.

    On the main pass a carve that *splits* a part is allowed through: a thin
    protein loop that a DNA duplex genuinely threads has to come apart
    somewhere, and dropping the offcut silently would be worse than reporting a
    two-piece object.  Only annihilation is rejected.

    On the closing sweep it is not.  By then the connectors are in, the
    remaining overlaps are sub-millimetre slivers, and cutting a part in half to
    chase one is strictly worse than leaving it: it would sever the very joint
    that was just seated.
    """
    if tool is None or tool.is_empty():
        return man
    try:
        out = _manifold.difference(man, tool)
    except Exception:
        return None
    if out is None or out.is_empty():
        return None
    if not allow_split and _components(out) > _components(man):
        return None
    return out


def resolve(mans, chains: List[Chain], params: PrintParams,
            overlaps: Optional[List[Overlap]] = None,
            allow_split: bool = True, want_pieces: bool = True,
            want_boxes: Optional[bool] = None):
    """Make every solid in ``mans`` disjoint from the others.

    Returns ``(new_mans, overlaps, notes)`` where ``overlaps`` are the overlaps
    that were found *before* carving — the connector pass wants those, because
    the volume that had to be removed is exactly where a magnet belongs — and
    ``notes`` are human-readable lines for the build report.
    """
    rule = params.resolve_interference
    if rule == InterferenceRule.NONE or len(mans) < 2:
        return mans, [], []

    if overlaps is None:
        # ``want_pieces`` is measurement for the *connector* search — a centroid
        # and a principal axis per lobe, each needing a mesh conversion and an
        # SVD.  The closing sweep only carves; it has no seats left to place, so
        # asking for that is pure waste and on a five-chain complex it was
        # seconds of it.
        overlaps = pair_overlaps(mans, want_pieces=want_pieces,
                                 want_boxes=want_boxes)
    if not overlaps:
        return mans, [], []

    clearance = max(0.0, float(params.fit_clearance_mm))
    mans = list(mans)
    # The tool for every carve is built from the solids as they were *before*
    # this pass, so a chain touching two neighbours is not carved against an
    # already-carved partner (which would leave the second interface short).
    original = list(mans)
    notes: List[str] = []

    # Volume is a pure function of the *original* solid and a chain is often
    # weighed against several neighbours, so it is computed once per chain.
    _volumes: dict = {}

    def vol(idx: int) -> float:
        if idx not in _volumes:
            _volumes[idx] = _volume(original[idx])
        return _volumes[idx]

    # Same argument for the piece count, which was not being cached at all: four
    # full-chain decompose() calls per reported overlap, and the ones on
    # ``original`` were recomputed from scratch for every overlap that chain took
    # part in.  A decompose on a 70k-triangle chain is ~96ms, so a handful of
    # overlaps was seconds of work to decorate a sentence.  The current solids
    # are keyed on identity and the object is held alongside the count, so a
    # carve (which replaces the object) invalidates its own entry and an id
    # cannot be reused while the entry is live.
    _orig_comp: dict = {}
    _cur_comp: dict = {}

    def orig_components(idx: int) -> int:
        if idx not in _orig_comp:
            _orig_comp[idx] = _components(original[idx])
        return _orig_comp[idx]

    def cur_components(idx: int) -> int:
        cached = _cur_comp.get(idx)
        if cached is not None and cached[0] is mans[idx]:
            return cached[1]
        count = _components(mans[idx])
        _cur_comp[idx] = (mans[idx], count)
        return count

    for ov in overlaps:
        i, j = ov.i, ov.j
        target = _carve_target(chains[i], chains[j], vol(i), vol(j), rule)
        label = f"{chains[i].label()} ↔ {chains[j].label()}"

        if target == "both":
            half = clearance / 2.0
            new_i = _subtract(mans[i], _carve_tool(original[j], ov, half),
                              allow_split)
            new_j = _subtract(mans[j], _carve_tool(original[i], ov, half),
                              allow_split)
            if new_i is None or new_j is None:
                notes.append(f"Interference at {label} left as-is: carving it out "
                             f"would have destroyed an object.")
                continue
            mans[i], mans[j] = new_i, new_j
            who = "both parts trimmed"
        else:
            cut, keep = (i, j) if target == "a" else (j, i)
            new = _subtract(mans[cut],
                            _carve_tool(original[keep], ov, clearance),
                            allow_split)
            if new is None:
                notes.append(f"Interference at {label} left as-is: carving it out "
                             f"would have destroyed or split {chains[cut].label()}.")
                continue
            mans[cut] = new
            who = f"{chains[cut].label()} carved to fit {chains[keep].label()}"

        if ov.volume < _REPORT_MIN_MM3:
            continue                      # carved, but too small to be news
        extra = ""
        if cur_components(i) > orig_components(i) or \
                cur_components(j) > orig_components(j):
            extra = " — this split a part into separate pieces"
        notes.append(f"Interference at {label}: {ov.volume:.1f} mm³ shared, "
                     f"{who}{extra}.")

    return mans, overlaps, notes


def audit(mans, chains: List[Chain], ignore=None) -> List[str]:
    """Report any pair still sharing space — the honest end-of-pipeline check.

    Interference resolution is exact when it runs on the raw chain solids: the
    exported parts are disjoint, full stop.  Connectors are added afterwards
    though, and a collar driven through a thin backbone into a neighbour can
    leave interference that the closing sweep will not remove, because removing
    it would cut a part in two.  That is a real "these will not fit" condition
    and it belongs in the user's face rather than in a comment.

    ``ignore`` is a set of ``(i, j)`` index pairs the caller deliberately left
    interpenetrating — a pair the user asked to keep fused.  Those share space
    on purpose, so naming them here would be reporting the request back as a
    fault.
    """
    skip = set(ignore or ())
    notes: List[str] = []
    for ov in pair_overlaps(mans, want_pieces=False):
        if ov.volume < _REPORT_MIN_MM3 or (ov.i, ov.j) in skip:
            continue
        notes.append(
            f"{chains[ov.i].label()} and {chains[ov.j].label()} still share "
            f"{ov.volume:.1f} mm³ after connecting — a connector was driven "
            f"through one of them into the other, and removing it would have "
            f"split a part. These two will not close fully; try a smaller "
            f"connector Ø, fewer joints on this interface, or a thicker backbone."
        )
    return notes


def residual_overlap(mans) -> float:
    """Total remaining shared volume across all pairs — 0.0 means printable.

    Used by the tests and by the build report as the honest end-to-end check
    that the parts really will fit together.
    """
    return float(sum(ov.volume for ov in pair_overlaps(mans, want_pieces=False)))


# --------------------------------------------------------------------------
# Buried / trapped ligand accessibility, clamshell split & access channel
# --------------------------------------------------------------------------
def _fibonacci_sphere(n: int = 42) -> np.ndarray:
    """Deterministic unit vectors distributed evenly over the unit sphere."""
    n = max(6, int(n))
    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n, dtype=float)
    y = 1.0 - (idx / float(n - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    return np.column_stack([np.cos(theta) * r, y, np.sin(theta) * r])


def _orthonormal_basis(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors ``(e1, e2)`` forming a right-handed frame with ``u``."""
    u = np.asarray(u, float)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ref, u)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    e2 /= float(np.linalg.norm(e2))
    return e1, e2


def assess_ligand_accessibility(
    lig_mesh, host_meshes: List, cell_mm: float = 1.0, clearance_tol: float = 0.5
) -> dict:
    """Estimate whether ``lig_mesh`` can be extracted from ``host_meshes`` cleanly.

    Projects the ligand and surrounding host surfaces onto 42 Fibonacci-sphere
    directions and measures what fraction of the ligand's cross-section is
    blocked by host material along each pull-out ray.
    """
    lig_verts = np.asarray(lig_mesh.vertices, float)
    if len(lig_verts) == 0 or not host_meshes:
        return {"status": "open", "min_blocked": 0.0, "enclosure": 0.0,
                "best_dir": np.array([0.0, 0.0, 1.0]), "primary_host": 0}

    if len(lig_verts) > 600:
        step = max(1, len(lig_verts) // 600)
        lig_verts = lig_verts[::step]

    lig_lo = lig_mesh.bounds[0] - 5.0
    lig_hi = lig_mesh.bounds[1] + 5.0
    lig_center = 0.5 * (lig_mesh.bounds[0] + lig_mesh.bounds[1])

    host_pts_list = []
    best_host = 0
    best_near_count = -1
    best_dist = float("inf")
    for hi_idx, hm in enumerate(host_meshes):
        hv = np.asarray(hm.vertices, float)
        if len(hv) == 0:
            continue
        near_mask = np.all((hv >= lig_lo) & (hv <= lig_hi), axis=1)
        near_count = int(np.sum(near_mask))
        d_cen = float(np.linalg.norm(0.5 * (hm.bounds[0] + hm.bounds[1]) - lig_center))
        if near_count > best_near_count or (near_count == best_near_count and d_cen < best_dist):
            best_near_count = near_count
            best_dist = d_cen
            best_host = hi_idx

        # Keep host points within the ligand's sphere + margin (fast) or all up to 15k
        if len(hv) > 15000:
            stride = max(1, len(hv) // 15000)
            hv = hv[::stride]
        host_pts_list.append(hv)

    if not host_pts_list:
        return {"status": "open", "min_blocked": 0.0, "enclosure": 0.0,
                "best_dir": np.array([0.0, 0.0, 1.0]), "primary_host": 0}
    host_verts = np.vstack(host_pts_list)

    dirs = _fibonacci_sphere(42)
    cell = max(0.3, float(cell_mm))
    tol = float(clearance_tol)
    block_fracs = []

    for u in dirs:
        e1, e2 = _orthonormal_basis(u)
        lu1 = lig_verts @ e1
        lu2 = lig_verts @ e2
        luz = lig_verts @ u

        lix = np.floor(lu1 / cell).astype(np.int64)
        liy = np.floor(lu2 / cell).astype(np.int64)
        lig_min_z: dict = {}
        for x, y, z in zip(lix, liy, luz):
            key = (int(x), int(y))
            prev = lig_min_z.get(key)
            if prev is None or z < prev:
                lig_min_z[key] = float(z)

        if not lig_min_z:
            block_fracs.append(0.0)
            continue

        # Fast AABB filter in 2D projected space before dictionary lookup
        u1_lo, u1_hi = float(lu1.min()) - cell, float(lu1.max()) + cell
        u2_lo, u2_hi = float(lu2.min()) - cell, float(lu2.max()) + cell
        z_floor = float(luz.min()) + tol

        hu1 = host_verts @ e1
        hu2 = host_verts @ e2
        huz = host_verts @ u
        cand = (hu1 >= u1_lo) & (hu1 <= u1_hi) & (hu2 >= u2_lo) & (hu2 <= u2_hi) & (huz > z_floor)
        if not np.any(cand):
            block_fracs.append(0.0)
            continue

        hix = np.floor(hu1[cand] / cell).astype(np.int64)
        hiy = np.floor(hu2[cand] / cell).astype(np.int64)
        hz_sub = huz[cand]
        blocked = set()
        for x, y, z in zip(hix, hiy, hz_sub):
            key = (int(x), int(y))
            if key in blocked:
                continue
            mz = lig_min_z.get(key)
            if mz is not None and float(z) > mz + tol:
                blocked.add(key)

        block_fracs.append(float(len(blocked)) / float(len(lig_min_z)))

    min_idx = int(np.argmin(block_fracs))
    min_blocked = float(block_fracs[min_idx])
    enclosure = float(np.mean([f > 0.20 for f in block_fracs]))
    if min_blocked <= 0.08:
        status = "open"
    elif min_blocked <= 0.35:
        status = "undercut"
    else:
        status = "buried"

    return {
        "status": status,
        "min_blocked": round(min_blocked, 3),
        "enclosure": round(enclosure, 3),
        "best_dir": dirs[min_idx].copy(),
        "primary_host": best_host,
    }


def _manifold_verts(solid) -> np.ndarray:
    """Fast raw XYZ vertex array from a manifold3d solid."""
    mesh = solid.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(np.float64)


def _heal_split_halves(h1, h2, cut_normal: Optional[np.ndarray] = None):
    """Eliminate disconnected satellite islands created by planar slicing.

    If planar intersection splits a winding chain/helix into multiple
    disconnected components on one side of the cut plane, reassign any secondary
    islands onto the opposite half (nudged 0.05 mm across ``cut_normal`` so
    manifold3d avoids coplanar union stalls).  Returns ``(h1, h2, had_islands)``.
    """
    d1 = h1.decompose()
    d2 = h2.decompose()
    had_islands = (len(d1) > 1 or len(d2) > 1)
    n = np.asarray(cut_normal, dtype=float) if cut_normal is not None else np.zeros(3, dtype=float)
    eps = 0.05
    for _ in range(3):
        if len(d1) <= 1 and len(d2) <= 1:
            break
        if len(d1) > 1:
            d1_sorted = sorted(d1, key=_volume, reverse=True)
            h1 = d1_sorted[0]
            shifted = [x.translate((-eps * n).tolist()) if eps > 0 else x for x in d1_sorted[1:]]
            h2 = _manifold.union([h2, *shifted])
        d2 = h2.decompose()
        if len(d2) > 1:
            d2_sorted = sorted(d2, key=_volume, reverse=True)
            h2 = d2_sorted[0]
            shifted = [x.translate((eps * n).tolist()) if eps > 0 else x for x in d2_sorted[1:]]
            h1 = _manifold.union([h1, *shifted])
        d1 = h1.decompose()
        d2 = h2.decompose()
    return h1, h2, had_islands


def _expanded_cut_normals(primary_normals: List[np.ndarray]) -> List[np.ndarray]:
    """Build a deduplicated hemisphere of candidate cut normals, priority first."""
    base_extra = [
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([1.0, -1.0, 0.0]),
        np.array([1.0, 0.0, 1.0]),
        np.array([1.0, 0.0, -1.0]),
        np.array([0.0, 1.0, 1.0]),
        np.array([0.0, 1.0, -1.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([1.0, -1.0, 1.0]),
        np.array([1.0, 1.0, -1.0]),
        np.array([-1.0, 1.0, 1.0]),
    ]
    out: List[np.ndarray] = []
    for raw in [*primary_normals, *base_extra]:
        v = np.asarray(raw, dtype=float)
        nl = float(np.linalg.norm(v))
        if nl < 1e-9:
            continue
        u = v / nl
        if any(abs(float(np.dot(u, ex))) > 0.96 for ex in out):
            continue
        out.append(u)
    return out


def _find_clean_two_piece_cut(
    H,
    host_mesh,
    cand_centers: List[np.ndarray],
    cand_normals: List[np.ndarray],
    mate_mesh=None,
    min_balance: float = 0.14,
):
    """Find a 2-piece planar cut producing two 1-component halves that free ``mate_mesh``."""
    from . import assembly_guide

    h_vol = _volume(H)
    if h_vol <= 1e-6:
        return None
    h_bounds = host_mesh.bounds
    extent = float(max(h_bounds[1] - h_bounds[0])) * 3.0 + 10.0
    normals = _expanded_cut_normals(cand_normals)

    candidates = []
    tested = 0

    pri_n = normals[: min(10, len(normals))]
    ext_n = normals[len(pri_n):]
    passes = [(cand_centers, pri_n), (cand_centers[:1], ext_n)]

    for centers_p, norms_p in passes:
        for center in centers_p:
            for n in norms_p:
                if tested >= 26:
                    break
                tested += 1
                e1, e2 = _orthonormal_basis(n)
                axes = np.array([e1, e2, n])
                half_ext = np.array([extent, extent, extent])
                box_pos = _manifold.oriented_box(center + n * extent, axes, half_ext)
                box_neg = _manifold.oriented_box(center - n * extent, axes, half_ext)
                try:
                    h1 = _manifold.intersection(H, box_pos)
                    h2 = _manifold.intersection(H, box_neg)
                except Exception:
                    continue
                if h1.is_empty() or h2.is_empty():
                    continue
                v1, v2 = _volume(h1), _volume(h2)
                balance = min(v1, v2) / h_vol
                if balance < 0.08:
                    continue

                d1 = h1.decompose()
                d2 = h2.decompose()
                native_clean = (len(d1) == 1 and len(d2) == 1)

                if mate_mesh is not None:
                    try:
                        vh1 = _manifold_verts(h1)
                        vh2 = _manifold_verts(h2)
                        c1, _, f1, _ = assembly_guide.is_pair_linearly_clear(vh1, mate_mesh)
                        c2, _, f2, _ = assembly_guide.is_pair_linearly_clear(vh2, mate_mesh)
                        free_count = int(c1) + int(c2)
                        sum_frac = float(f1 + f2)
                    except Exception:
                        free_count = 0
                        sum_frac = 2.0
                else:
                    free_count = 2
                    sum_frac = 0.0

                score = (
                    free_count,
                    round(-sum_frac, 4),
                    int(native_clean),
                    int(balance >= min_balance),
                    min(balance, 0.45),
                )
                cand_entry = (score, h1, h2, center, n, native_clean, free_count, balance)
                candidates.append(cand_entry)

                if mate_mesh is not None:
                    if free_count == 2 and native_clean and balance >= 0.22:
                        return (h1, h2, center, n, False, free_count, balance)
                else:
                    if native_clean and balance >= 0.35:
                        return (h1, h2, center, n, False, free_count, balance)
        if candidates and (mate_mesh is None or max(c[6] for c in candidates) == 2):
            break

    if not candidates:
        return None

    candidates.sort(key=lambda c: c[0], reverse=True)
    best_final = None
    best_final_score = None
    for _score, h1, h2, center, n, native_clean, free_count, balance in candidates[:3]:
        if native_clean:
            cand = (h1, h2, center, n, False, free_count, balance)
            if best_final_score is None or _score > best_final_score:
                best_final_score = _score
                best_final = cand
            if mate_mesh is None or free_count == 2:
                return best_final
            continue

        hh1, hh2, had_islands = _heal_split_halves(h1, h2, cut_normal=n)
        if len(hh1.decompose()) != 1 or len(hh2.decompose()) != 1:
            continue
        v1, v2 = _volume(hh1), _volume(hh2)
        h_bal = min(v1, v2) / h_vol
        if h_bal < 0.08:
            continue
        if mate_mesh is not None:
            try:
                vh1 = _manifold_verts(hh1)
                vh2 = _manifold_verts(hh2)
                c1, _, f1, _ = assembly_guide.is_pair_linearly_clear(vh1, mate_mesh)
                c2, _, f2, _ = assembly_guide.is_pair_linearly_clear(vh2, mate_mesh)
                h_fc = int(c1) + int(c2)
                h_sf = float(f1 + f2)
            except Exception:
                h_fc = 0
                h_sf = 2.0
        else:
            h_fc = 2
            h_sf = 0.0

        fscore = (
            h_fc,
            round(-h_sf, 4),
            int(not had_islands),
            int(h_bal >= min_balance),
            min(h_bal, 0.45),
        )
        cand = (hh1, hh2, center, n, had_islands, h_fc, h_bal)
        if best_final_score is None or fscore > best_final_score:
            best_final_score = fscore
            best_final = cand
        if h_fc == 2:
            return best_final

    return best_final


def _finalise_half_mesh(solid, min_frac: float = 0.01):
    """Repair manifold half and strip any sub-1% disconnected triangle speck."""
    from . import meshops

    mesh = meshops.repair(_manifold.to_trimesh(solid), min_component_frac=min_frac)
    if not mesh.is_watertight:
        return None
    comps = mesh.split(only_watertight=False)
    if len(comps) > 1:
        comps_sorted = sorted(comps, key=lambda c: abs(float(c.volume)), reverse=True)
        tot = sum(abs(float(c.volume)) for c in comps_sorted) or 1.0
        lead = comps_sorted[0]
        if abs(float(lead.volume)) / tot >= 0.985 and lead.is_watertight:
            return lead
        return None
    return mesh


def _tag_flat_normal(mesh, cut_center: np.ndarray, flat_outward_normal: np.ndarray) -> None:
    """Record ``cut_flat_normal`` if ``mesh`` sits cleanly on the cut plane (no island overhang)."""
    verts = np.asarray(mesh.vertices, float)
    if not len(verts):
        return
    proj = (verts - cut_center) @ (-flat_outward_normal)
    # Require vertices on the cut side to stop within 0.35 mm of the cut plane
    if float(proj.min()) >= -0.35:
        mesh.metadata["cut_flat_normal"] = [float(x) for x in flat_outward_normal]


def _add_cut_face_joints(h1, h2, host_mesh, cut_center: np.ndarray,
                         cut_normal: np.ndarray, avoid_center: Optional[np.ndarray],
                         avoid_radius: float, joint_mode: str,
                         params: PrintParams, host_chain: Chain,
                         mate_mesh=None):
    """Add either press-fit magnet pockets or printable D-keyed snap pins to a flat cut."""
    from scipy.spatial import cKDTree
    from . import meshops

    markers: List[dict] = []
    notes: List[str] = []
    pin_parts: List = []

    try:
        h_verts = _manifold_verts(h1)
    except Exception:
        h_verts = np.asarray(host_mesh.vertices, float)
    rel_h = h_verts - cut_center
    z_h = rel_h @ cut_normal
    near_plane = np.abs(z_h) <= 0.35
    if not np.any(near_plane):
        near_plane = np.abs(z_h) <= 2.5
    if not np.any(near_plane):
        return h1, h2, pin_parts, markers, notes

    e1, e2 = _orthonormal_basis(cut_normal)
    conn = getattr(params, "connections", None)
    plane_pts = rel_h[near_plane]
    px = plane_pts @ e1
    py = plane_pts @ e2

    ux_lo, ux_hi = float(px.min()), float(px.max())
    uy_lo, uy_hi = float(py.min()), float(py.max())
    gx = np.linspace(ux_lo, ux_hi, 14)
    gy = np.linspace(uy_lo, uy_hi, 14)
    gxx, gyy = np.meshgrid(gx, gy)
    grid_2d = np.column_stack([gxx.ravel(), gyy.ravel()])

    # Keep only interior candidates within the actual cut cross-section
    wall_2d = np.column_stack([px, py])
    wall_tree = cKDTree(wall_2d)
    d_wall, _ = wall_tree.query(grid_2d, k=1)
    interior_grid = grid_2d[d_wall <= max(3.0, 0.25 * max(ux_hi - ux_lo, uy_hi - uy_lo))]
    if len(wall_2d) > 80:
        wall_sample = wall_2d[::max(1, len(wall_2d) // 80)]
    else:
        wall_sample = wall_2d
    cx_m, cy_m = float(np.mean(px)), float(np.mean(py))
    inward_2d = wall_sample * 0.72 + np.array([[cx_m * 0.28, cy_m * 0.28]])

    cand_2d = np.vstack([interior_grid, inward_2d]) if len(interior_grid) else inward_2d

    # Exclude points near mate_mesh (using exact 2D distance when available)
    mate_tree_2d = None
    if mate_mesh is not None:
        mv = np.asarray(getattr(mate_mesh, "vertices", mate_mesh), float)
        rel_m = mv - cut_center
        m_near = rel_m[np.abs(rel_m @ cut_normal) <= 3.5]
        if len(m_near):
            mate_tree_2d = cKDTree(np.column_stack([m_near @ e1, m_near @ e2]))
    elif avoid_center is not None and avoid_radius > 0.0:
        av_e1 = float((avoid_center - cut_center) @ e1)
        av_e2 = float((avoid_center - cut_center) @ e2)
        av_r = np.hypot(cand_2d[:, 0] - av_e1, cand_2d[:, 1] - av_e2)
        cand_2d = cand_2d[av_r >= avoid_radius]

    if not len(cand_2d):
        return h1, h2, pin_parts, markers, notes

    radii_2d = np.hypot(cand_2d[:, 0] - cx_m, cand_2d[:, 1] - cy_m)
    med_r = float(np.median(radii_2d))
    cand_2d = cand_2d[np.argsort(np.abs(radii_2d - med_r))]
    if len(cand_2d) > 48:
        cand_2d = cand_2d[np.linspace(0, len(cand_2d) - 1, 48, dtype=int)]

    if joint_mode == "magnets":
        mag_d = float(getattr(conn, "connector_diameter_mm", 4.0) or 4.0)
        mag_r = 0.5 * mag_d
        mag_t = float(getattr(conn, "magnet_thickness_mm", 2.0) or 2.0)
        clr = float(getattr(conn, "magnet_fit_clearance_mm", 0.2) or 0.2)
        dclr = float(getattr(conn, "magnet_depth_clearance_mm", 0.2) or 0.2)
        fit_r = mag_r + clr
        fit_d = mag_d + 2.0 * clr
        cut_depth = mag_t + dclr
        is_sq = getattr(conn, "magnet_shape", MagnetShape.ROUND) == MagnetShape.SQUARE

        placed_2d: List[np.ndarray] = []
        for pt2 in cand_2d:
            if len(placed_2d) >= 2:
                break
            if mate_tree_2d is not None:
                dm, _ = mate_tree_2d.query(pt2, k=1)
                if float(dm) < fit_r + 1.8:
                    continue
            if any(float(np.linalg.norm(pt2 - p)) < max(fit_d * 2.5, 7.0) for p in placed_2d):
                continue
            world_pt = cut_center + pt2[0] * e1 + pt2[1] * e2
            guard_r = fit_r + 1.0
            guard_d = cut_depth + 1.2
            if is_sq:
                axes = np.array([e1, e2, cut_normal])
                t1 = _manifold.oriented_box(
                    world_pt + cut_normal * (0.5 * cut_depth - 0.1),
                    axes, [fit_r, fit_r, 0.5 * (cut_depth + 0.2)],
                )
                t2 = _manifold.oriented_box(
                    world_pt - cut_normal * (0.5 * cut_depth - 0.1),
                    axes, [fit_r, fit_r, 0.5 * (cut_depth + 0.2)],
                )
                g1 = _manifold.oriented_box(
                    world_pt + cut_normal * (0.5 * guard_d),
                    axes, [guard_r, guard_r, 0.5 * guard_d],
                )
                g2 = _manifold.oriented_box(
                    world_pt - cut_normal * (0.5 * guard_d),
                    axes, [guard_r, guard_r, 0.5 * guard_d],
                )
            else:
                t1 = _manifold.frustum(
                    world_pt - cut_normal * 0.2,
                    world_pt + cut_normal * cut_depth,
                    fit_r, fit_r,
                )
                t2 = _manifold.frustum(
                    world_pt + cut_normal * 0.2,
                    world_pt - cut_normal * cut_depth,
                    fit_r, fit_r,
                )
                g1 = _manifold.frustum(
                    world_pt + cut_normal * 0.05,
                    world_pt + cut_normal * guard_d,
                    guard_r, guard_r,
                )
                g2 = _manifold.frustum(
                    world_pt - cut_normal * 0.05,
                    world_pt - cut_normal * guard_d,
                    guard_r, guard_r,
                )
            try:
                gv1 = _volume(g1)
                gv2 = _volume(g2)
                if _volume(_manifold.intersection(h1, g1)) < 0.94 * gv1:
                    continue
                if _volume(_manifold.intersection(h2, g2)) < 0.94 * gv2:
                    continue
                nh1 = _manifold.difference(h1, t1)
                nh2 = _manifold.difference(h2, t2)
                if nh1.is_empty() or nh2.is_empty():
                    continue
                if len(nh1.decompose()) != 1 or len(nh2.decompose()) != 1:
                    continue
                h1, h2 = nh1, nh2
                placed_2d.append(pt2)
                markers.append({
                    "center": world_pt.tolist(),
                    "axis": cut_normal.tolist(),
                    "diameter": mag_d,
                    "thickness": mag_t,
                    "shape": "square" if is_sq else "round",
                })
            except Exception:
                continue
        if placed_2d:
            notes.append(
                f"Added {len(placed_2d)} press-fit magnet pocket(s) on the "
                f"{host_chain.display_name()} split face."
            )
        return h1, h2, pin_parts, markers, notes

    # Default: magnet-free printable D-keyed alignment / friction snap pins
    pin_axes = np.array([e1, e2, cut_normal])
    clr = float(getattr(conn, "snap_clearance_mm", 0.18) or 0.18)
    placed_2d = []
    for r_pin, half_l in ((1.9, 3.2), (1.35, 2.2), (1.0, 1.8)):
        if len(placed_2d) >= 2:
            break
        r_sock = r_pin + clr
        sock_d = half_l + 0.55
        d_lim = 0.68 * r_pin
        d_lim_s = d_lim + clr + 0.12
        lead = 0.45
        chamfer = min(0.55, half_l * 0.25)
        guard_r = r_sock + 0.9
        guard_d = sock_d + 1.1
        for pt2 in cand_2d:
            if len(placed_2d) >= 2:
                break
            if mate_tree_2d is not None:
                dm, _ = mate_tree_2d.query(pt2, k=1)
                if float(dm) < r_sock + 1.8:
                    continue
            if any(float(np.linalg.norm(pt2 - p)) < max(r_sock * 4.5, 6.0) for p in placed_2d):
                continue
            world_pt = cut_center + pt2[0] * e1 + pt2[1] * e2
            try:
                clip_s = _manifold.oriented_box(
                    world_pt + e2 * (0.5 * (d_lim_s - 3.2 * r_sock)),
                    pin_axes,
                    [2.8 * r_sock, 0.5 * (d_lim_s + 3.2 * r_sock), sock_d + 1.0],
                )
                c1 = _manifold.union([
                    _manifold.frustum(world_pt - cut_normal * 0.25, world_pt + cut_normal * sock_d, r_sock, r_sock),
                    _manifold.frustum(world_pt - cut_normal * 0.25, world_pt + cut_normal * lead, r_sock + lead, r_sock),
                ])
                c2 = _manifold.union([
                    _manifold.frustum(world_pt + cut_normal * 0.25, world_pt - cut_normal * sock_d, r_sock, r_sock),
                    _manifold.frustum(world_pt + cut_normal * 0.25, world_pt - cut_normal * lead, r_sock + lead, r_sock),
                ])
                t1 = _manifold.intersection(c1, clip_s)
                t2 = _manifold.intersection(c2, clip_s)

                # Safety guard probe: ensure solid wall surrounds & backs socket (no through-holes)
                g1 = _manifold.frustum(
                    world_pt + cut_normal * 0.05,
                    world_pt + cut_normal * guard_d,
                    guard_r, guard_r,
                )
                g2 = _manifold.frustum(
                    world_pt - cut_normal * 0.05,
                    world_pt - cut_normal * guard_d,
                    guard_r, guard_r,
                )
                if _volume(_manifold.intersection(h1, g1)) < 0.93 * _volume(g1):
                    continue
                if _volume(_manifold.intersection(h2, g2)) < 0.93 * _volume(g2):
                    continue

                shaft = _manifold.union([
                    _manifold.frustum(world_pt - cut_normal * half_l,
                                      world_pt - cut_normal * (half_l - chamfer),
                                      max(0.4, r_pin - chamfer), r_pin),
                    _manifold.frustum(world_pt - cut_normal * (half_l - chamfer),
                                      world_pt + cut_normal * (half_l - chamfer),
                                      r_pin, r_pin),
                    _manifold.frustum(world_pt + cut_normal * (half_l - chamfer),
                                      world_pt + cut_normal * half_l,
                                      r_pin, max(0.4, r_pin - chamfer)),
                ])
                clip_p = _manifold.oriented_box(
                    world_pt + e2 * (0.5 * (d_lim - 3.0 * r_pin)),
                    pin_axes,
                    [2.5 * r_pin, 0.5 * (d_lim + 3.0 * r_pin), half_l + 0.5],
                )
                pin_solid = _manifold.intersection(shaft, clip_p)
                if pin_solid.is_empty():
                    continue
                pin_mesh = meshops.repair(_manifold.to_trimesh(pin_solid), min_component_frac=0.05)
                if not pin_mesh.is_watertight or len(pin_mesh.split(only_watertight=False)) != 1:
                    continue

                nh1 = _manifold.difference(h1, t1)
                nh2 = _manifold.difference(h2, t2)
                if nh1.is_empty() or nh2.is_empty():
                    continue
                if len(nh1.decompose()) != 1 or len(nh2.decompose()) != 1:
                    continue
                h1, h2 = nh1, nh2
                placed_2d.append(pt2)
                pin_idx = len(placed_2d)
                pin_mesh.metadata["pin_flat_normal"] = [float(x) for x in e2]
                pin_chain = dataclasses.replace(host_chain, split_tag=f"pin{pin_idx}")
                pin_parts.append((pin_chain, pin_mesh))
                markers.append({
                    "center": world_pt.tolist(),
                    "axis": cut_normal.tolist(),
                    "diameter": 2.0 * r_pin,
                    "thickness": half_l,
                    "kind": "snap_lock",
                    "shape": "round",
                })
            except Exception:
                continue
        if placed_2d:
            break

    if placed_2d:
        notes.append(
            f"Added {len(placed_2d)} printable D-keyed alignment pin(s) (no magnets needed) "
            f"to detach & reattach {host_chain.display_name()} cleanly."
        )
    return h1, h2, pin_parts, markers, notes


def _split_host_for_ligand(host_chain: Chain, host_mesh, lig_mesh,
                           params: PrintParams, joint_mode: Optional[str] = None):
    """Slice ``host_mesh`` through ``lig_mesh``'s pocket into two flat-faced halves."""
    try:
        H = _manifold.from_trimesh(host_mesh)
    except Exception:
        return None, [], ["Could not convert enclosing host to manifold for clamshell split."]

    lig_verts = np.asarray(lig_mesh.vertices, float)
    try:
        lig_center = np.asarray(lig_mesh.center_mass, float)
        if not np.all(np.isfinite(lig_center)):
            lig_center = lig_verts.mean(axis=0)
    except Exception:
        lig_center = lig_verts.mean(axis=0)

    try:
        _u, _s, vh = np.linalg.svd(lig_verts - lig_center, full_matrices=False)
        normals = [vh[2], vh[1], vh[0]]
    except Exception:
        normals = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]

    best = _find_clean_two_piece_cut(
        H, host_mesh, [lig_center], normals, mate_mesh=lig_verts, min_balance=0.12
    )
    if best is None:
        return None, [], [f"Clamshell split could not divide {host_chain.display_name()} cleanly."]

    h1, h2, best_center, best_normal, _had_islands, _free_cnt, _bal = best
    conn = getattr(params, "connections", None)
    if joint_mode is None:
        sbm = getattr(params, "split_blocking_mode", SplitBlockingMode.WARN)
        if sbm == SplitBlockingMode.SPLIT_MAGNETS or (conn is not None and conn.connect and conn.use_magnets):
            joint_mode = "magnets"
        else:
            joint_mode = "pins"

    e1, e2 = _orthonormal_basis(best_normal)
    rel_lig = lig_verts - lig_center
    lig_r2 = float(np.max(np.hypot(rel_lig @ e1, rel_lig @ e2))) if len(rel_lig) else 3.0
    avoid_r = lig_r2 + 4.5

    h1, h2, pin_parts, markers, notes = _add_cut_face_joints(
        h1, h2, host_mesh, best_center, best_normal,
        avoid_center=lig_center, avoid_radius=avoid_r,
        joint_mode=joint_mode, params=params, host_chain=host_chain,
        mate_mesh=lig_verts,
    )

    m1 = _finalise_half_mesh(h1, min_frac=0.01)
    m2 = _finalise_half_mesh(h2, min_frac=0.01)
    if m1 is None or m2 is None:
        return None, [], [f"Clamshell split of {host_chain.display_name()} produced invalid or fragmented half."]

    _tag_flat_normal(m1, best_center, -best_normal)
    _tag_flat_normal(m2, best_center, best_normal)
    c1 = dataclasses.replace(host_chain, split_tag="half1")
    c2 = dataclasses.replace(host_chain, split_tag="half2")
    return [(c1, m1), (c2, m2), *pin_parts], markers, notes


def _carve_access_channel(host_meshes: List, host_chains: List[Chain], lig_mesh,
                          best_dir: np.ndarray, params: PrintParams):
    """Sweep ``lig_mesh`` outward along ``best_dir`` and carve an access tunnel."""
    from . import meshops

    try:
        L = _manifold.from_trimesh(lig_mesh)
        clearance = max(0.2, float(params.fit_clearance_mm))
        L_dil = dilate(L, clearance)
    except Exception:
        return None, ["Could not build ligand sweep for access channel."]

    u = np.asarray(best_dir, float)
    u = u / (float(np.linalg.norm(u)) or 1.0)
    # _manifold._rot_z_to(u) maps local +Z -> u, so its transpose maps world u -> +Z
    R_to_z = _manifold._rot_z_to(u).T
    xf_to_z = np.column_stack([R_to_z, np.zeros(3)]).tolist()
    xf_back = np.column_stack([R_to_z.T, np.zeros(3)]).tolist()

    L_rot = L_dil.transform(xf_to_z)
    z_top = max(float((np.asarray(hm.vertices, float) @ u).max()) for hm in host_meshes) + 5.0
    swept_rot = _manifold.sweep_up(L_rot, z_top)
    if swept_rot is None or swept_rot.is_empty():
        return None, []
    channel = swept_rot.transform(xf_back)
    ch_box = _bounds(channel)

    out_meshes = list(host_meshes)
    carved_names: List[str] = []
    for idx, hm in enumerate(host_meshes):
        h_box = (hm.bounds[0], hm.bounds[1])
        if _boxes_disjoint(ch_box, h_box):
            continue
        try:
            H = _manifold.from_trimesh(hm)
            trimmed = _subtract(H, channel, allow_split=False)
            if trimmed is None:
                continue
            new_mesh = meshops.repair(_manifold.to_trimesh(trimmed), min_component_frac=0.01)
            if new_mesh.is_watertight:
                out_meshes[idx] = new_mesh
                carved_names.append(host_chains[idx].display_name())
        except Exception:
            continue

    if not carved_names:
        return None, [
            "Could not carve a single access channel without splitting a host part; "
            "try 'Split host (clamshell)' instead."
        ]
    return out_meshes, [f"Carved access channel into {', '.join(carved_names)}."]


def handle_buried_ligands(built, params: PrintParams):
    """Detect trapped/buried ligands and apply warning, clamshell split, or channel carve."""
    mode = getattr(params, "buried_ligand_mode", BuriedLigandMode.WARN)
    if isinstance(mode, str):
        mode = BuriedLigandMode(mode)

    lig_entries = [(i, c, m) for i, (c, m) in enumerate(built)
                   if getattr(c, "mtype", None) == MoleculeType.LIGAND]
    host_entries = [(i, c, m) for i, (c, m) in enumerate(built)
                    if getattr(c, "mtype", None) not in (MoleculeType.LIGAND, MoleculeType.STAND)]
    if not lig_entries or not host_entries:
        return built, [], []

    result = list(built)
    markers: List[dict] = []
    notes: List[str] = []
    split_host_indices = set()

    for _lig_pos, lig_chain, lig_mesh in lig_entries:
        # Refresh current host entries in case an earlier ligand split/carved a host
        cur_hosts = [(i, c, m) for i, (c, m) in enumerate(result)
                     if getattr(c, "mtype", None) not in (MoleculeType.LIGAND, MoleculeType.STAND)]
        host_meshes = [m for _, _, m in cur_hosts]
        host_chains = [c for _, c, _ in cur_hosts]

        acc = assess_ligand_accessibility(lig_mesh, host_meshes)
        status = acc["status"]
        if status == "open":
            continue

        pct_enc = int(round(acc["enclosure"] * 100))
        pct_blk = int(round(acc["min_blocked"] * 100))
        lig_name = lig_chain.display_name()

        if mode == BuriedLigandMode.WARN:
            desc = "buried inside its binding pocket" if status == "buried" else "deeply undercut in its pocket"
            notes.append(
                f"{lig_name} is {desc} ({pct_enc}% enclosed, best exit {pct_blk}% blocked) — "
                f"if printed separately, it may not slide back in. Switch Buried ligands to "
                f"'Split host' (clamshell) or 'Carve channel' under Ligands."
            )
            continue

        if mode == BuriedLigandMode.SPLIT_HOST:
            h_local = int(acc["primary_host"])
            h_res_idx, h_chain, h_mesh = cur_hosts[h_local]
            src_idx = getattr(h_chain, "index", h_res_idx)
            if src_idx in split_host_indices:
                notes.append(
                    f"{lig_name} is also {status} ({pct_enc}% enclosed) inside {h_chain.display_name()}, "
                    f"which was already split for another ligand."
                )
                continue
            halves, new_markers, split_notes = _split_host_for_ligand(
                h_chain, h_mesh, lig_mesh, params
            )
            notes.extend(split_notes)
            if halves:
                result[h_res_idx:h_res_idx + 1] = halves
                markers.extend(new_markers)
                split_host_indices.add(src_idx)
                notes.append(
                    f"Split {h_chain.display_name()} into 2 clamshell halves around "
                    f"{lig_name} ({pct_enc}% enclosed) so it can be inserted and closed."
                )
            continue

        if mode == BuriedLigandMode.CARVE_CHANNEL:
            updated_hosts, carve_notes = _carve_access_channel(
                host_meshes, host_chains, lig_mesh, acc["best_dir"], params
            )
            notes.extend(carve_notes)
            if updated_hosts is not None:
                for (res_idx, hc, _old_m), new_m in zip(cur_hosts, updated_hosts):
                    result[res_idx] = (hc, new_m)
                notes.append(
                    f"Carved an extraction channel for {lig_name} ({pct_enc}% enclosed)."
                )

    return result, markers, notes


def _split_chain_for_mate(host_chain: Chain, host_mesh, mate_mesh,
                          joint_mode: str, params: PrintParams):
    """Slice an interlocking polymer ``host_chain`` into two flat-cut halves around ``mate_mesh``."""
    from scipy.spatial import cKDTree

    try:
        H = _manifold.from_trimesh(host_mesh)
    except Exception:
        return None, [], [f"Could not convert {host_chain.display_name()} to manifold for splitting."]

    hv = np.asarray(host_mesh.vertices, float)
    mv = np.asarray(mate_mesh.vertices, float)
    h_sub = hv[::max(1, len(hv) // 1200)] if len(hv) > 1200 else hv
    m_sub = mv[::max(1, len(mv) // 800)] if len(mv) > 800 else mv
    dists, idx_m = cKDTree(m_sub).query(h_sub, k=1)
    k_near = min(len(h_sub), 40)
    near_order = np.argsort(dists)[:k_near]
    contact_pts = 0.5 * (h_sub[near_order] + m_sub[idx_m[near_order]])
    contact_center = contact_pts.mean(axis=0)

    try:
        mate_com = np.asarray(mate_mesh.center_mass if mate_mesh.is_watertight else mv.mean(axis=0), float)
    except Exception:
        mate_com = mv.mean(axis=0)
    try:
        host_com = np.asarray(host_mesh.center_mass if host_mesh.is_watertight else hv.mean(axis=0), float)
    except Exception:
        host_com = hv.mean(axis=0)

    normals: List[np.ndarray] = []
    try:
        _u, _s, vh = np.linalg.svd(m_sub - m_sub.mean(axis=0), full_matrices=False)
        axis_long = vh[0] / (float(np.linalg.norm(vh[0])) or 1.0)
        u_rad, v_rad = _orthonormal_basis(axis_long)
        for deg in (0, 30, 60, 90, 120, 150):
            th = math.radians(deg)
            normals.append(math.cos(th) * u_rad + math.sin(th) * v_rad)
        normals.extend([vh[2], vh[1], vh[0]])
    except Exception:
        pass
    delta = mate_com - host_com
    if float(np.linalg.norm(delta)) > 1e-6:
        normals.append(delta / float(np.linalg.norm(delta)))

    best = _find_clean_two_piece_cut(
        H, host_mesh, [mate_com, contact_center], normals, mate_mesh=mv, min_balance=0.14
    )
    if best is None:
        return None, [], [f"Could not find a balanced 2-piece cut across {host_chain.display_name()}."]

    h1, h2, best_center, best_normal, _had_islands, free_cnt, _bal = best
    if free_cnt == 0:
        notes_warn = [f"Warning: 2-piece split of {host_chain.display_name()} still partly encloses its partner."]
    else:
        notes_warn = []

    h1, h2, pin_parts, markers, notes = _add_cut_face_joints(
        h1, h2, host_mesh, best_center, best_normal,
        avoid_center=None, avoid_radius=0.0,
        joint_mode=joint_mode, params=params, host_chain=host_chain,
        mate_mesh=mv,
    )

    m1 = _finalise_half_mesh(h1, min_frac=0.01)
    m2 = _finalise_half_mesh(h2, min_frac=0.01)
    if m1 is None or m2 is None:
        return None, [], [f"Two-piece split of {host_chain.display_name()} produced a non-watertight or fragmented half."]

    _tag_flat_normal(m1, best_center, -best_normal)
    _tag_flat_normal(m2, best_center, best_normal)
    c1 = dataclasses.replace(host_chain, split_tag="half1")
    c2 = dataclasses.replace(host_chain, split_tag="half2")
    return [(c1, m1), (c2, m2), *pin_parts], markers, [*notes_warn, *notes]


def _split_single_chain(host_chain: Chain, host_mesh, joint_mode: str, params: PrintParams):
    """Slice a single polymer chain in half across its principal axis for flat printing."""
    try:
        H = _manifold.from_trimesh(host_mesh)
    except Exception:
        return None, [], [f"Could not convert {host_chain.display_name()} to manifold for splitting."]

    hv = np.asarray(host_mesh.vertices, float)
    h_sub = hv[::max(1, len(hv) // 1200)] if len(hv) > 1200 else hv
    try:
        center = np.asarray(host_mesh.center_mass if host_mesh.is_watertight else hv.mean(axis=0), float)
    except Exception:
        center = hv.mean(axis=0)

    normals: List[np.ndarray] = []
    try:
        _u, _s, vh = np.linalg.svd(h_sub - h_sub.mean(axis=0), full_matrices=False)
        normals.extend([vh[0], vh[1], vh[2]])
    except Exception:
        pass

    best = _find_clean_two_piece_cut(
        H, host_mesh, [center], normals, mate_mesh=None, min_balance=0.14
    )
    if best is None:
        return None, [], [f"Could not find a balanced 2-piece cut across {host_chain.display_name()}."]

    h1, h2, best_center, best_normal, _had_islands, _free_cnt, _bal = best
    h1, h2, pin_parts, markers, notes = _add_cut_face_joints(
        h1, h2, host_mesh, best_center, best_normal,
        avoid_center=None, avoid_radius=0.0,
        joint_mode=joint_mode, params=params, host_chain=host_chain,
    )
    m1 = _finalise_half_mesh(h1, min_frac=0.01)
    m2 = _finalise_half_mesh(h2, min_frac=0.01)
    if m1 is None or m2 is None:
        return None, [], [f"Two-piece split of {host_chain.display_name()} produced a non-watertight or fragmented half."]

    _tag_flat_normal(m1, best_center, -best_normal)
    _tag_flat_normal(m2, best_center, best_normal)
    c1 = dataclasses.replace(host_chain, split_tag="half1")
    c2 = dataclasses.replace(host_chain, split_tag="half2")
    return [(c1, m1), (c2, m2), *pin_parts], markers, notes


def split_interlocking_chains(
    built,
    params: PrintParams,
    connections=None,
    markers=None,
    force_split_all: bool = False,
):
    """Split blocking interlocking chain(s) (or all polymers) into 2 detachable flat-cut pieces."""
    from . import assembly_guide

    mode = getattr(params, "split_blocking_mode", SplitBlockingMode.WARN)
    if isinstance(mode, str):
        mode = SplitBlockingMode(mode)
    if mode == SplitBlockingMode.WARN or (len(built) < 2 and not force_split_all):
        return built, [], []

    joint_mode = "magnets" if mode == SplitBlockingMode.SPLIT_MAGNETS else "pins"
    ra = (
        assembly_guide.check_reassemblability(built, connections=connections, markers=markers)
        if len(built) >= 2 else {"pairs": []}
    )
    blocked = [p for p in (ra.get("pairs") or []) if not p.get("clear")]
    if not blocked and not force_split_all:
        return built, [], []

    result = list(built)
    new_markers: List[dict] = []
    notes: List[str] = []
    already_split = set()
    split_halves_map: Dict[int, List] = {}
    kind_lbl = "magnet pockets" if joint_mode == "magnets" else "snap pins (no magnets)"

    for pair in blocked:
        idx_a = int(pair["a"])
        idx_b = int(pair["b"])
        if idx_a >= len(built) or idx_b >= len(built):
            continue
        ca, ma = built[idx_a]
        cb, mb = built[idx_b]
        # Skip stand parts or parts already split cleanly into half1/half2
        if getattr(ca, "mtype", None) == MoleculeType.STAND or getattr(cb, "mtype", None) == MoleculeType.STAND:
            continue
        if getattr(ca, "split_tag", None) or getattr(cb, "split_tag", None):
            continue
        if id(ca) in already_split and id(cb) in already_split:
            continue
        if id(ca) in already_split or id(cb) in already_split:
            split_id = id(ca) if id(ca) in already_split else id(cb)
            unsplit_m = mb if id(ca) in already_split else ma
            halves_meshes = [
                pm for pc, pm in split_halves_map.get(split_id, ())
                if not str(getattr(pc, "split_tag", "") or "").startswith("pin")
            ]
            if halves_meshes and all(
                assembly_guide.is_pair_linearly_clear(hm, unsplit_m)[0] for hm in halves_meshes
            ):
                continue

        va = float(abs(ma.volume)) if ma.is_watertight else float(np.prod(ma.bounds[1] - ma.bounds[0]))
        vb = float(abs(mb.volume)) if mb.is_watertight else float(np.prod(mb.bounds[1] - mb.bounds[0]))

        # Prefer splitting the enclosing non-ligand (or larger polymer) chain first
        order = []
        if getattr(cb, "mtype", None) == MoleculeType.LIGAND and getattr(ca, "mtype", None) != MoleculeType.LIGAND:
            order = [(ca, ma, cb, mb)]
        elif getattr(ca, "mtype", None) == MoleculeType.LIGAND and getattr(cb, "mtype", None) != MoleculeType.LIGAND:
            order = [(cb, mb, ca, ma)]
        elif va >= vb:
            order = [(ca, ma, cb, mb), (cb, mb, ca, ma)]
        else:
            order = [(cb, mb, ca, ma), (ca, ma, cb, mb)]

        for host_c, host_m, mate_c, mate_m in order:
            if id(host_c) in already_split:
                continue
            if getattr(host_c, "mtype", None) in (MoleculeType.LIGAND, MoleculeType.STAND):
                continue
            pos = next((k for k, (rc, _rm) in enumerate(result) if id(rc) == id(host_c)), None)
            if pos is None:
                continue
            if getattr(mate_c, "mtype", None) == MoleculeType.LIGAND:
                pieces, mks, snotes = _split_host_for_ligand(
                    host_c, host_m, mate_m, params, joint_mode=joint_mode
                )
            else:
                pieces, mks, snotes = _split_chain_for_mate(
                    host_c, host_m, mate_m, joint_mode=joint_mode, params=params
                )
            notes.extend(snotes)
            if pieces:
                result[pos:pos + 1] = pieces
                new_markers.extend(mks)
                already_split.add(id(host_c))
                split_halves_map[id(host_c)] = pieces
                notes.append(
                    f"Split {host_c.display_name()} into 2 detachable halves with {kind_lbl} "
                    f"so {mate_c.display_name()} lifts cleanly in/out."
                )
                break

    if force_split_all:
        snapshot = list(result)
        for ch, mesh in snapshot:
            if getattr(ch, "mtype", None) in (MoleculeType.LIGAND, MoleculeType.STAND):
                continue
            if getattr(ch, "split_tag", None) or id(ch) in already_split:
                continue
            pos = next((k for k, (rc, _rm) in enumerate(result) if id(rc) == id(ch)), None)
            if pos is None:
                continue
            pieces, mks, snotes = _split_single_chain(ch, mesh, joint_mode=joint_mode, params=params)
            notes.extend(snotes)
            if pieces:
                result[pos:pos + 1] = pieces
                new_markers.extend(mks)
                already_split.add(id(ch))
                notes.append(
                    f"Split {ch.display_name()} into 2 flat halves with {kind_lbl}."
                )

    return result, new_markers, notes
