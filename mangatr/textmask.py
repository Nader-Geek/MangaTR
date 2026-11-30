"""An initial text mask for one detected box, from the pixels alone.

The detector gives a box, not the letters. The mask must cover the whole mark
of the lettering (glyph, outline, glow), not only the glyph core: a mask that
stops at the core leaves a ghost ring after cleaning. The recipe:

1. the background colour is the median of the box's border band;
2. pixels far from it (Otsu on the distance, clamped) are ink;
3. small gaps are closed; the glow and shadow around the glyph (pixels part-way
   between background and ink, connected to the ink and within reach of it) are
   added; then the ink is grown by a radius that follows the box size;
4. if nothing sensible comes out (no ink, or ink everywhere), the whole box is
   used: erasing too much inside a detected box is safer than leaving text.

A segmentation model can replace step 1-3 later; the output contract (a boolean
crop and its origin) stays the same.
"""

from __future__ import annotations

import cv2
import numpy as np

from mangatr.halo import absorb_halo
from mangatr.scene import Rect

MIN_DISTANCE = 24  # levels; below this the "ink" is noise
MAX_DISTANCE = 90
MAX_COVERAGE = 0.75  # more ink than this means the background guess failed
GLOW_SHARE = 0.35  # a pixel this fraction of the ink threshold away from the background is glow
MIN_GLOW = 10  # levels; fainter than this is the background's own texture
LIFT = 2  # px of extra growth upward: dakuten and dots sit above the glyph body
COLOUR_MARGIN = 0.15  # the colour distance must beat the grey one by this much to be used
THICK = 3.0  # a mark with a part this many times thicker than the typical stroke is art
WHOLE_SHARE = 0.25  # share of a mark that is thick for it to be dropped whole
ART_MIN_AREA = 200  # px; smaller marks (a big full stop) are never art
MIN_GLYPHS = 5  # fewer separate marks than this and there is no "typical stroke" to compare to
MIN_INK = 0.01  # less ink than this share of the crop is noise


def grow_radius(width: float, height: float) -> int:
    """How far to grow the ink to reach its halo: ~6% of the short side, 2..6 px."""
    return int(min(6, max(2, round(min(width, height) * 0.06))))


def add_glow(ink: np.ndarray, distance: np.ndarray, limit: float, reach: int) -> np.ndarray:
    """Grow `ink` (uint8 0/1) over the pixels whose distance from the background is
    at least GLOW_SHARE of `limit`, at most `reach` pixels away from the ink and
    connected to it. Seen on real pages: white lettering on a dark bubble has a
    soft shadow that a threshold at the ink level leaves behind as a ghost."""
    faint = distance >= max(MIN_GLOW, GLOW_SHARE * limit)
    step = np.ones((3, 3), np.uint8)
    grown = ink.copy()
    for _ in range(reach):
        wider = cv2.dilate(grown, step)
        wider = np.where(faint, wider, grown)
        if np.array_equal(wider, grown):
            break
        grown = wider
    return grown


def stroke_variation(ink: np.ndarray) -> float:
    """How uneven the stroke width is: std/mean of the widths along the ridges of the
    distance transform. Lettering has strokes of one width (low); stripes, grain and
    a box-wide smear do not (high). inf when there is no ink."""
    mask = ink.astype(np.uint8)
    if not mask.any():
        return float("inf")
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6)
    widths = dist[ridge] * 2
    if widths.size < 8:
        return float("inf")
    return float(widths.std() / max(widths.mean(), 1e-6))


def drop_art(ink: np.ndarray) -> np.ndarray:
    """Remove the marks that are drawing, not lettering: a blob much thicker than the strokes
    of the rest of the ink (an eye, a hand, a window the box overlaps). Lettering is made of
    strokes of one width; the typical width is the median over the ridges of the distance
    transform, and a mark with a part thicker than THICK times that is art. Needs enough
    separate marks to have a typical stroke; otherwise nothing is touched."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count <= MIN_GLYPHS:
        return ink
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6)
    if ridge.sum() < 8:
        return ink
    typical = 2 * float(np.median(dist[ridge]))
    thick = (2 * dist > THICK * typical) & (ink > 0)
    area = stats[:, cv2.CC_STAT_AREA]
    core = np.bincount(labels[thick], minlength=count)
    art = np.zeros(count, bool)
    art[1:] = (core[1:] > 0) & (area[1:] > ART_MIN_AREA)
    if not art.any():
        return ink
    # A mostly-thick mark is a drawing and goes whole. Lettering that touches a drawing is
    # one component with it (outlined glyphs merge): only the thick body is removed, and
    # the strokes left standing are lettering.
    whole = art & (core >= WHOLE_SHARE * np.maximum(area, 1))
    body = cv2.dilate(thick.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * int(np.ceil(THICK * typical / 2)) + 3,) * 2)) > 0
    keep = (ink > 0) & ~whole[labels] & ~(art[labels] & body)
    return keep.astype(np.uint8)


def _distances(crop: np.ndarray, band: int) -> list[tuple[str, np.ndarray]]:
    """The ways to measure "how far from the background": grey level (first) and the
    distance in colour. Coloured lettering whose grey level equals the background's
    (pink on beige stripes) only shows in the second."""
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    background = float(np.median(_border_band(gray, band)))
    by_grey = np.abs(gray.astype(np.float32) - background)
    edge = np.concatenate(
        [
            crop[:band].reshape(-1, 3),
            crop[-band:].reshape(-1, 3),
            crop[:, :band].reshape(-1, 3),
            crop[:, -band:].reshape(-1, 3),
        ]
    )
    colour = np.median(edge, axis=0).astype(np.float32)
    by_colour = np.linalg.norm(crop.astype(np.float32) - colour, axis=2) / np.sqrt(3.0)
    return [("grey", by_grey), ("colour", by_colour)]


def _ink_of(distance: np.ndarray) -> tuple[np.ndarray, float]:
    scaled = np.clip(distance, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    limit = float(np.clip(otsu, MIN_DISTANCE, MAX_DISTANCE))
    return (distance >= limit).astype(np.uint8), limit


def _usable(ink: np.ndarray) -> bool:
    share = float(ink.mean())
    return MIN_INK <= share <= MAX_COVERAGE


def _border_band(gray: np.ndarray, band: int) -> np.ndarray:
    band = max(1, min(band, gray.shape[0] // 2, gray.shape[1] // 2))
    inner = np.zeros(gray.shape, bool)
    inner[band:-band, band:-band] = True
    return gray[~inner]


def text_mask(rgb: np.ndarray, frame: Rect, *, pad: int = 4) -> tuple[int, int, np.ndarray]:
    """(x0, y0, mask) where mask is a boolean crop of the page starting at
    (x0, y0), covering the box plus `pad` pixels (clamped to the page)."""
    height, width = rgb.shape[:2]
    x0, y0 = max(0, int(frame.x) - pad), max(0, int(frame.y) - pad)
    x1, y1 = (
        min(width, int(np.ceil(frame.right)) + pad),
        min(height, int(np.ceil(frame.bottom)) + pad),
    )
    crop = rgb[y0:y1, x0:x1]
    whole = np.ones(crop.shape[:2], bool)
    if crop.size == 0 or min(crop.shape[:2]) < 3:
        return x0, y0, whole

    band = max(1, min(max(2, pad), crop.shape[0] // 2, crop.shape[1] // 2))
    chosen: tuple[float, np.ndarray, np.ndarray, float] | None = None
    for name, candidate in _distances(crop, band):
        ink, limit = _ink_of(candidate)
        if not _usable(ink):
            continue
        score = stroke_variation(ink)
        if chosen is None or (name == "colour" and score < chosen[0] - COLOUR_MARGIN):
            chosen = (score, candidate, ink, limit)
    if chosen is None:
        return x0, y0, whole
    _, distance, ink, limit = chosen
    ink = drop_art(ink)

    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, close)
    radius = grow_radius(frame.w, frame.h)
    ink = add_glow(ink, distance, limit, 2 * radius + 2)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    grown = cv2.dilate(ink, grow)
    grown[:-LIFT] |= grown[LIFT:]  # one pixel row up per LIFT: the marks above the glyphs
    mask = absorb_halo(crop, grown.astype(bool))
    if mask.mean() > MAX_COVERAGE:
        return x0, y0, whole
    return x0, y0, mask
