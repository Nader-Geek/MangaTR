"""Stage: inpaint. Phase 1.

Reads:  the page image, each block's mask, its balloon and its panel.
Writes: clean, the patch under the block's mask.
How:    a router picks the cheapest tier that rebuilds the block's surroundings,
        per block and not per page; the model is last. Tiers: one colour, a
        smooth background (Telea), then the injected model tiers (OpenCV, AOT,
        LaMa). The order of the model tiers is decided by measuring on the
        target GPU (scripts/), not guessed. Only masked pixels ever change.

The cheap tiers are gated strictly on purpose: a fill that is wrong on a
textured background shows as a grey smear, which is worse than the slower
model. The fit is robust: refitted on the ring pixels it explains, so a few
specks do not sink it, and it is judged by how much of the ring it explains
(TypeR-Studio's way, rewritten here), not by the worst pixel (Koharu's 10/64
rule, which any outline in the ring broke). A smooth background is painted
from the fitted surface, with the ring's leftover error carried in so no seam
shows. The ring width is our own choice.
See docs/DESIGN.md, "Cleaning: a router by cost".
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import cv2
import numpy as np

RING_WIDTH = 6  # pixels of unmasked surroundings that are read (our choice)
MIN_RING_PIXELS = 32  # a smaller ring cannot be trusted: go to the model


class Tier(Protocol):
    """One way to fill a mask. Returns the filled crop, or None if it cannot."""

    name: str

    def fill(self, crop: np.ndarray, mask: np.ndarray, ring: np.ndarray) -> np.ndarray | None: ...


def ring_of(mask: np.ndarray, width: int = RING_WIDTH, valid: np.ndarray | None = None):
    """The unmasked pixels just past the mask, optionally limited to `valid`
    (a balloon or a panel), as a boolean array."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    grown = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    ring = grown & ~mask
    if valid is not None:
        ring &= valid
    return ring


# Levels: a ring pixel this close to the fit is background (TypeR-Studio: grain of a scan or a
# JPEG stays within 5 on average)
TOLERANCE = 6.0
MEAN_ERROR = 5.0  # mean distance of the explained ring pixels from the fit
# Share of the ring the fit must explain. The rest may be an outline that runs beside the mask
# (a balloon's wall the text comes close to), but not one that runs through it: see _crosses.
MIN_EXPLAINED = 0.90
SECTORS = 8  # the ring is cut into this many angles around the mask, to see where the rest lies
SECTOR_MIN = 5  # pixels of the rest in a sector for it to count
ROUNDS = 5  # refits, each on the pixels the last fit explained
SEAM_SIGMA = RING_WIDTH  # how far the ring's leftover error is carried into the mask


def _terms(xs: np.ndarray, ys: np.ndarray, degree: int, shape: tuple[int, int]) -> np.ndarray:
    """Columns of a polynomial surface: 1; x, y; x2, xy, y2. Coordinates are scaled to -1..1."""
    u = (xs.astype(np.float32) / max(1, shape[1] - 1)) * 2 - 1
    v = (ys.astype(np.float32) / max(1, shape[0] - 1)) * 2 - 1
    columns = [np.ones_like(u)]
    if degree >= 1:
        columns += [u, v]
    if degree >= 2:
        columns += [u * u, u * v, v * v]
    return np.column_stack(columns)


class _Fit:
    """A background surface fitted to the ring and judged by how much of the ring it explains."""

    def __init__(self, crop: np.ndarray, ring: np.ndarray, degree: int) -> None:
        self.degree, self.shape = degree, crop.shape[:2]
        ys, xs = np.nonzero(ring)
        self.xs, self.ys = xs, ys
        self.pixels = crop[ring].astype(np.float32)
        design = _terms(xs, ys, degree, self.shape)
        inliers = np.ones(len(xs), bool)
        coefficients = np.zeros((design.shape[1], 3), np.float32)
        for _ in range(ROUNDS):
            if inliers.sum() < max(MIN_RING_PIXELS, 2 * design.shape[1]):
                break
            coefficients, *_ = np.linalg.lstsq(design[inliers], self.pixels[inliers], rcond=None)
            error = np.abs(design @ coefficients - self.pixels).max(axis=1)
            limit = max(TOLERANCE, 1.5 * float(np.median(error[inliers])))
            inliers = error <= limit
        self.design, self.coefficients = design, coefficients
        self.error = np.abs(design @ coefficients - self.pixels).max(axis=1)
        self.inliers = self.error <= TOLERANCE
        self.ok = bool(
            len(xs) >= MIN_RING_PIXELS
            and self.inliers.mean() >= MIN_EXPLAINED
            and self.error[self.inliers].mean() <= MEAN_ERROR
        )

    def crosses(self, mask: np.ndarray) -> bool:
        """Whether what the fit leaves unexplained lies on opposite sides of the mask: a line
        or a frame that runs under the letters, which painting the surface would cut out. One
        side only is a wall the mask comes up to, and is left alone (TypeR-Studio keeps such
        "rules" too, but tells them apart by tracing them; this is the cheap test)."""
        rest = ~self.inliers
        if not rest.any():
            return False
        my, mx = np.nonzero(mask)
        angle = np.arctan2(self.ys[rest] - my.mean(), self.xs[rest] - mx.mean())
        sector = ((angle + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
        counts = np.bincount(sector, minlength=SECTORS)
        for a in range(SECTORS):
            if counts[a] < SECTOR_MIN:
                continue
            for step in range(SECTORS // 2 - 1, SECTORS // 2 + 2):  # about opposite
                if counts[(a + step) % SECTORS] >= SECTOR_MIN:
                    return True
        return False

    def paint(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """The crop with the mask filled by the surface, plus what the ring still differs by,
        carried in smoothly so no seam shows (TypeR-Studio's seam carry)."""
        height, width = self.shape
        my, mx = np.nonzero(mask)
        surface = _terms(mx, my, self.degree, self.shape) @ self.coefficients
        residual = np.zeros((height, width, 3), np.float32)
        weight = np.zeros((height, width), np.float32)
        keep = self.inliers
        residual[self.ys[keep], self.xs[keep]] = (
            self.pixels[keep] - (self.design @ self.coefficients)[keep]
        )
        weight[self.ys[keep], self.xs[keep]] = 1.0
        blurred = cv2.GaussianBlur(weight, (0, 0), SEAM_SIGMA)
        carried = (
            cv2.GaussianBlur(residual, (0, 0), SEAM_SIGMA) / np.maximum(blurred, 1e-3)[..., None]
        )
        carried[blurred < 1e-3] = 0
        out = crop.copy()
        filled = surface + carried[my, mx]
        out[my, mx] = np.clip(np.round(filled), 0, 255).astype(crop.dtype)
        return out


class FlatTier:
    """The ring is one colour (a few specks allowed): fill with it."""

    name = "flat"

    def fill(self, crop, mask, ring):
        if ring.sum() < MIN_RING_PIXELS:
            return None
        fit = _Fit(crop, ring, 0)
        return fit.paint(crop, mask) if fit.ok and not fit.crosses(mask) else None


class SmoothTier:
    """The ring is a smooth shading (a gradient balloon, a sky): fit a quadratic surface to
    it and paint that, not an interpolation of the edge, which streaks along a gradient."""

    name = "smooth"

    def fill(self, crop, mask, ring):
        if ring.sum() < MIN_RING_PIXELS:
            return None
        fit = _Fit(crop, ring, 2)
        return fit.paint(crop, mask) if fit.ok and not fit.crosses(mask) else None


CHEAP_TIERS: tuple[Tier, ...] = (FlatTier(), SmoothTier())


class Router:
    """Tries the tiers in order; the last one must always succeed."""

    def __init__(self, tiers: Sequence[Tier]) -> None:
        if not tiers:
            raise ValueError("a router needs at least one tier")
        self.tiers = tuple(tiers)

    def clean(
        self, crop: np.ndarray, mask: np.ndarray, valid: np.ndarray | None = None
    ) -> tuple[np.ndarray, str]:
        """The crop with its masked pixels rebuilt, and the name of the tier used."""
        if not mask.any():
            return crop.copy(), "none"
        ring = ring_of(mask, valid=valid)
        for tier in self.tiers:
            out = tier.fill(crop, mask, ring)
            if out is not None:
                # Only masked pixels come back: nothing outside the mask changes.
                result = crop.copy()
                result[mask] = out[mask]
                return result, tier.name
        raise RuntimeError("no tier could fill the mask; the last tier must always succeed")
