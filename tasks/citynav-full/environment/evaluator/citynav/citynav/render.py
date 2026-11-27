"""Scene rasters and the crop renderer of CityNav.

Ported from the official CityNav code (github.com/water-cookie/citynav, MIT licence),
gsamllavanav/observation/cropclient.py, maps/map.py and maps/gsam_map.py
(update_from_map_cache): the drone looks straight down, and its view is the square of side
2 x (altitude above ground) around it, turned with its heading, cut out of a 0.1 m ortho-image
and surface model of the scene and resampled to the requested size.

A scene directory holds:
  rgb.png      ortho-image, 8-bit RGB, 0.1 m per pixel, row 0 at the north edge
  height.npy   surface height (m, float32), same grid; cells without points hold -1.0
  meta.json    {"bounds": [x_min, y_min, x_max, y_max], "ground_level": m, "resolution": 0.1}
  gsam.npz     optional: Grounded-SAM detection maps of phrases over the scene, see GSAM_*
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import Pose, view_area_corners

# Grounded-SAM cache (official data/gsam/full_scan_(100, 240, 410).npz, split per scene): one
# 240 x 240 map per phrase covering 410 m x 410 m from the scene's north-west bounds corner.
GSAM_SIZE = 240
GSAM_METERS = 410.0


class Scene:
    def __init__(self, directory: str | Path, load_gsam: bool = True):
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        self.name = meta.get("name", d.name)
        self.bounds = tuple(meta["bounds"])
        self.ground_level = float(meta["ground_level"])
        self.res = float(meta.get("resolution", 0.1))
        self.rgb = cv2.cvtColor(cv2.imread(str(d / "rgb.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        self.height = np.load(d / "height.npy", mmap_mode=None).astype(np.float32, copy=False)
        self.gsam = {}
        if load_gsam and (d / "gsam.npz").exists():
            with np.load(d / "gsam.npz") as z:
                self.gsam = {k: z[k] for k in z.files}

    # world (x, y) -> raster (row, col), the affine of the official rasters
    def rowcol(self, xy: np.ndarray) -> np.ndarray:
        x_min, _, _, y_max = self.bounds
        xy = np.asarray(xy, dtype=np.float64)
        return np.stack([(y_max - xy[..., 1]) / self.res, (xy[..., 0] - x_min) / self.res], axis=-1)

    def _transform(self, pose: Pose, size: int) -> np.ndarray:
        rc = np.floor(self.rowcol(view_area_corners(pose, self.ground_level)))   # rasterio's index()
        src = np.flip(rc, axis=-1).astype(np.float32)                # (col, row)
        dst = np.array([(0, 0), (size - 1, 0), (size - 1, size - 1), (0, size - 1)], np.float32)
        return cv2.getPerspectiveTransform(src, dst)

    def crop_rgb(self, pose: Pose, size: int) -> np.ndarray:
        """size x size x 3 uint8; the top of the image is ahead of the drone."""
        return cv2.warpPerspective(self.rgb, self._transform(pose, size), (size, size))

    def crop_depth(self, pose: Pose, size: int) -> np.ndarray:
        """size x size float32: metres from the drone down to the surface (as the official 'depth')."""
        h = cv2.warpPerspective(self.height, self._transform(pose, size), (size, size))
        return (np.float32(pose.z) - h).astype(np.float32)

    def gsam_view(self, pose: Pose, phrases: list[str]) -> np.ndarray:
        """GSAM_SIZE x GSAM_SIZE float16 map: the cached detections of any of `phrases`
        (max over phrases), inside the current view area only, zero elsewhere."""
        x_min, _, _, y_max = self.bounds
        ppm = GSAM_SIZE / GSAM_METERS
        corners = view_area_corners(pose, self.ground_level)
        cols = np.round((corners[:, 0] - x_min) * ppm).astype(np.int32)
        rows = np.round((y_max - corners[:, 1]) * ppm).astype(np.int32)
        mask = cv2.fillConvexPoly(np.zeros((GSAM_SIZE, GSAM_SIZE), np.uint8), np.stack([cols, rows], 1), 1).astype(bool)
        out = np.zeros((GSAM_SIZE, GSAM_SIZE), np.float16)
        for p in phrases:
            m = self.gsam.get(gsam_key(p))
            if m is not None:
                out[mask] = np.maximum(out[mask], m[mask])
        return out


def gsam_key(phrase: str) -> str:
    """Key of a phrase in a scene's gsam.npz (the official cache key without the scene name)."""
    return phrase.replace("/", " ").lower()
