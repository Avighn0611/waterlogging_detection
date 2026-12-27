"""Where are the canals and river channels? (from OpenStreetMap lines)

Water seen inside a canal or inside the Ghaggar's own bed is channel water, not
waterlogged land. This gives, for any map grid, the distance of each pixel
from the nearest canal line and from the nearest river line.

  canals  = OSM waterway=canal (Indira Gandhi Canal, Gang Canal, other canals).
            Small ditches and drains (a few metres wide) are left alone: they
            are too thin to show up as water, and wet fields beside them are
            real waterlogging.
  rivers  = OSM waterway=river or stream (Ghaggar and its channels).

The lines come from data/risk_layers/osm_waterways.json (an Overpass download).
"""
import json
import os

import numpy as np
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OSM = os.path.join(ROOT, "data", "risk_layers", "osm_waterways.json")
NEAR_M = 60          # inside this distance of a line counts as the channel itself


def _lines(kinds):
    to_utm = Transformer.from_crs(4326, 32643, always_xy=True)
    out = []
    for e in json.load(open(OSM))["elements"]:
        if e.get("tags", {}).get("waterway") in kinds and "geometry" in e:
            xs, ys = to_utm.transform([p["lon"] for p in e["geometry"]],
                                      [p["lat"] for p in e["geometry"]])
            out.append({"type": "LineString", "coordinates": list(zip(xs, ys))})
    return out


def distances(transform, shape):
    """Metres from each pixel to the nearest canal line and river line (UTM 43N grid)."""
    size = abs(transform.a)
    res = {}
    for name, kinds in [("canal", {"canal"}), ("river", {"river", "stream"})]:
        burnt = rasterize([(g, 1) for g in _lines(kinds)], out_shape=shape,
                          transform=transform, fill=0, all_touched=True, dtype="uint8")
        res[name] = distance_transform_edt(burnt == 0) * size
    return res["canal"], res["river"]


def channel(transform, shape, near_m=NEAR_M):
    """True where a pixel is canal or river bed, not a field: within near_m of a
    canal line or a river line.

    Land cover cannot help beside the Ghaggar: ESA WorldCover calls 87 % of the
    wet ground within 60 m of the river line farmland, because the river bed is
    farmed in dry years. So the bed is taken as a fixed band on each side of the
    line, and wet fields further out are kept as waterlogging.
    """
    canal_d, river_d = distances(transform, shape)
    return (canal_d <= near_m) | (river_d <= near_m)
