"""Audit the four /map/storms layers against the radar gates.

Usage: python scripts/investigations/map_layer_audit.py SITE:PATH [SITE:PATH ...]
Report: docs/test_reports/2026-11-15-map-layer-accuracy.md
Prints one block per volume and a final table of worst values per check.
"""
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import numpy as np
import shapely
from pyproj import Geod
from shapely.geometry import shape, Point

from src.server import _process_scan_file
from src.map_layer import (
    build_storm_geojson, build_storm_intensity_geojson,
    build_storm_audiom_centroid_geojson, build_storm_centroid_geojson,
    _object_footprint_raw,
)
from src.geometry import gate_coordinates
from src.detection import classify_intensity, degrees_to_bearing, INTENSITY_THRESHOLDS
from src.sites import haversine_distance_km
from src.summary import km2_to_mi2, km_to_miles

GEOD = Geod(ellps="WGS84")
worst = {}


def note(check, value, detail):
    """Keep the worst (largest) value per check."""
    if check not in worst or value > worst[check][0]:
        worst[check] = (value, detail)


def geo_area_km2(geom):
    return abs(GEOD.geometry_area_perimeter(geom)[0]) / 1e6


def bearing_deg(lat1, lon1, lat2, lon2):
    az, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    return az % 360.0


def ang_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def audit(site, path):
    t0 = time.time()
    scan = _process_scan_file(site, path)
    sweep = scan.reflectivity_data
    refl = np.asarray(sweep.reflectivity, dtype=float)
    lats, lons = gate_coordinates(sweep.azimuths, sweep.ranges_m, sweep.elevations, sweep.radar_lat, sweep.radar_lon)
    from src.map_layer import _gate_area_grid
    gate_area = _gate_area_grid(sweep)
    objs = {o.object_id: o for o in scan.detected_objects}
    tag = f"{site} {os.path.basename(path)[4:17]}"
    layers = {
        "footprints": build_storm_geojson(scan),
        "intensity": build_storm_intensity_geojson(scan),
        "audiom": build_storm_audiom_centroid_geojson(scan),
        "centroids": build_storm_centroid_geojson(scan),
    }
    build_s = time.time() - t0
    print(f"\n== {tag}: {len(objs)} objects, built in {build_s:.0f}s")

    # ---------- footprints ----------
    fp = layers["footprints"]
    feats = {f["properties"]["object_id"]: f for f in fp["features"]}
    omitted = fp["metadata"]["omittedObjectCount"]
    if len(feats) + omitted != len(objs):
        print(f"  F count mismatch: {len(feats)} + {omitted} != {len(objs)}")
    note("F omitted objects", omitted, tag)
    geoms = {}
    for oid, f in feats.items():
        o = objs[oid]
        g = shape(f["geometry"])
        geoms[oid] = g
        if not g.is_valid:
            note("F invalid geometry", 1, f"{tag} obj {oid}")
        mask = scan.object_masks[oid]
        gate_area_sum = float(gate_area[mask].sum())
        a = geo_area_km2(g)
        if o.area_km2 >= 20:
            note("F area error % (>=20 km2)", abs(a - o.area_km2) / o.area_km2 * 100, f"{tag} obj {oid} poly {a:.1f} obj {o.area_km2}")
        else:
            note("F area error % (<20 km2)", abs(a - o.area_km2) / o.area_km2 * 100, f"{tag} obj {oid} poly {a:.1f} obj {o.area_km2}")
        note("F obj area vs gate sum %", abs(gate_area_sum - o.area_km2) / o.area_km2 * 100, f"{tag} obj {oid}")
        # gate centres of this object outside the drawn footprint
        inside = shapely.contains_xy(g, lons[mask], lats[mask])
        miss = 1 - inside.mean()
        note("F own gates outside footprint %", miss * 100, f"{tag} obj {oid} area {o.area_km2}")
        p = f["properties"]
        d = haversine_distance_km(sweep.radar_lat, sweep.radar_lon, o.centroid_lat, o.centroid_lon)
        note("P distance_km error km", abs(d - p["distance_km"]), f"{tag} obj {oid} calc {d:.2f} prop {p['distance_km']}")
        b = bearing_deg(sweep.radar_lat, sweep.radar_lon, o.centroid_lat, o.centroid_lon)
        note("P bearing error deg", ang_diff(b, p["bearing_deg"]) if d > 2 else 0, f"{tag} obj {oid} calc {b:.1f} prop {p['bearing_deg']}")
        if p["bearing_label"] != degrees_to_bearing(p["bearing_deg"]):
            note("P bearing label wrong", 1, f"{tag} obj {oid}")
        peak = float(np.nanmax(refl[mask]))
        note("P peak dBZ error", abs(peak - p["peak_dbz"]), f"{tag} obj {oid} gates {peak} prop {p['peak_dbz']}")
        if classify_intensity(p["peak_dbz"]) != p["peak_label"]:
            note("P peak label vs rounded peak", 1, f"{tag} obj {oid} {p['peak_dbz']} {p['peak_label']}")
        if p["area_mi2"] != km2_to_mi2(p["area_km2"]) or p["distance_mi"] != km_to_miles(p["distance_km"]):
            note("P unit conversion wrong", 1, f"{tag} obj {oid}")
        # centroid placement relative to its own footprint
        cdist = g.distance(Point(o.centroid_lon, o.centroid_lat)) * 111.0
        note("P centroid outside footprint km", cdist, f"{tag} obj {oid} area {o.area_km2}")
        if p["timestamp"] != sweep.timestamp and str(p["timestamp"])[:19] != str(sweep.timestamp)[:19]:
            note("P timestamp mismatch", 1, f"{tag} {p['timestamp']} vs {sweep.timestamp}")
    # cross-object overlap of displayed footprints
    ids = list(geoms)
    tree = shapely.STRtree([geoms[i] for i in ids])
    for i, oid in enumerate(ids):
        for j in tree.query(geoms[oid]):
            if j <= i:
                continue
            inter = geoms[oid].intersection(geoms[ids[j]])
            if not inter.is_empty:
                ov = geo_area_km2(inter)
                note("F footprint overlap km2", ov, f"{tag} obj {oid}/{ids[j]}")

    # ---------- intensity bands ----------
    it = layers["intensity"]
    total_layers = sum(len(o.layers) for o in objs.values())
    note("I omitted bands", it["metadata"]["omittedBandCount"], tag)
    if len(it["features"]) + it["metadata"]["omittedBandCount"] != total_layers:
        print(f"  I count mismatch {len(it['features'])}+{it['metadata']['omittedBandCount']} != {total_layers}")
    by_obj = {}
    for f in it["features"]:
        p = f["properties"]
        oid = p["parent_object_id"]
        o = objs[oid]
        g = shape(f["geometry"])
        by_obj.setdefault(oid, []).append(g)
        lo = p["min_dbz"]
        hi = p["max_dbz"] if p["max_dbz"] is not None else math.inf
        mask = scan.object_masks[oid]
        in_band = mask & (refl >= lo) & (refl < hi)
        gate_sum = float(gate_area[in_band].sum())
        if abs(gate_sum - p["area_km2"]) > 0.05 + 0.01 * p["area_km2"]:
            note("I layer area vs gate sum %", abs(gate_sum - p["area_km2"]) / max(p["area_km2"], 0.01) * 100, f"{tag} obj {oid} {lo}-{hi}")
        a = geo_area_km2(g)
        if p["area_km2"] >= 10:
            note("I band area error % (>=10 km2)", abs(a - p["area_km2"]) / p["area_km2"] * 100, f"{tag} obj {oid} {lo}-{hi} poly {a:.1f} layer {p['area_km2']}")
        # gates inside this band polygon that belong to the object but are out of range
        sel = shapely.contains_xy(g, lons[mask], lats[mask])
        vals = refl[mask][sel]
        if vals.size:
            wrong = np.mean((vals < lo - 0.01) | (vals >= hi))
            if p["area_km2"] >= 10:
                note("I gates in band out of dBZ range % (>=10 km2)", wrong * 100, f"{tag} obj {oid} {lo}-{hi}")
        # band outside its parent display footprint
        if oid in geoms:
            out = g.difference(geoms[oid])
            note("I band outside footprint km2", geo_area_km2(out) if not out.is_empty else 0, f"{tag} obj {oid} {lo}-{hi}")
        # description numbers
        desc = p["description"]
        if f"{km2_to_mi2(p['area_km2'])} square miles" not in desc:
            note("I description area mismatch", 1, f"{tag} obj {oid}")
    for oid, gs in by_obj.items():
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                inter = gs[i].intersection(gs[j])
                if not inter.is_empty:
                    note("I same-object band overlap km2", geo_area_km2(inter), f"{tag} obj {oid}")
    for oid, o in objs.items():
        s = sum(l.area_km2 for l in o.layers)
        note("I layers sum vs object area %", abs(s - o.area_km2) / o.area_km2 * 100, f"{tag} obj {oid} layers {s:.2f} obj {o.area_km2}")

    # ---------- audiom + centroids ----------
    for name in ("audiom", "centroids"):
        lay = layers[name]
        if len(lay["features"]) != len(objs):
            note(f"{name[0].upper()} feature count mismatch", abs(len(lay["features"]) - len(objs)), tag)
        for f in lay["features"]:
            p = f["properties"]
            o = objs[p["object_id"]]
            lon, lat = f["geometry"]["coordinates"]
            if (lon, lat) != (o.centroid_lon, o.centroid_lat):
                note(f"{name} point != centroid", 1, f"{tag} obj {o.object_id}")
            if p["object_id"] in feats:
                ref = feats[p["object_id"]]["properties"]
                for k in ("distance_km", "bearing_deg", "peak_dbz", "area_km2", "description", "name", "motion_heading_label"):
                    if p.get(k) != ref.get(k):
                        note(f"{name} property differs from footprint", 1, f"{tag} obj {o.object_id} {k}")
    md = layers["audiom"]["metadata"]
    for d in md["dataProperties"]:
        vals = [f["properties"].get(d["field"]) for f in layers["audiom"]["features"]]
        vals = [v for v in vals if isinstance(v, (int, float))]
        if len(vals) < 2 or min(vals) == max(vals):
            note("A zero-range dataProperty", 1, f"{tag} {d['field']}")
    print(f"  done in {time.time() - t0:.0f}s")


for arg in sys.argv[1:]:
    site, path = arg.split(":", 1)
    try:
        audit(site, path)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        note("CRASH", 1, f"{site} {path} {exc}")

print("\n==== worst value per check ====")
for k in sorted(worst):
    v, d = worst[k]
    print(f"{v:10.3f}  {k:45s} {d}")
