"""Band walking truth: share of storm area (gate-weighted) where the band polygon a walker
stands in differs from the gate's own band (docs/test_reports/2026-11-15-map-layer-accuracy.md).
Usage: python scripts/investigations/map_walk_probe.py SITE:PATH [SITE:PATH ...]"""
import os, sys, warnings
warnings.filterwarnings("ignore")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT); os.chdir(REPO_ROOT)
import numpy as np, shapely
from shapely.geometry import shape
from src.server import _process_scan_file
from src.map_layer import build_storm_intensity_geojson, _gate_area_grid
from src.geometry import gate_coordinates
EDGES = [20, 30, 40, 50, 60, 1e9]
per = {}
tot = {"area": 0, "wrong": 0, "none": 0, "parts": 0, "bands": 0}
for arg in sys.argv[1:]:
    site, path = arg.split(":", 1)
    scan = _process_scan_file(site, path); sw = scan.reflectivity_data
    if not scan.detected_objects: continue
    refl = np.asarray(sw.reflectivity, float); ga = _gate_area_grid(sw)
    lats, lons = gate_coordinates(sw.azimuths, sw.ranges_m, sw.elevations, sw.radar_lat, sw.radar_lon)
    feats = build_storm_intensity_geojson(scan)["features"]
    by = {}
    for f in feats:
        by.setdefault(f["properties"]["parent_object_id"], []).append(f)
    v = {"area": 0, "wrong": 0, "none": 0, "parts": 0, "bands": len(feats)}
    for o in scan.detected_objects:
        m = scan.object_masks[o.object_id]
        x, y, val, w = lons[m], lats[m], refl[m], ga[m]
        gate_band = np.digitize(val, EDGES) - 1
        heard = np.full(val.shape, -1)
        for f in by.get(o.object_id, []):
            g = shape(f["geometry"]); v["parts"] += len(getattr(g, "geoms", [g]))
            b = EDGES.index(f["properties"]["min_dbz"])
            heard[shapely.contains_xy(g, x, y)] = b
        for b in range(5):
            sel = gate_band == b
            per.setdefault(b, [0, 0, 0, 0])  # area, wrong band, no band, weaker band
            per[b][0] += w[sel].sum(); per[b][1] += w[sel & (heard != b) & (heard >= 0)].sum(); per[b][2] += w[sel & (heard < 0)].sum()
            lower = sel & (heard >= 0) & (heard < b)
            per[b][3] += w[lower].sum()
        v["area"] += w.sum(); v["wrong"] += w[(heard != gate_band) & (heard >= 0)].sum(); v["none"] += w[heard < 0].sum()
    print(f"{site} {os.path.basename(path)[4:17]}: storm area {v['area']:.0f} km2, wrong band {100*v['wrong']/v['area']:.1f}%, no band {100*v['none']/v['area']:.1f}%, {v['bands']} band features, {v['parts']} polygon parts", flush=True)
    for k in tot: tot[k] += v[k]
print(f"ALL: wrong band {100*tot['wrong']/tot['area']:.1f}%, no band {100*tot['none']/tot['area']:.1f}%, parts {tot['parts']}")

for b, (a, wr, no, low) in sorted(per.items()):
    if a: print(f"gates {EDGES[b]}+ dBZ: {a:.0f} km2, heard wrong band {100*wr/a:.1f}% (heard weaker {100*low/a:.1f}%), heard no band {100*no/a:.1f}%")
