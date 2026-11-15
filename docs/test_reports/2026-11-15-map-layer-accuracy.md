# Map layer accuracy audit (2026-11-15)

## Scope

The four layers of `/map/storms`:

- footprints (`build_storm_geojson`),
- intensity bands (`build_storm_intensity_geojson`),
- Audiom points (`build_storm_audiom_centroid_geojson`),
- centroids (`build_storm_centroid_geojson`),

and the location filter that all four go through (`_map_layer_for_location`).

The existing proofs already cover footprint walking truth, holes, the north
seam, area and edge resolution (`tests/e2e/test_proof_shape_truth.py`), and
centroid placement (`tests/e2e/test_proof_geographic_placement.py`).

## Method

`scripts/investigations/map_layer_audit.py` builds the four layers for each
volume and compares them with the radar gates. `map_walk_probe.py` measures
walking truth for bands: for each gate of a storm, is the band polygon that
contains the gate centre the band of the gate's own value?

Volumes: KIWA 2026-10-30 23:31 and 2026-11-02 00:45, KJAX 2026-09-14 04:19,
KEMX 2026-07-12 05:12, KFTG 2026-09-21 04:04, KATX 2026-09-25 04:07, KMLB
2026-09-08 01:35, KEYX 2026-04-10 18:29, and KTLX 2026-09-14 04:09 (no storms).
In total, 378 storms with 105,000 km2 of storm area.

## Checks that passed before any change

| Check | Worst value |
|---|---|
| Storms with no footprint | 0 |
| Footprint area against gate area, storms of 20 km2 or more | 5.3% |
| Overlap between two storms' footprints | 0.003 km2 |
| `distance_km` against the centroid | 0.05 km |
| `bearing_deg` against the centroid | 0.22 degrees |
| `peak_dbz` against the storm's gates | 0.0 dB |
| Band layer areas against the storm area | 0.13% |
| Overlap between bands of one storm | 0 km2 |
| Audiom and centroid points against the storm centroid | exact |
| Audiom and centroid properties against the footprint properties | identical |
| Audiom data properties with a zero range | none |

## Finding 1: strong bands were drawn too small

Bands were contoured by interpolating between gate values. A strong gate
beside much weaker gates got a boundary close to its own centre, and the
100 m map simplification then moved the boundary past the centre. Walking
truth before the change:

| Gates at | Heard a weaker band |
|---|---:|
| 30+ dBZ | 4.6% |
| 40+ dBZ | 8.0% |
| 50+ dBZ | 7.2% |
| 60+ dBZ | 6.3% |

The error was always toward the weaker band, so heavy and severe cores were
drawn too small. Over all storm area, 1.7% of ground was in the wrong band.

**Change:** `src/contours.py` now contours each level as the binary mask
`field >= level`, the same way `contour_mask` draws a footprint. Each
boundary runs half a gate out from the last gate at or above the level.

| Measure | Before | After |
|---|---:|---:|
| Storm area in the wrong band | 1.7% | 0.0% |
| 40+ dBZ ground heard as a weaker band | 8.0% | 0.0% |
| Intensity layer, KATX (busiest volume) | 49.7 s, 142,836 vertices | 27.7 s, 126,237 vertices |
| Precipitation field, KATX | 53.5 s, 212,029 vertices | 27.2 s, 188,227 vertices |
| Intensity layer, KMLB | 23.8 s, 81,276 vertices | 17.7 s, 68,549 vertices |
| Band polygon pieces, 8 volumes | 14,018 | 15,289 |

The compact-history proof shows the stored map layers 13-27% smaller.

**Known limit (unchanged):** marching squares draws a single isolated gate as
the diamond inside it, half the gate's area. A band made of scattered single
gates is therefore drawn smaller than its gate area. On the KATX rain shield,
the 40-50 dBZ band (28.8 km2 in 57 pieces) is drawn at 20.4 km2, from 11.4
km2 before. Footprints have the same limit
(`test_isolated_gate_field_contour_matches_its_binary_mask_contour`).

## Finding 2: storms at the edge of the local map were dropped

The location filter kept or dropped a storm by the distance to its centroid.
On KIWA 2026-10-30 from 22:44 to 23:51, a 63-66 dBZ storm of 850-980 km2 had
its edge 74 miles from Phoenix and its centre 82-84 miles away. The default
75-mile map left it out of all four layers. At 2026-11-02 00:45, a 953 km2
storm with its edge 65 miles away was left out.

**Change:** `_object_nearest_miles` in `src/server.py` measures the distance
to each storm's nearest gate centre, and the filter uses it for every feature
of that storm. Bands carry their parent's `object_id`, so all four layers keep
the same storms. On KIWA 2026-10-30 22:44 the filter keeps 22 of 40 storms at
75 miles (21 before) and 3 at 20 miles (1 before). It takes 7 ms on that scan
and 56 ms on the KATX scan.

## Not changed

- An Audiom or centroid point can lie outside its own storm. The centroid is
  reflectivity-weighted (owner decision, 2026-09-13), so a curved storm can
  have its centre outside its outline: 3.4 km for a 164 km2 storm on KIWA.
- Small footprints: up to 9% of a 10.7 km2 storm's gate centres are outside
  its displayed (100 m simplified) outline. The shape-truth proof bounds this
  over whole volumes.
