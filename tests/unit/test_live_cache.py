from unittest.mock import MagicMock
from types import SimpleNamespace
from threading import Event, RLock, Thread

import src.server as server


def test_scan_timestamp_iso_utc_is_normalized_for_archive_lookup():
    assert server._parse_datetime("2026-09-12T16:09:33Z").isoformat() == "2026-09-12T16:09:33"


def _clear_live_state():
    with server._state_lock:
        server._historical_scans.clear()
        server._historical_requests.clear()
        server._refreshing_sites.clear()
        server._refresh_started_at.clear()
        server._refresh_errors.clear()
        server._site_ingest_locks.clear()
    server._map_layers.clear()
    server._histories.clear()


def test_live_refresh_is_coalesced(monkeypatch):
    _clear_live_state()
    executor = MagicMock()
    monkeypatch.setattr(server, "_refresh_executor", executor)
    monkeypatch.setattr(server, "_refresh_interval_seconds", 60)

    try:
        assert server._schedule_live_refresh("KIWA") is True
        assert server._schedule_live_refresh("KIWA") is True
        assert executor.submit.call_count == 1
    finally:
        _clear_live_state()


def test_forced_live_refresh_bypasses_background_rate_limit(monkeypatch):
    _clear_live_state()
    executor = MagicMock()
    monkeypatch.setattr(server, "_refresh_executor", executor)
    monkeypatch.setattr(server, "_refresh_interval_seconds", 60)

    try:
        assert server._schedule_live_refresh("KIWA") is True
        assert server._schedule_live_refresh("KIWA", force=True) is True
        # The first job is still in flight, so both callers correctly share it.
        assert executor.submit.call_count == 1
        with server._state_lock:
            server._refreshing_sites.clear()
        assert server._schedule_live_refresh("KIWA", force=True) is True
        assert executor.submit.call_count == 2
    finally:
        _clear_live_state()


def test_different_sites_can_ingest_concurrently(monkeypatch):
    """A slow site must not make an unrelated location wait in the queue."""
    _clear_live_state()
    both_started = Event()
    release = Event()
    started: list[str] = []
    started_lock = RLock()

    monkeypatch.setattr(server, "fetch_scan", lambda site_id, dt=None: f"/{site_id}")

    def slow_process(site_id, _filepath):
        with started_lock:
            started.append(site_id)
            if len(started) == 2:
                both_started.set()
        release.wait(1)
        return SimpleNamespace(site_id=site_id)

    monkeypatch.setattr(server, "_process_scan_file", slow_process)
    monkeypatch.setattr(server, "_track_live_scan", lambda *_args: None)
    workers = [
        Thread(target=server._ingest_to_buffer, args=(site_id,))
        for site_id in ("KIWA", "KMLB")
    ]
    try:
        for worker in workers:
            worker.start()
        assert both_started.wait(0.5), "different sites were serialized"
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=1)
        _clear_live_state()


def test_failed_live_refresh_can_be_retried_without_waiting_the_normal_interval(monkeypatch):
    _clear_live_state()
    monkeypatch.setattr(server, "_schedule_recurring_refresh", lambda _site_id: None)
    monkeypatch.setattr(server, "_ingest_to_buffer", MagicMock(side_effect=RuntimeError("temporary fetch failure")))
    try:
        server._refresh_live_scan("KOHX")
        with server._state_lock:
            last_started = server._refresh_started_at["KOHX"]
        elapsed = (server.datetime.now() - last_started).total_seconds()
        assert elapsed >= server._refresh_interval_seconds - server.LIVE_REFRESH_FAILURE_RETRY_SECONDS
    finally:
        _clear_live_state()


def test_live_refresh_publishes_completed_scan_without_waiting_for_map_build(monkeypatch):
    _clear_live_state()
    ingested = []
    monkeypatch.setattr(
        server, "_ingest_to_buffer", lambda site_id, *_args, **_kwargs: ingested.append(site_id)
    )
    monkeypatch.setattr(server, "_schedule_recurring_refresh", lambda _site_id: None)
    blocked_builder = MagicMock(side_effect=AssertionError("live refresh must not prebuild layers"))
    monkeypatch.setattr(server, "_prepared_map_layers", blocked_builder)
    try:
        server._refresh_live_scan("KJAX")
        assert ingested == ["KJAX"]
        blocked_builder.assert_not_called()
    finally:
        _clear_live_state()


def test_location_relevance_filter_hides_remote_interpretations_but_records_them():
    near = {
        "type": "Feature",
        "properties": {
            "object_id": 1, "centroid_lat": 33.5, "centroid_lon": -112.1,
            "distance_km": 20.0, "description": "Nearby echo.", "soundPriority": 500,
        },
    }
    remote_band = {
        "type": "Feature",
        "properties": {
            "object_id": 2, "centroid_lat": 31.7415, "centroid_lon": -113.344,
            "distance_km": 233.0, "description": "Remote echo.", "soundPriority": 650,
        },
    }
    geojson = {"type": "FeatureCollection", "metadata": {}, "features": [near, remote_band]}

    filtered = server._filter_map_features_by_relevance(
        geojson, 33.4484, -112.0741, 75.0, 0.5
    )

    assert [feature["properties"]["object_id"] for feature in filtered["features"]] == [1]
    assert filtered["metadata"]["relevanceRadiusMiles"] == 75.0
    assert filtered["metadata"]["relevanceOmittedObjectCount"] == 1
    assert filtered["metadata"]["relevanceOmittedFeatureCount"] == 1
    assert [round(value, 4) for value in filtered["bbox"]] == [
        -113.3736, 32.3614, -110.7746, 34.5354
    ]


def test_relevance_filter_demotes_elevated_beam_when_a_wide_radius_is_requested():
    feature = {
        "type": "Feature",
        "properties": {
            "object_id": 2, "centroid_lat": 31.7415, "centroid_lon": -113.344,
            "distance_km": 233.0, "description": "Remote echo.", "soundPriority": 650,
        },
    }
    geojson = {"type": "FeatureCollection", "metadata": {}, "features": [feature]}

    filtered = server._filter_map_features_by_relevance(
        geojson, 33.4484, -112.0741, 200.0, 0.5
    )

    properties = filtered["features"][0]["properties"]
    assert properties["beamHeightKmAboveRadar"] == 5.2
    assert properties["surfacePrecipitationObservable"] is False
    assert properties["soundPriority"] == 250
    assert "elevated evidence" in properties["description"]


def test_empty_local_result_has_a_truthful_geographic_location_anchor():
    geojson = {"type": "FeatureCollection", "metadata": {}, "features": []}

    filtered = server._filter_map_features_by_relevance(
        geojson, 33.4484, -112.0741, 75.0, 0.5
    )

    assert filtered["metadata"]["relevanceEmpty"] is True
    assert filtered["metadata"]["relevanceLocationAnchor"] is True
    anchor = filtered["features"]
    assert len(anchor) == 1
    assert anchor[0]["geometry"] == {
        "type": "Point", "coordinates": [-112.0741, 33.4484]
    }
    assert anchor[0]["properties"]["isLocationAnchor"] is True
    assert "no nearby interpreted echoes" in anchor[0]["properties"]["name"]


def test_prepared_map_layers_are_built_once_per_real_volume(monkeypatch, tmp_path):
    _clear_live_state()
    source = tmp_path / "KIWA20260907_222941_V06"
    source.write_bytes(b"radar")
    scan = SimpleNamespace(
        site_id="KIWA",
        source_path=str(source),
        reflectivity_data=SimpleNamespace(timestamp="2026-09-07T22:29:41Z"),
    )
    builders = [
        "build_storm_geojson",
        "build_storm_intensity_geojson",
        "build_storm_audiom_centroid_geojson",
        "build_storm_centroid_geojson",
    ]
    mocks = []
    for name in builders:
        mock = MagicMock(return_value={"type": "FeatureCollection", "features": []})
        monkeypatch.setattr(server, name, mock)
        mocks.append(mock)

    try:
        first = server._prepared_map_layers(scan)
        second = server._prepared_map_layers(scan)
        assert first == second
        assert all(mock.call_count == 1 for mock in mocks)
    finally:
        _clear_live_state()


def test_completed_map_layer_does_not_wait_for_another_site_ingest(tmp_path):
    _clear_live_state()
    source = tmp_path / "KIWA20260907_222941_V06"
    source.write_bytes(b"radar")
    scan = SimpleNamespace(
        site_id="KIWA",
        source_path=str(source),
        reflectivity_data=SimpleNamespace(timestamp="2026-09-07T22:29:41Z"),
    )
    expected = {"audiom": {"type": "FeatureCollection", "features": []}}
    server._map_layers.put(server._map_layer_cache_key(scan), expected, pinned=False)

    finished = Event()
    result = []

    def read_cached_layer():
        result.append(server._prepared_map_layers(scan, {"audiom"}))
        finished.set()

    other_site_lock = server._site_ingest_lock("KMLB")
    other_site_lock.acquire()
    worker = Thread(target=read_cached_layer)
    try:
        worker.start()
        assert finished.wait(0.5), "cached map layer waited for an unrelated ingest"
        assert result == [expected]
    finally:
        other_site_lock.release()
        worker.join(timeout=1)
        _clear_live_state()


from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from tests.unit.test_tracker import _make_object, _make_scan

T0 = datetime(2026, 9, 12, 18, 0)


def _scripted_site(monkeypatch, scans_by_path, live_paths):
    live_order = iter(live_paths)
    monkeypatch.setattr(
        server,
        "fetch_scan",
        lambda site_id, dt=None: "/old" if dt is not None else next(live_order),
    )
    monkeypatch.setattr(server, "_process_scan_file", lambda site_id, path: scans_by_path[path])


def _two_live_one_old():
    return {
        "/live-1": _make_scan("KTLX", T0, [_make_object(1, 35.3, -97.3)]),
        "/live-2": _make_scan("KTLX", T0 + timedelta(minutes=5), [_make_object(1, 35.3, -97.3)]),
        "/old": _make_scan("KTLX", T0 - timedelta(hours=1), [_make_object(1, 35.0, -98.0)]),
    }


def test_historical_request_never_advances_or_resets_live_tracking(monkeypatch):
    _clear_live_state()
    _scripted_site(monkeypatch, _two_live_one_old(), ["/live-1", "/live-2"])
    try:
        server._ingest_to_buffer("KTLX")
        server._ingest_to_buffer("KTLX")
        tracker = server._site_tracker("KTLX")
        live_state = [(track.track_id, len(track.positions)) for track in tracker.active_tracks]
        assert live_state == [(1, 2)]

        old = server._ingest_to_buffer("KTLX", T0 - timedelta(hours=1))

        assert old.tracking is None
        assert [(t.track_id, len(t.positions)) for t in tracker.active_tracks] == live_state
        assert tracker.last_scan_timestamp == T0 + timedelta(minutes=5)
    finally:
        _clear_live_state()


def test_live_volume_older_than_the_tracked_one_is_not_tracked(monkeypatch):
    _clear_live_state()
    scans = _two_live_one_old()
    _scripted_site(monkeypatch, scans, ["/live-2", "/live-1"])
    try:
        server._ingest_to_buffer("KTLX")
        stale_live = server._ingest_to_buffer("KTLX")
        assert stale_live.tracking is None
        assert server._site_tracker("KTLX").last_scan_timestamp == T0 + timedelta(minutes=5)
    finally:
        _clear_live_state()


def test_tracks_for_an_older_scan_come_from_that_scan(monkeypatch):
    _clear_live_state()
    _scripted_site(monkeypatch, _two_live_one_old(), ["/live-1", "/live-2"])
    try:
        first = server._ingest_to_buffer("KTLX")
        server._ingest_to_buffer("KTLX")
        monkeypatch.setattr(server, "_live_or_ingest", lambda site_id, dt=None: (first, False))

        data = TestClient(server.app).get(
            "/tracks/KTLX", params={"datetime": "2026-09-12T18:00:00"}
        ).json()

        assert data["tracking_context"] == "tracked"
        assert [len(track["positions"]) for track in data["tracks"]] == [1]
    finally:
        _clear_live_state()


def test_untracked_scan_reports_no_tracks_and_unavailable_context(monkeypatch):
    _clear_live_state()
    untracked = _make_scan("KTLX", T0 - timedelta(hours=1), [_make_object(1, 35.0, -98.0)])
    monkeypatch.setattr(server, "_live_or_ingest", lambda site_id, dt=None: (untracked, False))
    try:
        client = TestClient(server.app)
        tracks = client.get("/tracks/KTLX", params={"datetime": "2026-09-12T17:00:00"}).json()
        summary = client.get("/summary/KTLX", params={"datetime": "2026-09-12T17:00:00"}).json()

        assert tracks["tracking_context"] == "unavailable"
        assert tracks["tracks"] == []
        assert tracks["recent_events"] == []
        assert summary["tracking_context"] == "unavailable"
    finally:
        _clear_live_state()


def _scan_with_a_radial_storm(start_km: float, end_km: float):
    """One storm on the radar's north ray, from start_km to end_km out."""
    from datetime import datetime

    import numpy as np

    from src.buffer import BufferedScan
    from src.detection import DetectedObject, IntensityLayerData
    from src.parser import SweepData

    azimuths = np.arange(0.0, 360.0, 1.0)
    ranges_m = np.arange(2000.0, 250001.0, 1000.0)
    mask = np.zeros((len(azimuths), len(ranges_m)), dtype=bool)
    gates = (ranges_m >= start_km * 1000.0) & (ranges_m <= end_km * 1000.0)
    mask[0:3, gates] = True
    centre_km = (start_km + end_km) / 2.0
    radar_lat, radar_lon = 33.2892, -111.6700
    return BufferedScan(
        timestamp=datetime(2026, 10, 30, 23, 0),
        site_id="KIWA",
        reflectivity_data=SweepData(
            reflectivity=np.where(mask, 45.0, np.nan),
            azimuths=azimuths, ranges_m=ranges_m,
            radar_lat=radar_lat, radar_lon=radar_lon,
            elevation_angle=0.5, elevations=np.full(len(azimuths), 0.5),
            elevation_angles=[0.5], radar_alt_m=420.0,
            timestamp="2026-10-30T23:00:00Z",
        ),
        detected_objects=[DetectedObject(
            object_id=1, centroid_lat=radar_lat + centre_km / 111.2, centroid_lon=radar_lon,
            distance_km=centre_km, bearing_deg=1.0, peak_dbz=45.0, peak_label="heavy precipitation",
            area_km2=float(mask.sum()) * 1.8,
            layers=[IntensityLayerData("heavy precipitation", 40, 50, float(mask.sum()) * 1.8)],
        )],
        labeled_grid=mask.astype(int),
        object_masks={1: mask},
    )


def _layers(scan):
    from src.map_layer import (
        build_storm_audiom_centroid_geojson, build_storm_centroid_geojson,
        build_storm_geojson, build_storm_intensity_geojson,
    )
    return {
        "footprints": build_storm_geojson(scan),
        "intensity": build_storm_intensity_geojson(scan),
        "audiom": build_storm_audiom_centroid_geojson(scan),
        "centroids": build_storm_centroid_geojson(scan),
    }


def _kept_object_ids(layer):
    return {f["properties"].get("object_id") for f in layer["features"] if not f["properties"].get("isLocationAnchor")}


def test_a_storm_whose_edge_is_inside_the_radius_is_kept_in_every_layer():
    """KIWA 2026-10-30 22:44-23:51: a 63-66 dBZ storm of 850-980 km2 had its
    edge 74 miles from Phoenix and its centre 82-84 miles away.  The filter
    used the centre, so the storm was missing from all four map layers.
    """
    scan = _scan_with_a_radial_storm(start_km=100.0, end_km=160.0)  # edge 62 mi, centre 81 mi
    radar = scan.reflectivity_data
    for name, layer in _layers(scan).items():
        kept = server._map_layer_for_location(layer, scan, radar.radar_lat, radar.radar_lon, 75.0)
        assert _kept_object_ids(kept) == {1}, f"{name} dropped a storm whose edge is 62 miles away"


def test_a_storm_entirely_beyond_the_radius_is_dropped_from_every_layer():
    scan = _scan_with_a_radial_storm(start_km=130.0, end_km=160.0)  # edge 81 mi
    radar = scan.reflectivity_data
    for name, layer in _layers(scan).items():
        kept = server._map_layer_for_location(layer, scan, radar.radar_lat, radar.radar_lon, 75.0)
        assert _kept_object_ids(kept) == set(), f"{name} kept a storm 81 miles away"
