"""Testy kształtów odcinków z shapes.txt."""

import zipfile

import pandas as pd
import pytest

from delays.shapes import segment_shapes

# punkty co około 0,001 stopnia, czyli około 110 m szerokości i 71 m długości geograficznej
LAT0, LON0 = 50.06, 19.94


def _write_gtfs(static, shape_pts, stops, pattern, name="GTFS_KRK_A_abc.zip"):
    static.mkdir(parents=True, exist_ok=True)
    shapes = pd.DataFrame(
        {
            "shape_id": ["s1"] * len(shape_pts),
            "shape_pt_lat": [p[0] for p in shape_pts],
            "shape_pt_lon": [p[1] for p in shape_pts],
            "shape_pt_sequence": list(range(1, len(shape_pts) + 1)),
            "shape_dist_traveled": [None] * len(shape_pts),
        }
    )
    stops_df = pd.DataFrame(
        {
            "stop_id": list(stops),
            "stop_lat": [p[0] for p in stops.values()],
            "stop_lon": [p[1] for p in stops.values()],
        }
    )
    trips = pd.DataFrame({"trip_id": ["t1"], "shape_id": ["s1"]})
    stop_times = pd.DataFrame(
        {
            "trip_id": ["t1"] * len(pattern),
            "stop_id": pattern,
            "stop_sequence": list(range(1, len(pattern) + 1)),
        }
    )
    with zipfile.ZipFile(static / name, "w") as z:
        z.writestr("shapes.txt", shapes.to_csv(index=False))
        z.writestr("stops.txt", stops_df.to_csv(index=False))
        z.writestr("trips.txt", trips.to_csv(index=False))
        z.writestr("stop_times.txt", stop_times.to_csv(index=False))
    pd.DataFrame(
        {"feed": ["A"], "filename": [name], "first_seen_utc": ["2026-09-28T23:00:00+00:00"]}
    ).to_csv(static / "versions.csv", index=False)


def test_segment_follows_route_corner(tmp_path):
    # trasa w kształcie litery L, przystanki na końcach i na rogu
    corner = (LAT0, LON0 + 0.01)
    shape_pts = [(LAT0, LON0), corner, (LAT0 + 0.01, LON0 + 0.01)]
    stops = {1: (LAT0, LON0), 2: (LAT0 + 0.01, LON0 + 0.01)}
    _write_gtfs(tmp_path, shape_pts, stops, [1, 2])
    out = segment_shapes(tmp_path)
    row = out.iloc[0]
    assert (row["prev_stop_id"], row["stop_id"]) == (1, 2)
    # kształt przechodzi przez róg, a nie na skos
    assert len(row["path_lat"]) == 3
    assert row["path_lat"][1] == pytest.approx(corner[0], abs=1e-6)
    assert row["path_lon"][1] == pytest.approx(corner[1], abs=1e-6)
    # długość po trasie to suma obu ramion, czyli około 716 m i 1105 m
    assert row["route_dist_m"] == pytest.approx(716 + 1105, rel=0.01)
    assert row["snap_dist_m"] < 1


def test_segment_on_out_and_back_route_uses_return_leg(tmp_path):
    # trasa tam i z powrotem, droga powrotna biegnie 22 m obok drogi tam
    far = (LAT0, LON0 + 0.01)
    shape_pts = [(LAT0, LON0), far, (LAT0 + 0.0002, LON0)]
    # przystanek 3 leży bliżej drogi tam (6 m) niż drogi powrotnej (17 m)
    stops = {1: (LAT0, LON0), 2: far, 3: (LAT0 + 0.00005, LON0 + 0.0005)}
    _write_gtfs(tmp_path, shape_pts, stops, [1, 2, 3])
    out = segment_shapes(tmp_path).set_index(["prev_stop_id", "stop_id"])
    # odcinek 2 -> 3 to droga powrotna bez ostatnich około 36 m
    assert out.loc[(2, 3), "route_dist_m"] == pytest.approx(716 - 36, rel=0.03)
    assert out.loc[(1, 2), "route_dist_m"] == pytest.approx(716, rel=0.02)


def test_segment_without_route_nearby_gets_no_shape(tmp_path):
    # przystanek 2 leży około 550 m od trasy
    shape_pts = [(LAT0, LON0), (LAT0, LON0 + 0.01)]
    stops = {1: (LAT0, LON0), 2: (LAT0 + 0.005, LON0 + 0.01)}
    _write_gtfs(tmp_path, shape_pts, stops, [1, 2])
    out = segment_shapes(tmp_path)
    assert out.empty


def test_long_segment_followed_by_short_one_gets_shape(tmp_path):
    # prosta trasa około 6 km, odcinek 1 -> 2 ma około 5 km, a 2 -> 3 około 300 m
    shape_pts = [(LAT0, LON0), (LAT0, LON0 + 0.084)]
    stops = {1: (LAT0, LON0), 2: (LAT0, LON0 + 0.07), 3: (LAT0, LON0 + 0.0742)}
    _write_gtfs(tmp_path, shape_pts, stops, [1, 2, 3])
    out = segment_shapes(tmp_path).set_index(["prev_stop_id", "stop_id"])
    assert out.loc[(1, 2), "route_dist_m"] == pytest.approx(5010, rel=0.01)
    assert out.loc[(2, 3), "route_dist_m"] == pytest.approx(300, rel=0.02)
