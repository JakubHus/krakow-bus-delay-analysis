"""Testy Gi* dla odcinków."""

import numpy as np
import pandas as pd
import pytest

from delays.gi_stat import (
    M_PER_DEG_LAT,
    M_PER_DEG_LON,
    bh_adjust,
    gi_stat_by_period,
    local_gi_stat,
    segment_midpoints,
)


def _grid(values: np.ndarray, step_m: float = 300) -> pd.DataFrame:
    k = values.shape[0]
    xs, ys = np.meshgrid(np.arange(k) * step_m, np.arange(k) * step_m)
    return pd.DataFrame({"x_m": xs.ravel(), "y_m": ys.ravel(), "median_s": values.ravel()})


def test_bh_adjust_matches_hand_calculation():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(bh_adjust(p), [0.04, 0.16 / 3, 0.16 / 3, 0.2])


def test_gi_stat_finds_cluster_of_high_values_and_skips_islands():
    values = np.full((10, 10), 5.0)
    values[0:3, 0:3] = 100.0
    pts = _grid(values)
    # punkt daleko od reszty nie ma sąsiadów
    pts = pd.concat([pts, pd.DataFrame({"x_m": [50000], "y_m": [50000], "median_s": [5.0]})])
    out = local_gi_stat(pts, threshold_m=450, permutations=99)
    assert len(out) == 100
    corner = out[(out["x_m"] <= 600) & (out["y_m"] <= 600)]
    far = out[(out["x_m"] >= 1800) & (out["y_m"] >= 1800)]
    assert (corner["cluster"] == "hot").all()
    assert (far["cluster"] != "hot").all()
    assert out["n_neighbors"].max() == 8


def test_gi_stat_rejects_non_positive_mean():
    pts = _grid(np.full((4, 4), -1.0))
    with pytest.raises(ValueError):
        local_gi_stat(pts, threshold_m=450, permutations=0)


def test_midpoint_follows_route_shape():
    # odcinek w kształcie litery L, środek trasy leży na rogu, a nie na skosie
    seg = pd.DataFrame(
        {
            "prev_stop_id": [1],
            "stop_id": [2],
            "prev_lat": [50.0],
            "prev_lon": [19.9],
            "stop_lat": [50.01],
            "stop_lon": [19.9 + 0.01 * M_PER_DEG_LAT / M_PER_DEG_LON],
        }
    )
    corner_lon = seg["stop_lon"].iloc[0]
    shapes = pd.DataFrame(
        {
            "prev_stop_id": [1],
            "stop_id": [2],
            "path_lat": [[50.0, 50.0, 50.01]],
            "path_lon": [[19.9, corner_lon, corner_lon]],
        }
    )
    out = segment_midpoints(seg, shapes)
    assert out.loc[0, "x_m"] == pytest.approx(corner_lon * M_PER_DEG_LON, abs=1)
    assert out.loc[0, "y_m"] == pytest.approx(50.0 * M_PER_DEG_LAT, abs=1)


def test_gi_stat_by_period_returns_both_variants_and_radii():
    values = np.full((6, 6), 5.0)
    values[0:2, 0:2] = 100.0
    grid = _grid(values)
    seg = pd.DataFrame(
        {
            "prev_stop_id": range(len(grid)),
            "stop_id": range(1000, 1000 + len(grid)),
            "period": "pm_peak",
            "n": 200,
            "median_s": grid["median_s"],
            "prev_lat": grid["y_m"] / M_PER_DEG_LAT,
            "stop_lat": grid["y_m"] / M_PER_DEG_LAT,
            "prev_lon": grid["x_m"] / M_PER_DEG_LON,
            "stop_lon": grid["x_m"] / M_PER_DEG_LON,
        }
    )
    res, summary = gi_stat_by_period(seg, None, thresholds=(450, 700), permutations=0)
    assert set(zip(summary["variant"], summary["threshold_m"], strict=False)) == {
        ("seconds", 450),
        ("seconds", 700),
        ("ranks", 450),
        ("ranks", 700),
    }
    assert len(res) == 4 * len(seg)
