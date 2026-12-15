"""Testy tabeli odcinków."""

import zipfile

import pandas as pd
import pytest

from delays.io_duck import connect
from delays.segments import build_hourly, build_segments, load_stop_names

TUE_0630_UTC = 1794292200  # wtorek 10.11.2026, 7:30 czasu polskiego


def _trip(trip_id, start_utc, increments, seqs=None, dists=None):
    """Kurs z przystankami co 120 s rozkładowo i podanymi przyrostami opóźnienia."""
    k = len(increments)
    seqs = seqs or list(range(1, k + 1))
    dists = dists or [10.0] * k
    rows, delay = [], 0
    for i in range(k):
        delay += increments[i]
        rows.append(
            dict(
                trip_id=trip_id,
                stop_id=seqs[i],
                stop_sequence=seqs[i],
                stop_lat=50.0 + 0.003 * seqs[i],
                stop_lon=19.9,
                actual_utc=start_utc + 120 * i + delay,
                min_dist_m=dists[i],
                delay_s=delay,
                delay_increment_s=None if i == 0 else increments[i],
                prev_min_dist_m=None if i == 0 else dists[i - 1],
                stop_order=i + 1,
                trip_n_stops=k,
            )
        )
    return rows


def _write_delays(base, day, rows):
    p = base / "delays" / f"date={day}"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(p / f"{len(list(p.iterdir()))}.parquet", index=False)


def _write_static(static, names=None):
    static.mkdir(parents=True, exist_ok=True)
    names = names or {i: f"S{i}" for i in range(1, 6)}
    stops = pd.DataFrame({"stop_id": list(names), "stop_name": list(names.values())})
    with zipfile.ZipFile(static / "GTFS_KRK_A_abc.zip", "w") as z:
        z.writestr("stops.txt", stops.to_csv(index=False))


def _build(tmp_path):
    _write_static(tmp_path / "static")
    con = connect(threads=2)
    out = tmp_path / "segments.parquet"
    build_segments(con, tmp_path / "delays_root", tmp_path / "static", out)
    return con.execute(f"SELECT * FROM read_parquet('{out.as_posix()}')").df()


def test_segments_skip_terminals_and_non_adjacent_stops(tmp_path):
    root = tmp_path / "delays_root"
    _write_delays(root, "2026-11-10", _trip("a", TUE_0630_UTC, [0, 5, 10, 20, 40]))
    # w kursie b brakuje przystanku 3, więc odcinek 2 -> 4 nie jest sąsiedni
    _write_delays(root, "2026-11-10", _trip("b", TUE_0630_UTC, [0, 5, 10, 20], seqs=[1, 2, 4, 5]))
    out = _build(tmp_path)
    pairs = set(zip(out["prev_stop_id"], out["stop_id"], strict=False))
    # odcinek 1 -> 2 to wyjazd z pętli, 4 -> 5 kończy kurs, 2 -> 4 nie jest sąsiedni
    assert pairs == {(2, 3), (3, 4)}
    row = out[(out["period"] == "all") & (out["stop_id"] == 3)].iloc[0]
    assert row["prev_stop_name"] == "S2"
    assert row["stop_name"] == "S3"
    assert row["median_s"] == 10


def test_segments_require_both_stops_close(tmp_path):
    root = tmp_path / "delays_root"
    dists = [10.0, 10.0, 300.0, 10.0, 10.0]
    _write_delays(root, "2026-11-10", _trip("a", TUE_0630_UTC, [0, 5, 10, 20, 40], dists=dists))
    out = _build(tmp_path)
    # przystanek 3 jest za daleko, więc odpadają odcinki 2 -> 3 i 3 -> 4
    assert out.empty


@pytest.mark.parametrize(
    ("day", "offset_h", "period"),
    [
        ("2026-11-10", 0, "am_peak"),
        ("2026-11-10", 4, "midday"),
        ("2026-11-10", 7, "pm_peak"),
        ("2026-11-10", 12, "evening"),
        ("2026-11-10", 15, "night"),
        ("2026-11-10", -3, "night"),
        ("2026-11-14", 0, "weekend"),
        ("2026-11-11", 0, "weekend"),
    ],
)
def test_segments_assign_local_time_periods(tmp_path, day, offset_h, period):
    start = TUE_0630_UTC + (pd.Timestamp(day) - pd.Timestamp("2026-11-10")).days * 86400
    start += offset_h * 3600
    _write_delays(tmp_path / "delays_root", day, _trip("a", start, [0, 5, 10, 20, 40]))
    out = _build(tmp_path)
    assert set(out["period"]) == {"all", period}


def test_segments_median_confidence_interval(tmp_path):
    rows = []
    for i in range(1, 101):
        rows += _trip(f"t{i}", TUE_0630_UTC + 60 * i, [0, 0, i, 0, 0])
    _write_delays(tmp_path / "delays_root", "2026-11-10", rows)
    out = _build(tmp_path)
    row = out[(out["period"] == "all") & (out["stop_id"] == 3)].iloc[0]
    assert row["n"] == 100
    assert row["median_s"] == 50.5
    # rangi 40 i 61 z wzoru n/2 -+ 0,98 * sqrt(n)
    assert row["ci_low"] == 40
    assert row["ci_high"] == 61
    assert row["ci_low_bonf"] < row["ci_low"]


def test_load_stop_names_rejects_conflicting_names(tmp_path):
    static = tmp_path / "static"
    _write_static(static, {1: "A"})
    stops = pd.DataFrame({"stop_id": [1], "stop_name": ["B"]})
    with zipfile.ZipFile(static / "GTFS_KRK_A_def.zip", "w") as z:
        z.writestr("stops.txt", stops.to_csv(index=False))
    with pytest.raises(ValueError):
        load_stop_names(static)


def test_segments_count_days_by_local_date(tmp_path):
    root = tmp_path / "delays_root"
    # sobota 14.11 o 0:30 czasu polskiego leży w partycji z datą UTC 13.11
    sat_0030_local = TUE_0630_UTC + 3 * 86400 + 17 * 3600
    sat_1100_local = TUE_0630_UTC + 4 * 86400 + 3 * 3600 + 30 * 60
    _write_delays(root, "2026-11-13", _trip("a", sat_0030_local, [0, 5, 10, 20, 40]))
    _write_delays(root, "2026-11-14", _trip("b", sat_1100_local, [0, 5, 10, 20, 40]))
    out = _build(tmp_path)
    row = out[(out["period"] == "weekend") & (out["stop_id"] == 3)].iloc[0]
    assert row["n"] == 2
    assert row["days"] == 1


def test_segments_speed_uses_route_length_when_shapes_given(tmp_path):
    _write_delays(tmp_path / "delays_root", "2026-11-10", _trip("a", TUE_0630_UTC, [0, 0, 0, 0, 0]))
    _write_static(tmp_path / "static")
    shapes = tmp_path / "shapes.parquet"
    pd.DataFrame({"prev_stop_id": [2], "stop_id": [3], "route_dist_m": [1000.0]}).to_parquet(
        shapes, index=False
    )
    con = connect(threads=2)
    out_path = tmp_path / "segments.parquet"
    build_segments(con, tmp_path / "delays_root", tmp_path / "static", out_path, shapes_path=shapes)
    out = con.execute(f"SELECT * FROM read_parquet('{out_path.as_posix()}')").df()
    out = out[out["period"] == "all"].set_index("stop_id")
    # odcinek 2 -> 3 ma długość po trasie 1000 m i czas 120 s, czyli 30 km/h
    assert out.loc[3, "route_dist_m"] == 1000
    assert out.loc[3, "actual_kmh"] == 30.0
    # odcinek 3 -> 4 nie ma kształtu, więc prędkość liczona jest w linii prostej
    assert pd.isna(out.loc[4, "route_dist_m"])
    assert out.loc[4, "actual_kmh"] == pytest.approx(3.6 * out.loc[4, "dist_m"] / 120, abs=0.1)


def test_hourly_profile_splits_hours_and_day_types(tmp_path):
    root = tmp_path / "delays_root"
    # wtorek 7:30 i 15:30 czasu polskiego oraz sobota 7:30
    _write_delays(root, "2026-11-10", _trip("a", TUE_0630_UTC, [0, 0, 10, 0, 0]))
    _write_delays(root, "2026-11-10", _trip("b", TUE_0630_UTC + 8 * 3600, [0, 0, 60, 0, 0]))
    _write_delays(root, "2026-11-14", _trip("c", TUE_0630_UTC + 4 * 86400, [0, 0, 30, 0, 0]))
    con = connect(threads=2)
    out_path = tmp_path / "hourly.parquet"
    build_hourly(con, root, out_path)
    out = con.execute(f"SELECT * FROM read_parquet('{out_path.as_posix()}')").df()

    seg = out[(out["prev_stop_id"] == 2) & (out["stop_id"] == 3)]
    got = {(r.day_type, r.hour): r.median_s for r in seg.itertuples()}
    assert got == {("weekday", 7): 10, ("weekday", 15): 60, ("weekend", 7): 30}

    network = out[out["prev_stop_id"].isna()]
    assert set(zip(network["day_type"], network["hour"], strict=False)) == {
        ("weekday", 7),
        ("weekday", 15),
        ("weekend", 7),
    }
    # w sieci są dwa odcinki (2 -> 3 i 3 -> 4) w każdej godzinie
    assert network["n"].tolist() == [2, 2, 2]
