"""Testy budowania rozkładu. Dobór wersji po dacie i czas przyjazdu w UTC."""

import zipfile

import pandas as pd

from delays.io_duck import connect
from delays.schedule import build_schedule


def _write_clean(base, date, trip_id):
    p = base / "vehicle_positions" / f"date={date}" / "hour=07" / "feed=A"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            dict(
                vehicle_id="v1",
                trip_id=trip_id,
                route_id="139",
                latitude=50.06,
                longitude=19.94,
                bearing=0.0,
                speed=5.0,
                current_stop_sequence=1,
                current_status=1.0,
                stop_id="x",
                vehicle_timestamp=1790834400,
                observed_at=1790834400,
            )
        ]
    ).to_parquet(p / "p.parquet", index=False)


def _write_static(static):
    static.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            dict(
                first_seen_utc="2026-09-28T23:00:00+00:00",
                feed="A",
                hash="abc",
                filename="GTFS_KRK_A_abc.zip",
                size_bytes=1,
            )
        ]
    ).to_csv(static / "versions.csv", index=False)
    stops = pd.DataFrame(
        [
            dict(stop_id=100, stop_lat=50.061, stop_lon=19.941),
            dict(stop_id=200, stop_lat=50.071, stop_lon=19.951),
        ]
    )
    stop_times = pd.DataFrame(
        [
            dict(trip_id="t1", stop_id=100, stop_sequence=1, arrival_time="08:00:00"),
            dict(trip_id="t1", stop_id=200, stop_sequence=2, arrival_time="08:05:00"),
        ]
    )
    with zipfile.ZipFile(static / "GTFS_KRK_A_abc.zip", "w") as z:
        z.writestr("stops.txt", stops.to_csv(index=False))
        z.writestr("stop_times.txt", stop_times.to_csv(index=False))


def test_build_schedule_computes_utc_arrival_times(tmp_path):
    _write_clean(tmp_path / "clean", "2026-10-01", "t1")
    _write_static(tmp_path / "static")

    con = connect(threads=2)
    n = build_schedule(con, tmp_path / "clean", tmp_path / "static", tmp_path / "out")
    assert n == 2

    glob = str((tmp_path / "out" / "schedule" / "**" / "*.parquet").as_posix())
    rows = con.execute(
        f"SELECT stop_sequence, sched_arrival_utc "
        f"FROM read_parquet('{glob}', hive_partitioning = true) "
        f"ORDER BY stop_sequence"
    ).fetchall()
    assert rows == [(1, 1790834400), (2, 1790834700)]


def test_build_schedule_ignores_stale_gps_timestamp(tmp_path):
    p = tmp_path / "clean" / "vehicle_positions" / "date=2026-10-01" / "hour=06" / "feed=A"
    p.mkdir(parents=True)
    # pierwszy odczyt ma zawieszony czas sprzed doby, pozostałe są poprawne
    timestamps = [1790834400 - 86400, 1790834400, 1790834460, 1790834520]
    pd.DataFrame(
        [
            dict(
                vehicle_id="v1",
                trip_id="t1",
                route_id="139",
                latitude=50.06,
                longitude=19.94,
                bearing=0.0,
                speed=5.0,
                current_stop_sequence=1,
                current_status=1.0,
                stop_id="x",
                vehicle_timestamp=ts,
                observed_at=ts,
            )
            for ts in timestamps
        ]
    ).to_parquet(p / "p.parquet", index=False)
    _write_static(tmp_path / "static")

    con = connect(threads=2)
    build_schedule(con, tmp_path / "clean", tmp_path / "static", tmp_path / "out")

    glob = str((tmp_path / "out" / "schedule" / "**" / "*.parquet").as_posix())
    rows = con.execute(
        f"SELECT stop_sequence, sched_arrival_utc "
        f"FROM read_parquet('{glob}', hive_partitioning = true) "
        f"ORDER BY stop_sequence"
    ).fetchall()
    assert rows == [(1, 1790834400), (2, 1790834700)]
