"""Testy liczenia opóźnień. Najbliższa pozycja wyznacza czas przejazdu."""

import pandas as pd

from delays.compute import compute_delays
from delays.io_duck import connect


def _write_clean(base):
    p = base / "vehicle_positions" / "date=2026-10-01" / "hour=07" / "feed=A"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            dict(
                vehicle_id="v1",
                trip_id="t1",
                route_id="139",
                latitude=50.0601,
                longitude=19.9401,
                bearing=0.0,
                speed=5.0,
                current_stop_sequence=1,
                current_status=1.0,
                stop_id="x",
                vehicle_timestamp=1010,
                observed_at=1010,
            ),
            dict(
                vehicle_id="v1",
                trip_id="t1",
                route_id="139",
                latitude=50.0699,
                longitude=19.9499,
                bearing=0.0,
                speed=5.0,
                current_stop_sequence=2,
                current_status=1.0,
                stop_id="x",
                vehicle_timestamp=1320,
                observed_at=1320,
            ),
        ]
    ).to_parquet(p / "p.parquet", index=False)


def _write_schedule(base):
    p = base / "schedule" / "date=2026-10-01"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            dict(
                trip_id="t1",
                stop_id=100,
                stop_sequence=1,
                stop_lat=50.060,
                stop_lon=19.940,
                sched_arrival_utc=1000,
            ),
            dict(
                trip_id="t1",
                stop_id=200,
                stop_sequence=2,
                stop_lat=50.070,
                stop_lon=19.950,
                sched_arrival_utc=1300,
            ),
        ]
    ).to_parquet(p / "s.parquet", index=False)


def test_compute_delays_uses_nearest_position(tmp_path):
    _write_clean(tmp_path / "clean")
    _write_schedule(tmp_path / "schedule")

    con = connect(threads=2)
    n = compute_delays(con, tmp_path / "clean", tmp_path / "schedule", tmp_path / "out")
    assert n == 2

    glob = str((tmp_path / "out" / "delays" / "**" / "*.parquet").as_posix())
    rows = con.execute(
        f"SELECT stop_id, delay_s FROM read_parquet('{glob}', hive_partitioning = true) "
        f"ORDER BY stop_id"
    ).fetchall()
    # przystanek 100: 1010-1000=+10; przystanek 200: 1320-1300=+20
    assert rows == [(100, 10), (200, 20)]
