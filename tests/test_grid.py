"""Testy agregacji do siatki H3. Filtr wiarygodności i grupowanie po komórkach."""

import pandas as pd

from delays.grid import aggregate_to_grid
from delays.io_duck import connect


def _write_delays(base):
    p = base / "delays" / "date=2026-10-01"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            dict(
                trip_id="t1",
                stop_id=100,
                stop_sequence=1,
                stop_lat=50.0614,
                stop_lon=19.9383,
                sched_arrival_utc=0,
                actual_utc=60,
                min_dist_m=20.0,
                delay_s=60,
            ),
            dict(
                trip_id="t1",
                stop_id=100,
                stop_sequence=1,
                stop_lat=50.0614,
                stop_lon=19.9383,
                sched_arrival_utc=0,
                actual_utc=120,
                min_dist_m=30.0,
                delay_s=120,
            ),
            dict(
                trip_id="t1",
                stop_id=100,
                stop_sequence=1,
                stop_lat=50.0614,
                stop_lon=19.9383,
                sched_arrival_utc=0,
                actual_utc=99999,
                min_dist_m=9000.0,
                delay_s=99999,
            ),
        ]
    ).to_parquet(p / "p.parquet", index=False)


def test_aggregate_to_grid_filters_and_groups(tmp_path):
    _write_delays(tmp_path / "delays")
    con = connect(threads=2)
    grid = aggregate_to_grid(con, tmp_path / "delays", resolution=9)

    assert len(grid) == 1
    row = grid.iloc[0]
    assert row["n_obs"] == 2
    assert row["median_delay_s"] == 90.0


def _write_delays_with_increment(base):
    p = base / "delays" / "date=2026-10-01"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            dict(
                trip_id="t1",
                stop_id=100,
                stop_sequence=1,
                stop_lat=50.0614,
                stop_lon=19.9383,
                sched_arrival_utc=0,
                actual_utc=0,
                min_dist_m=20.0,
                delay_s=0,
                delay_increment_s=None,
                prev_min_dist_m=None,
            ),
            dict(
                trip_id="t1",
                stop_id=100,
                stop_sequence=2,
                stop_lat=50.0614,
                stop_lon=19.9383,
                sched_arrival_utc=0,
                actual_utc=0,
                min_dist_m=20.0,
                delay_s=60,
                delay_increment_s=60,
                prev_min_dist_m=20.0,
            ),
            dict(
                trip_id="t1",
                stop_id=100,
                stop_sequence=3,
                stop_lat=50.0614,
                stop_lon=19.9383,
                sched_arrival_utc=0,
                actual_utc=0,
                min_dist_m=9000.0,
                delay_s=90,
                delay_increment_s=30,
                prev_min_dist_m=20.0,
            ),
        ]
    ).to_parquet(p / "p.parquet", index=False)


def test_aggregate_increment_requires_both_stops_close(tmp_path):
    _write_delays_with_increment(tmp_path / "delays")
    con = connect(threads=2)
    grid = aggregate_to_grid(con, tmp_path / "delays", value_col="delay_increment_s", resolution=9)
    row = grid.iloc[0]
    # seq2 ma ważny przyrost (60); seq3 odpada, bo własny min_dist=9000
    assert row["n_obs"] == 1
    assert row["median_delay_increment_s"] == 60.0
