"""Testy agregacji do siatki H3. Filtr wiarygodności i grupowanie po komórkach."""

import pandas as pd

from delays.grid import aggregate_to_grid
from delays.io_duck import connect


def _row(**kw):
    row = dict(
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
        stop_order=2,
        trip_n_stops=10,
    )
    row.update(kw)
    return row


def _write(base, rows):
    p = base / "delays" / "date=2026-10-01"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(p / "p.parquet", index=False)


def test_aggregate_to_grid_filters_and_groups(tmp_path):
    _write(
        tmp_path / "delays",
        [
            _row(delay_s=60),
            _row(delay_s=120, min_dist_m=30.0),
            _row(delay_s=99999, min_dist_m=9000.0),
            _row(delay_s=5000, stop_order=1),  # pierwszy przystanek kursu
            _row(delay_s=7000, stop_order=10),  # ostatni przystanek kursu
        ],
    )
    con = connect(threads=2)
    grid = aggregate_to_grid(con, tmp_path / "delays", resolution=9)

    assert len(grid) == 1
    row = grid.iloc[0]
    assert row["n_obs"] == 2
    assert row["median_delay_s"] == 90.0


def test_aggregate_increment_requires_both_stops_close(tmp_path):
    _write(
        tmp_path / "delays",
        [
            _row(stop_order=1),
            _row(stop_order=2, delay_s=500, delay_increment_s=500, prev_min_dist_m=20.0),
            _row(stop_order=3, delay_s=560, delay_increment_s=60, prev_min_dist_m=20.0),
            _row(
                stop_order=4,
                min_dist_m=9000.0,
                delay_s=590,
                delay_increment_s=30,
                prev_min_dist_m=20.0,
            ),
            _row(stop_order=10, delay_s=700, delay_increment_s=140, prev_min_dist_m=20.0),
        ],
    )
    con = connect(threads=2)
    grid = aggregate_to_grid(con, tmp_path / "delays", value_col="delay_increment_s", resolution=9)
    row = grid.iloc[0]
    # order 2 odpada jako przystanek po pętli, order 4 przez własny min_dist = 9000,
    # order 10 jako ostatni przystanek kursu
    assert row["n_obs"] == 1
    assert row["median_delay_increment_s"] == 60.0


def test_aggregate_keeps_terminal_stops_when_asked(tmp_path):
    _write(
        tmp_path / "delays",
        [_row(delay_s=100, stop_order=1), _row(delay_s=300), _row(delay_s=500, stop_order=10)],
    )
    con = connect(threads=2)
    grid = aggregate_to_grid(con, tmp_path / "delays", resolution=9, skip_terminals=False)
    assert grid.iloc[0]["n_obs"] == 3
