"""Testy sprowadzania opóźnienia do przedziału jednej doby."""

import pandas as pd
import pytest

from delays.compute import compute_delays
from delays.io_duck import connect

T0 = 1790834400  # 1.10.2026 6:00 UTC


def _write_positions(base, times):
    p = base / "vehicle_positions" / "date=2026-10-01" / "hour=06" / "feed=A"
    p.mkdir(parents=True, exist_ok=True)
    rows = [
        dict(
            vehicle_id="v1",
            trip_id="t1",
            route_id="139",
            latitude=50.0 + 0.01 * i,
            longitude=19.9,
            bearing=0.0,
            speed=5.0,
            current_stop_sequence=i + 1,
            current_status=1.0,
            stop_id="x",
            vehicle_timestamp=ts,
            observed_at=ts,
        )
        for i, ts in enumerate(times)
    ]
    pd.DataFrame(rows).to_parquet(p / "p.parquet", index=False)


def _write_schedule(base, sched_times):
    p = base / "schedule" / "date=2026-10-01"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "trip_id": ["t1"] * len(sched_times),
            "stop_id": list(range(1, len(sched_times) + 1)),
            "stop_sequence": list(range(1, len(sched_times) + 1)),
            "stop_lat": [50.0 + 0.01 * i for i in range(len(sched_times))],
            "stop_lon": [19.9] * len(sched_times),
            "sched_arrival_utc": sched_times,
        }
    ).to_parquet(p / "s.parquet", index=False)


def _delays(tmp_path, actual, sched):
    _write_positions(tmp_path / "clean", actual)
    _write_schedule(tmp_path / "sched", sched)
    con = connect(threads=2)
    compute_delays(con, tmp_path / "clean", tmp_path / "sched", tmp_path / "out")
    glob = (tmp_path / "out" / "delays" / "**" / "*.parquet").as_posix()
    return con.execute(
        f"SELECT stop_sequence, delay_s, delay_increment_s, day_shift, sched_arrival_utc "
        f"FROM read_parquet('{glob}', hive_partitioning = true) ORDER BY stop_sequence"
    ).df()


@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_delay_is_brought_within_one_day(tmp_path, shift):
    actual = [T0 + 30, T0 + 150, T0 + 300]
    sched = [T0 + shift * 86400, T0 + 120 + shift * 86400, T0 + 240 + shift * 86400]
    out = _delays(tmp_path, actual, sched)
    assert out["delay_s"].tolist() == [30, 30, 60]
    assert out["delay_increment_s"].tolist()[1:] == [0, 30]
    assert out["day_shift"].tolist() == [-shift] * 3
    assert out["sched_arrival_utc"].tolist() == [T0, T0 + 120, T0 + 240]
