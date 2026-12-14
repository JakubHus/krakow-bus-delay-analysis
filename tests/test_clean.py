"""Testy czyszczenia: kształt regionu i usuwanie nierealnych przemiesczeń."""

import pandas as pd

from delays.clean import clean_vehicle_positions
from delays.io_duck import connect, open_dataset


def _r(vid, ts, lat, lon):
    return dict(
        vehicle_id=vid,
        trip_id="t1",
        route_id="139",
        latitude=lat,
        longitude=lon,
        bearing=0.0,
        speed=5.0,
        current_stop_sequence=3,
        current_status=1.0,
        stop_id="s1",
        vehicle_timestamp=ts,
        observed_at=ts,
    )


def test_drops_teleports_and_out_of_region_points(tmp_path):
    part = tmp_path / "compacted" / "vehicle_positions" / "date=2026-09-01"
    part.mkdir(parents=True)
    rows = [
        _r("v1", 1000, 50.060, 19.940),
        _r("v1", 1020, 50.061, 19.941),
        _r("v1", 1040, 50.200, 20.300),
        _r("v1", 1060, 50.062, 19.942),
        _r("v1", 1080, 60.000, 19.900),
    ]
    pd.DataFrame(rows).to_parquet(part / "part.parquet", index=False)

    con = connect(threads=2)
    n = clean_vehicle_positions(con, tmp_path / "compacted", tmp_path / "clean")
    assert n == 3

    open_dataset(con, tmp_path / "clean", "vehicle_positions", view="c")
    ts = [
        r[0]
        for r in con.execute(
            "SELECT vehicle_timestamp FROM c ORDER BY vehicle_timestamp"
        ).fetchall()
    ]
    assert ts == [1000, 1020, 1060]  # teleport i punkt poza regionem wycięte, reszta została
