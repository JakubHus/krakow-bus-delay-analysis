"""Testy scalania plików, filtr feedu i deduplikacja archiwów."""

import pandas as pd

from delays.compact import compact_vehicle_positions
from delays.io_duck import connect, open_dataset


def _row(vid, ts, lat, lon, obs, feed):
    return dict(
        observed_at=obs,
        header_ts=1,
        feed=feed,
        trip_id="t1",
        route_id="139",
        direction_id=None,
        latitude=lat,
        longitude=lon,
        bearing=0.0,
        speed=5.0,
        current_stop_sequence=3,
        current_status=1.0,
        stop_id="s1",
        vehicle_timestamp=ts,
        vehicle_id=vid,
        vehicle_label="RA",
        occupancy_status=None,
    )


def _part(base, date, feed, rows, fname):
    p = base / "vehicle_positions" / f"date={date}" / "hour=07" / f"feed={feed}"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(p / fname, index=False)


def test_scalanie_filtruje_feed_i_deduplikuje(tmp_path):
    raw = tmp_path / "raw"
    _part(
        raw,
        "2026-09-01",
        "A",
        [_row("v1", 1000, 50.06, 19.94, 500, "A"), _row("v1", 1015, 50.07, 19.95, 515, "A")],
        "a1.parquet",
    )
    _part(raw, "2026-09-01", "T", [_row("tram", 1000, 50.0, 19.9, 500, "T")], "a1.parquet")
    _part(raw, "2026-09-01", "A", [_row("v1", 1000, 50.06, 19.94, 999, "A")], "a2.parquet")
    _part(raw, "2026-09-02", "A", [_row("v2", 2000, 50.10, 19.90, 700, "A")], "a2.parquet")

    con = connect(threads=2)
    n = compact_vehicle_positions(con, raw, tmp_path / "out", feed="A")

    assert n == 3

    open_dataset(con, tmp_path / "out", "vehicle_positions", view="vp")
    dni = {r[0].isoformat() for r in con.execute("SELECT DISTINCT date FROM vp").fetchall()}
    assert dni == {"2026-09-01", "2026-09-02"}
