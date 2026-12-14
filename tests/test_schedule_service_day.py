from datetime import UTC, date, datetime

import duckdb
import pandas as pd

from delays.schedule import _create_schedule_table, _insert_schedule_sql


def _epoch(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp())


def _run(observed: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("LOAD icu;")
    stops = pd.DataFrame({"stop_id": [1, 2], "stop_lat": [50.0, 50.01], "stop_lon": [19.9, 19.9]})
    con.register("observed", observed)
    con.register("gtfs_stop_times", stop_times)
    con.register("gtfs_stops", stops)
    _create_schedule_table(con)
    dates = ", ".join(f"DATE '{d}'" for d in observed["date"].unique())
    con.execute(_insert_schedule_sql(dates, "Europe/Warsaw"))
    return con.execute("SELECT * FROM schedule ORDER BY date, trip_id, stop_sequence").df()


def _stop_times(trip_id: str, times: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trip_id": [trip_id] * len(times),
            "stop_id": list(range(1, len(times) + 1)),
            "stop_sequence": list(range(1, len(times) + 1)),
            "arrival_time": times,
        }
    )


def test_daytime_trip_uses_same_day():
    observed = pd.DataFrame(
        {"date": [date(2026, 11, 14)], "trip_id": ["V"], "t_mid": [_epoch("2026-11-14 07:01")]}
    )
    out = _run(observed, _stop_times("V", ["08:00:00", "08:02:00"]))
    assert out["sched_arrival_utc"].tolist() == [
        _epoch("2026-11-14 07:00"),
        _epoch("2026-11-14 07:02"),
    ]


def test_trip_after_midnight_split_over_two_dates_uses_previous_service_day():
    # kurs dnia 14.11 z godzinami 24:30 i 25:10, czyli 15.11 o 0:30 i 1:10 czasu polskiego
    observed = pd.DataFrame(
        {
            "date": [date(2026, 11, 14), date(2026, 11, 15)],
            "trip_id": ["T", "T"],
            "t_mid": [_epoch("2026-11-14 23:31"), _epoch("2026-11-15 00:05")],
        }
    )
    out = _run(observed, _stop_times("T", ["24:30:00", "25:10:00"]))
    expected = [_epoch("2026-11-14 23:30"), _epoch("2026-11-15 00:10")]
    for d in (date(2026, 11, 14), date(2026, 11, 15)):
        got = out[out["date"] == pd.Timestamp(d)]["sched_arrival_utc"].tolist()
        assert got == expected


def test_trip_listed_on_next_service_day_uses_next_day():
    # kurs dnia 15.11 o 0:20 czasu polskiego, a pozycje w partycji 14.11 (23:20 UTC)
    observed = pd.DataFrame(
        {"date": [date(2026, 11, 14)], "trip_id": ["U"], "t_mid": [_epoch("2026-11-14 23:21")]}
    )
    out = _run(observed, _stop_times("U", ["00:20:00", "00:25:00"]))
    assert out["sched_arrival_utc"].tolist() == [
        _epoch("2026-11-14 23:20"),
        _epoch("2026-11-14 23:25"),
    ]
