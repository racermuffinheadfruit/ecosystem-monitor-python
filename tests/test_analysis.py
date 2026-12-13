from datetime import datetime, timezone
from pathlib import Path

import pytest

from ecosystem.analysis import (
    Reading,
    default_limits,
    detect_events,
    parse_sensors,
    select_readings,
    summarize,
    validate_limits,
)

HEADER = "timestamp,station,pm25,water_ph,temperature\n"


def reading(day, station="A", pm25=10):
    return Reading(datetime(2026, 1, day, tzinfo=timezone.utc), station, pm25, 7, 20)


def test_csv_quotes_bom_and_sorting():
    rows = parse_sensors(
        "\ufeff"
        + HEADER
        + '2026-01-02T00:00:00Z,"Лес, север",10,7,20\n2026-01-01T00:00:00Z,B,12,7.2,21'
    )
    assert rows[0].station == "B"
    assert rows[1].station == "Лес, север"


def test_semicolon_separator():
    rows = parse_sensors((HEADER + "2026-01-01T00:00:00Z,A,10,7,20").replace(",", ";"))
    assert rows[0].water_ph == 7


@pytest.mark.parametrize(
    "body",
    [
        "2026-01-01T00:00:00Z,A,,7,20",
        "2026-02-30T00:00:00Z,A,10,7,20",
        "2026-01-01,A,10,7,20",
        "2026-01-01T00:00:00Z,A,-1,7,20",
        "2026-01-01T00:00:00Z,A,10,15,20",
        "2026-01-01T00:00:00Z,,10,7,20",
        "2026-01-01T00:00:00Z,A,inf,7,20",
        "2026-01-01T00:00:00Z,A,10,7,20,extra",
        "2026-01-01T00:00:00Z,A,10,7",
    ],
)
def test_invalid_measurements_rejected(body):
    with pytest.raises(ValueError):
        parse_sensors(HEADER + body)


def test_duplicates_across_timezones():
    with pytest.raises(ValueError, match="повтор"):
        parse_sensors(
            HEADER
            + "2026-01-01T00:00:00Z,A,10,7,20\n2026-01-01T03:00:00+03:00,A,10,7,20"
        )


def test_invalid_headers_and_empty_files():
    for data in ["", "station,temperature\nA,20", HEADER.replace("pm25", "station")]:
        with pytest.raises(ValueError):
            parse_sensors(data)


def test_anomaly_uses_only_previous_values_and_same_station():
    rows = [reading(day) for day in range(1, 8)]
    rows += [reading(day, "B", 100) for day in range(1, 8)]
    rows.append(reading(8, "A", 30))
    events = [
        event for event in detect_events(rows, default_limits()) if event.station == "A"
    ]
    assert len(events) == 1
    assert events[0].value == 30
    assert events[0].level == "warning"


def test_limits_trigger_immediately_and_equality_is_allowed():
    assert not detect_events([reading(1, pm25=35)], default_limits())
    assert detect_events([reading(1, pm25=36)], default_limits())[0].level == "critical"


def test_trend_uses_actual_time_intervals():
    result = summarize(
        [reading(1, pm25=10), reading(2, pm25=12), reading(5, pm25=18)], "pm25"
    )
    assert result["slope_per_day"] == 2
    assert summarize([reading(1)], "pm25")["slope_per_day"] is None
    assert summarize([], "pm25") is None


def test_period_uses_latest_value_of_selected_station():
    selected = select_readings([reading(1), reading(10), reading(15, "B")], "A", 7)
    assert len(selected) == 1
    assert selected[0].timestamp == reading(10).timestamp


def test_invalid_limits():
    for lower, upper in [(10, 5), (5, 5), (-1, 35), (0, float("nan"))]:
        with pytest.raises(ValueError):
            validate_limits("pm25", lower, upper)


def test_demo_scenarios():
    rows = parse_sensors(
        (Path(__file__).resolve().parents[1] / "data" / "demo-sensors.csv").read_bytes()
    )
    assert len(rows) == 90
    assert len({row.station for row in rows}) == 3
    events = detect_events(rows, default_limits())
    assert any(
        event.station == "Речной берег"
        and event.metric == "water_ph"
        and event.level == "critical"
        for event in events
    )
    assert any(
        event.station == "Городская окраина"
        and event.metric == "pm25"
        and event.level == "critical"
        for event in events
    )
    assert any(
        event.station == "Лесной участок"
        and event.metric == "temperature"
        and event.level == "warning"
        for event in events
    )
