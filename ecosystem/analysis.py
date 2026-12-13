"""Проверка CSV и расчёты без зависимости от интерфейса."""

from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from statistics import median


@dataclass(frozen=True)
class Metric:
    label: str
    unit: str
    minimum: float
    maximum: float
    lower: float
    upper: float
    noise: float


METRICS = {
    "pm25": Metric("PM2.5 — воздух", "мкг/м³", 0, 2000, 0, 35, 2),
    "water_ph": Metric("pH — вода", "pH", 0, 14, 6.5, 8.5, 0.1),
    "temperature": Metric("Температура воздуха", "°C", -90, 70, -10, 35, 1),
}
REQUIRED = ("timestamp", "station", *METRICS)
ISO_DATE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})"
)
DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")


@dataclass(frozen=True)
class Reading:
    timestamp: datetime
    station: str
    pm25: float
    water_ph: float
    temperature: float


@dataclass(frozen=True)
class Event:
    timestamp: datetime
    station: str
    metric: str
    value: float
    level: str
    reasons: tuple[str, ...]


def default_limits() -> dict[str, dict[str, float]]:
    return {
        key: {"lower": metric.lower, "upper": metric.upper}
        for key, metric in METRICS.items()
    }


def parse_sensors(content: bytes | str) -> list[Reading]:
    """Отклоняю ошибочный файл целиком, не превращая пропуски в нули."""
    if isinstance(content, bytes):
        if len(content) > 5 * 1024 * 1024:
            raise ValueError("CSV должен быть не больше 5 МБ.")
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("Сохраните CSV в кодировке UTF-8.") from error
    else:
        text = content.lstrip("\ufeff")
    if not text.strip():
        raise ValueError("Файл CSV пуст.")
    # Разделитель определяется по заголовку, а не по произвольному фрагменту данных.
    first_line = text.splitlines()[0]
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(
        io.StringIO(text, newline=""), delimiter=delimiter, strict=True
    )
    fields = [name.strip() for name in (reader.fieldnames or [])]
    if len(set(fields)) != len(fields):
        raise ValueError("Заголовок содержит повторяющиеся столбцы.")
    if any(key not in fields for key in REQUIRED):
        raise ValueError(f"Нужны столбцы: {', '.join(REQUIRED)}")
    reader.fieldnames = fields
    result: list[Reading] = []
    seen = set()
    try:
        for raw in reader:
            if not any(value for value in raw.values()):
                continue
            line = reader.line_num

            def fail(reason: str) -> None:
                raise ValueError(f"Строка {line}: {reason}")

            if None in raw or any(raw.get(key) is None for key in REQUIRED):
                fail("число полей не совпадает с заголовком")
            timestamp_text = raw["timestamp"].strip()
            if not ISO_DATE.fullmatch(timestamp_text):
                fail("нужна дата ISO 8601 с часовым поясом")
            try:
                timestamp = datetime.fromisoformat(timestamp_text).astimezone(
                    timezone.utc
                )
            except ValueError:
                fail("несуществующая дата или время")
            station = raw["station"].strip()
            if not station or len(station) > 80:
                fail("название участка должно содержать 1–80 символов")
            key = (station, timestamp)
            if key in seen:
                fail("повтор участка и времени")
            seen.add(key)
            values = {}
            for name, config in METRICS.items():
                source = raw[name].strip()
                if not DECIMAL.fullmatch(source):
                    fail(f"неверное число в {name}")
                value = float(source)
                if (
                    not math.isfinite(value)
                    or not config.minimum <= value <= config.maximum
                ):
                    fail(f"{name} вне диапазона {config.minimum}…{config.maximum}")
                values[name] = value
            result.append(Reading(timestamp, station, **values))
            if len(result) > 20_000:
                raise ValueError("В CSV должно быть не больше 20 000 измерений.")
    except csv.Error as error:
        raise ValueError(
            f"Ошибка CSV около строки {reader.line_num}: {error}"
        ) from error
    if not result:
        raise ValueError("В CSV нет измерений.")
    return sorted(result, key=lambda row: (row.timestamp, row.station))


def validate_limits(metric: str, lower: float, upper: float) -> None:
    config = METRICS[metric]
    if not (
        math.isfinite(lower)
        and math.isfinite(upper)
        and config.minimum <= lower < upper <= config.maximum
    ):
        raise ValueError(
            f"Задайте границы внутри {config.minimum}…{config.maximum}; нижняя должна быть меньше верхней."
        )


def detect_events(readings: list[Reading], limits: dict) -> list[Event]:
    """Сравниваю точку только с прошлыми измерениями того же участка."""
    for metric, bounds in limits.items():
        validate_limits(metric, bounds["lower"], bounds["upper"])
    histories: dict[str, deque[Reading]] = defaultdict(lambda: deque(maxlen=7))
    events = []
    for row in sorted(readings, key=lambda item: item.timestamp):
        previous = histories[row.station]
        for name, config in METRICS.items():
            value = getattr(row, name)
            lower, upper = limits[name]["lower"], limits[name]["upper"]
            reasons = []
            outside = value < lower or value > upper
            if outside:
                reasons.append(f"вне границ {lower:g}…{upper:g} {config.unit}")
            if len(previous) == 7:
                baseline = [getattr(item, name) for item in previous]
                center = median(baseline)
                mad = median(abs(item - center) for item in baseline)
                scale = max(1.4826 * mad, config.noise)
                if abs(value - center) / scale > 3.5:
                    reasons.append("резкое отклонение от 7 предыдущих измерений")
            if reasons:
                events.append(
                    Event(
                        row.timestamp,
                        row.station,
                        name,
                        value,
                        "critical" if outside else "warning",
                        tuple(reasons),
                    )
                )
        previous.append(row)
    return events


def select_readings(
    readings: list[Reading], station: str, days: int | None = None
) -> list[Reading]:
    selected = sorted(
        (row for row in readings if row.station == station),
        key=lambda row: row.timestamp,
    )
    if not selected or days is None:
        return selected
    start = selected[-1].timestamp - timedelta(days=days)
    return [row for row in selected if row.timestamp >= start]


def summarize(readings: list[Reading], metric: str) -> dict | None:
    if not readings:
        return None
    ordered = sorted(readings, key=lambda row: row.timestamp)
    values = [getattr(row, metric) for row in ordered]
    mean = sum(values) / len(values)
    times = [
        (row.timestamp - ordered[0].timestamp).total_seconds() / 86400
        for row in ordered
    ]
    mean_time = sum(times) / len(times)
    denominator = sum((time - mean_time) ** 2 for time in times)
    slope = (
        sum((time - mean_time) * (value - mean) for time, value in zip(times, values))
        / denominator
        if denominator
        else None
    )
    return {
        "latest": values[-1],
        "mean": mean,
        "slope_per_day": slope,
        "count": len(values),
    }


def make_report(
    readings: list[Reading],
    events: list[Event],
    observations: list[dict],
    limits: dict,
    source: str,
    filters: dict,
) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "filters": filters,
        "limits": limits,
        "summary": summarize(readings, filters["metric"]),
        "measurements": [asdict(row) for row in readings],
        "events": [asdict(event) for event in events],
        "observations": observations,
    }
