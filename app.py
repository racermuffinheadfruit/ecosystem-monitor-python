"""Простой интерфейс мониторинга на Streamlit."""

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ecosystem.analysis import (
    METRICS,
    default_limits,
    detect_events,
    make_report,
    parse_sensors,
    select_readings,
    summarize,
    validate_limits,
)
from ecosystem.model import MODEL_INFO, classify_image, open_image

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Мониторинг экосистемы", layout="centered")
st.title("Мониторинг экосистемы")


@st.cache_data
def demo_readings():
    return parse_sensors((ROOT / "data" / "demo-sensors.csv").read_bytes())


if "readings" not in st.session_state:
    st.session_state.readings = demo_readings()
    st.session_state.source = (
        "Демо: 90 синтетических измерений, 3 участка, сентябрь 2026 года"
    )
    st.session_state.limits = default_limits()
    st.session_state.observations = []

sensor_tab, photo_tab = st.tabs(["Измерения", "Фотографии"])

with sensor_tab:
    upload = st.file_uploader(
        "Загрузить CSV с измерениями (до 5 МБ)", type=["csv"], key="sensors_upload"
    )
    # Streamlit запускает скрипт заново при любом действии; один файл импортирую один раз.
    if upload is not None:
        content = upload.getvalue()
        file_id = hashlib.sha256(content).hexdigest()
        if file_id != st.session_state.get("last_csv_id"):
            st.session_state.last_csv_id = file_id
            try:
                readings = parse_sensors(content)
            except ValueError as error:
                st.session_state.csv_error = str(error)
            else:
                st.session_state.readings = readings
                st.session_state.source = (
                    f"Файл: {upload.name} · {len(readings)} измерений"
                )
                st.session_state.csv_error = None
                # Новый набор может не содержать ранее выбранного участка.
                st.session_state.pop("station", None)
    if st.session_state.get("csv_error"):
        st.error(f"{st.session_state.csv_error} Предыдущие данные сохранены.")

    demo_col, sample_col = st.columns(2)
    if demo_col.button("Открыть демо"):
        st.session_state.readings = demo_readings()
        st.session_state.source = (
            "Демо: 90 синтетических измерений, 3 участка, сентябрь 2026 года"
        )
        st.session_state.csv_error = None
        st.session_state.pop("station", None)
    sample_col.download_button(
        "Скачать пример CSV",
        (ROOT / "data" / "demo-sensors.csv").read_bytes(),
        "demo-sensors.csv",
        "text/csv",
    )
    st.caption(st.session_state.source)

    stations = sorted({row.station for row in st.session_state.readings})
    station_col, metric_col = st.columns(2)
    station = station_col.selectbox("Участок", stations, key="station")
    metric = metric_col.selectbox(
        "Показатель",
        list(METRICS),
        format_func=lambda key: METRICS[key].label,
        key="metric",
    )
    period = st.selectbox(
        "Период", ["Весь период", "Последние 7 дней", "Последние 14 дней"], key="period"
    )
    days = {"Весь период": None, "Последние 7 дней": 7, "Последние 14 дней": 14}[period]
    config = METRICS[metric]

    with st.expander("Настроить границы оповещений"):
        st.caption(
            "Стартовые границы служат для демонстрации и не являются экологическими нормативами."
        )
        with st.form(f"limits_form_{metric}"):
            bounds = st.session_state.limits[metric]
            lower = st.number_input(
                "Нижняя граница", value=float(bounds["lower"]), key=f"lower_{metric}"
            )
            upper = st.number_input(
                "Верхняя граница", value=float(bounds["upper"]), key=f"upper_{metric}"
            )
            if st.form_submit_button("Применить"):
                try:
                    validate_limits(metric, lower, upper)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.limits[metric] = {"lower": lower, "upper": upper}
                    st.success("Границы применены.")

    selected = select_readings(st.session_state.readings, station, days)
    summary = summarize(selected, metric)
    timestamps = {row.timestamp for row in selected}
    events = [
        event
        for event in detect_events(st.session_state.readings, st.session_state.limits)
        if event.station == station
        and event.metric == metric
        and event.timestamp in timestamps
    ]
    latest_col, mean_col, trend_col = st.columns(3)
    latest_col.metric("Последнее", f"{summary['latest']:.2f} {config.unit}")
    mean_col.metric("Среднее", f"{summary['mean']:.2f} {config.unit}")
    slope = summary["slope_per_day"]
    trend_col.metric(
        "Тренд за сутки",
        "Мало данных" if slope is None else f"{slope:+.3g} {config.unit}",
    )
    st.caption(
        f"{len(selected)} измерений · {selected[0].timestamp:%d.%m.%Y %H:%M} — {selected[-1].timestamp:%d.%m.%Y %H:%M} UTC"
    )

    figure = go.Figure()
    event_times = {event.timestamp for event in events}
    figure.add_trace(
        go.Scatter(
            x=[row.timestamp for row in selected],
            y=[getattr(row, metric) for row in selected],
            mode="lines+markers",
            name=config.label,
            line={"color": "#357953"},
            marker={
                "color": [
                    "#d57535" if row.timestamp in event_times else "#357953"
                    for row in selected
                ],
                "size": 5,
            },
        )
    )
    bounds = st.session_state.limits[metric]
    figure.add_hline(y=bounds["lower"], line_dash="dash", line_color="#bb8d44")
    figure.add_hline(y=bounds["upper"], line_dash="dash", line_color="#bb8d44")
    figure.update_layout(
        xaxis_title="Время (UTC)",
        yaxis_title=config.unit,
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        height=300,
    )
    st.plotly_chart(figure, use_container_width=True)

    st.subheader(f"События: {len(events)}")
    if events:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Время (UTC)": event.timestamp.strftime("%d.%m.%Y %H:%M"),
                        "Значение": event.value,
                        "Тип": (
                            "Выход за границы"
                            if event.level == "critical"
                            else "Резкое изменение"
                        ),
                        "Причина": "; ".join(event.reasons),
                    }
                    for event in reversed(events[-200:])
                ]
            ),
            hide_index=True,
        )
        if len(events) > 200:
            st.caption(
                "Показаны последние 200 событий. Полный выбор доступен в отчёте."
            )
    else:
        st.info("За выбранный период событий нет.")
    with st.expander("Показать измерения"):
        st.dataframe(
            pd.DataFrame([asdict(row) for row in selected[-500:]]), hide_index=True
        )
        st.caption(
            "На экране — до 500 последних строк, в отчёте — весь выбранный период."
        )
    report = make_report(
        selected,
        events,
        st.session_state.observations,
        st.session_state.limits,
        st.session_state.source,
        {"station": station, "metric": metric, "days": days},
    )
    report["model"] = MODEL_INFO
    st.download_button(
        "Скачать отчёт JSON",
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        "ecosystem-report.json",
        "application/json",
    )

with photo_tab:
    st.write("Классификация фотографии предобученной MobileNet V2.")
    st.caption(
        "ImageNet содержит ограниченный набор классов. Результат нужно проверить вручную."
    )
    photo_station = st.text_input("Участок наблюдения", value=station, max_chars=80)
    photo = st.file_uploader(
        "Фотография (до 10 МБ)", type=["jpg", "jpeg", "png", "webp"], key="photo_upload"
    )
    if photo is not None:
        photo_content = photo.getvalue()
        photo_id = hashlib.sha256(photo_content).hexdigest()
        try:
            image = open_image(photo_content)
        except ValueError as error:
            st.error(str(error))
        else:
            st.image(image, width=350)
            if st.button("Распознать фотографию"):
                try:
                    with st.spinner("Загрузка модели и анализ…"):
                        result = classify_image(image)
                except Exception as error:
                    st.error(f"Анализ не выполнен: {error}")
                else:
                    st.session_state.photo_result = (photo_id, result)
                    first = result["predictions"][0]
                    observation = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "station": photo_station.strip() or station,
                        "label": first["label"],
                        "probability": first["probability"],
                        "needs_review": result["needs_review"],
                        "model": MODEL_INFO,
                    }
                    st.session_state.observations.insert(0, observation)
                    st.session_state.observations = st.session_state.observations[:100]
            saved = st.session_state.get("photo_result")
            if saved is not None and saved[0] == photo_id:
                result = saved[1]
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Класс": item["label"],
                                "Уверенность": f"{item['probability']:.1%}",
                            }
                            for item in result["predictions"]
                        ]
                    ),
                    hide_index=True,
                )
                if result["needs_review"]:
                    st.warning(
                        "Низкая уверенность. Проверьте объект, освещение и резкость кадра."
                    )
    st.caption(
        "При первом анализе скачиваются веса (~14 МБ). GPU и ключи API не нужны. При локальном запуске фото остаются на вашем компьютере."
    )
    st.subheader("Полевой журнал")
    observations = st.session_state.observations
    if observations:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Время обработки (UTC)": item["timestamp"],
                        "Участок": item["station"],
                        "Класс": item["label"],
                        "Уверенность": f"{item['probability']:.1%}",
                    }
                    for item in observations
                ]
            ),
            hide_index=True,
        )
        st.download_button(
            "Скачать журнал JSON",
            json.dumps(observations, ensure_ascii=False, indent=2),
            "observations.json",
            "application/json",
        )
    else:
        st.caption(
            "Записей пока нет. Журнал хранится в текущей сессии, до 100 записей."
        )
