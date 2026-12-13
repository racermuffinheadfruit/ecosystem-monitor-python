from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_filters_and_limits():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
    ).run()
    assert not app.exception
    assert app.title[0].value == "Мониторинг экосистемы"
    app.selectbox(key="station").set_value("Речной берег")
    app.selectbox(key="metric").set_value("water_ph").run()
    assert not app.exception
    assert app.subheader[0].value == "События: 1"
    app.selectbox(key="period").set_value("Последние 7 дней").run()
    assert app.subheader[0].value == "События: 0"
    app.selectbox(key="period").set_value("Весь период").run()
    app.number_input(key="upper_water_ph").set_value(7.0)
    app.button(key="FormSubmitter:limits_form_water_ph-Применить").click().run()
    assert not app.exception
    assert app.session_state["limits"]["water_ph"]["upper"] == 7.0
    assert int(app.subheader[0].value.split(": ")[1]) > 1
