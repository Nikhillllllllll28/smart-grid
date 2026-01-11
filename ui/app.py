import json
import os
from typing import Dict, Any, Optional, Tuple

import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")
APP_USERS = os.getenv("APP_USERS", "admin:admin123")


def post_json(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    resp = requests.post(f"{API_URL}{path}", json=payload, timeout=30)
    if not resp.ok:
        detail = resp.text
        raise requests.HTTPError(f"{resp.status_code} {resp.reason}: {detail}", response=resp)
    return resp.json()


def parse_users(env_value: str) -> Dict[str, str]:
    users = {}
    for pair in env_value.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            continue
        username, password = pair.split(":", 1)
        users[username.strip()] = password.strip()
    return users


def require_login() -> None:
    users = parse_users(APP_USERS)
    if "auth_ok" not in st.session_state:
        st.session_state["auth_ok"] = False

    if st.session_state["auth_ok"]:
        return

    st.title("Smart Grid ML Demo")
    st.info("Please log in to continue.")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if users.get(username) == password:
            st.session_state["auth_ok"] = True
            st.success("Login successful")
            if hasattr(st, "rerun"):
                st.rerun()
            else:
                st.stop()
        else:
            st.error("Invalid credentials")
    st.stop()


@st.cache_data(show_spinner=False)
def load_recent_samples(
    path: str, n: int, bus_id: Optional[str] = None
) -> Dict[str, Any]:
    df = pd.read_csv(path)
    if bus_id and "Bus_ID" in df.columns:
        df = df[df["Bus_ID"] == bus_id]
    df = df.tail(n)
    return {"samples": df.to_dict(orient="records")}


@st.cache_data(show_spinner=False)
def load_last_row(path: str, bus_id: Optional[str] = None) -> Dict[str, Any]:
    df = pd.read_csv(path)
    if bus_id and "Bus_ID" in df.columns:
        df = df[df["Bus_ID"] == bus_id]
    if df.empty:
        return {}
    return df.tail(1).iloc[0].to_dict()


def next_timestamp(ts_value: Any) -> str:
    ts = pd.to_datetime(ts_value)
    next_ts = ts + pd.Timedelta(minutes=15)
    return next_ts.strftime("%Y-%m-%d %H:%M:%S")


def pick_value(override: bool, new_value: float, last_value: Any) -> float:
    if override:
        return float(new_value)
    try:
        return float(last_value)
    except Exception:
        return float(new_value)

st.set_page_config(page_title="Smart Grid Demo", layout="wide")
require_login()

st.title("Smart Grid ML Demo")
st.caption("Provide inputs once to get load, renewables, and stability/fault results.")

bus_choice = st.selectbox(
    "Bus_ID",
    ["Bus_1", "Bus_2", "Bus_3", "Bus_4", "Bus_5", "Bus_6", "Bus_7"],
)
history_len = st.number_input(
    "History length (>= 50 recommended)", min_value=10, max_value=200, value=50, step=1
)

st.markdown("### Data Source")
use_local = st.checkbox("Auto-load history from local data folder", value=True)

last_load = load_last_row("data/load_timeseries.csv", bus_choice) if use_local else {}
last_renew = load_last_row("data/renewable_generation.csv") if use_local else {}
last_integrated = (
    load_last_row("data/integrated_ml_power_grid_dataset.csv", bus_choice) if use_local else {}
)

st.markdown("### Single Input (Auto History)")
current_load = st.number_input(
    "Active_Power_Load_MW (required)", value=float(last_load.get("Active_Power_Load_MW", 0.0))
)
override_more = st.checkbox("Override optional inputs (solar/wind/voltage/etc.)", value=False)
with st.expander("Optional overrides"):
    reactive_power = st.number_input(
        "Reactive_Power_Load_MVAR",
        value=float(last_load.get("Reactive_Power_Load_MVAR", 0.0)),
    )
    solar_gen = st.number_input(
        "Solar_Generation_MW",
        value=float(last_renew.get("Solar_Generation_MW", 0.0)),
    )
    wind_gen = st.number_input(
        "Wind_Generation_MW",
        value=float(last_renew.get("Wind_Generation_MW", 0.0)),
    )
    temperature_c = st.number_input(
        "Temperature_C",
        value=float(last_integrated.get("Temperature_C", 25.0)),
    )
    voltage_pu = st.number_input(
        "Voltage_pu",
        value=float(last_integrated.get("Voltage_pu", 0.99)),
        format="%.4f",
    )
    system_freq = st.number_input(
        "System_Frequency_Hz",
        value=float(last_integrated.get("System_Frequency_Hz", 49.9)),
        format="%.4f",
    )

if st.button("Run All Predictions"):
    try:
        if not use_local:
            st.error("Auto history is required for single-input mode.")
            st.stop()

        load_payload = load_recent_samples("data/load_timeseries.csv", int(history_len), bus_choice)
        renew_payload = load_recent_samples("data/renewable_generation.csv", int(history_len))

        if not load_payload["samples"]:
            st.error("No load history found for the selected Bus_ID.")
            st.stop()

        last_ts = load_payload["samples"][-1]["Timestamp"]
        new_ts = next_timestamp(last_ts)

        last_load_value = last_load.get("Active_Power_Load_MW", current_load)
        last_reactive = last_load.get("Reactive_Power_Load_MVAR", reactive_power)
        last_solar = last_renew.get("Solar_Generation_MW", solar_gen)
        last_wind = last_renew.get("Wind_Generation_MW", wind_gen)
        last_temp = last_integrated.get("Temperature_C", temperature_c)
        last_voltage = last_integrated.get("Voltage_pu", voltage_pu)
        last_freq = last_integrated.get("System_Frequency_Hz", system_freq)

        load_payload["samples"].append(
            {
                "Timestamp": new_ts,
                "Bus_ID": bus_choice,
                "Active_Power_Load_MW": pick_value(True, current_load, last_load_value),
                "Reactive_Power_Load_MVAR": pick_value(override_more, reactive_power, last_reactive),
            }
        )

        renew_payload["samples"].append(
            {
                "Timestamp": new_ts,
                "Solar_Generation_MW": pick_value(override_more, solar_gen, last_solar),
                "Wind_Generation_MW": pick_value(override_more, wind_gen, last_wind),
            }
        )

        stability_sample = {
            "Timestamp": new_ts,
            "Bus_ID": bus_choice,
            "Active_Power_Load_MW": pick_value(True, current_load, last_load_value),
            "Reactive_Power_Load_MVAR": pick_value(override_more, reactive_power, last_reactive),
            "Solar_Generation_MW": pick_value(override_more, solar_gen, last_solar),
            "Wind_Generation_MW": pick_value(override_more, wind_gen, last_wind),
            "Temperature_C": pick_value(override_more, temperature_c, last_temp),
            "Voltage_pu": pick_value(override_more, voltage_pu, last_voltage),
            "System_Frequency_Hz": pick_value(override_more, system_freq, last_freq),
            "Grid_Stability_Status": "Stable",
        }

        stability_payload = {"samples": [stability_sample]}

        load_result = post_json("/predict/load", load_payload)
        solar_result = post_json("/predict/renewables?target=solar", renew_payload)
        wind_result = post_json("/predict/renewables?target=wind", renew_payload)
        stability_result = post_json("/predict/stability", stability_payload)
        fault_result = post_json("/predict/fault", stability_payload)

        st.subheader("Results")
        st.markdown("**Load Forecast**")
        st.json(load_result)
        st.markdown("**Solar Forecast**")
        st.json(solar_result)
        st.markdown("**Wind Forecast**")
        st.json(wind_result)
        st.markdown("**Grid Stability**")
        st.json(stability_result)
        st.markdown("**Fault Prediction**")
        st.json(fault_result)
    except Exception as exc:
        st.error(str(exc))
