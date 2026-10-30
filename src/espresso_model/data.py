"""Published data used by the model (typed tables and digitised figures)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_tables() -> dict:
    with open(DATA_DIR / "cameron2020_tables.json") as f:
        return json.load(f)


def load_digitised() -> dict:
    with open(DATA_DIR / "cameron2020_digitised.json") as f:
        return json.load(f)


def _linear_axis(tick_rows: dict) -> tuple[float, float]:
    """Least-squares map value = a + b*row from {value: row} tick pairs."""
    vals = np.array([float(k) for k in tick_rows])
    rows = np.array([float(v) for v in tick_rows.values()])
    b, a = np.polyfit(rows, vals, 1)
    return a, b


def _px_to_val(rows, tick_rows):
    a, b = _linear_axis(tick_rows)
    out = []
    for r in rows:
        out.append(None if r is None else float(a + b * r))
    return out


def cameron_fig4() -> dict:
    """Shot time and EY versus grind setting digitised from Cameron et al. Fig. 4."""
    d = load_digitised()["fig4"]
    gs = d["grind_setting"]
    A, B = d["panelA_shot_time"], d["panelB_EY"]
    rad = d["marker_radius_px"]
    a_t, b_t = _linear_axis(A["tick_rows_px"])
    a_e, b_e = _linear_axis(B["tick_rows_px"])

    def halfbar(top, bot, b):
        half = 0.5 * (np.asarray(bot, float) - np.asarray(top, float))
        hidden = half <= rad + 1.5
        return np.where(hidden, (rad + 1.5) * abs(b), half * abs(b)), hidden

    t_err, t_hidden = halfbar(A["errorbar_top_px"], A["errorbar_bottom_px"], b_t)
    e_err, e_hidden = halfbar(B["errorbar_top_px"], B["errorbar_bottom_px"], b_e)
    return {
        "grind_setting": np.array(gs),
        "t_shot_s": np.array(_px_to_val(A["marker_y_px"], A["tick_rows_px"])),
        "t_shot_sd_s": t_err,
        "t_shot_sd_is_upper_bound": t_hidden,
        "EY_percent": np.array(_px_to_val(B["marker_y_px"], B["tick_rows_px"])),
        "EY_sd_percent": e_err,
        "EY_sd_is_upper_bound": e_hidden,
        "px_resolution_EY_percent": abs(b_e),
        "px_resolution_t_s": abs(b_t),
    }


def cameron_fig5() -> dict:
    """Experimental EY and the authors' model EY digitised from Cameron et al. Fig. 5."""
    d = load_digitised()["fig5"]
    t = d["tick_rows_px"]
    a, b = _linear_axis(t)
    return {
        "grind_setting": np.array(d["grind_setting"]),
        "EY_exp_percent": np.array(_px_to_val(d["experiment_y_px"], t)),
        "EY_model_homogeneous_percent": np.array(_px_to_val(d["model_standard_flow_y_px"], t)),
        "EY_model_clogged_percent": _px_to_val(d["model_clogged_y_px"], t),
        "px_resolution_EY_percent": abs(b),
    }


def grind_properties(gs: float, tables: dict | None = None) -> dict:
    """Particle-size data of Table S2 linearly interpolated in grind setting
    (the authors' own procedure, SI section C)."""
    t = (tables or load_tables())["table_S2"]
    g = t["grind_setting"]
    return {
        "phi_fines": float(np.interp(gs, g, t["phi_s1_fines"])),
        "phi_boulders": float(np.interp(gs, g, t["phi_s2_boulders"])),
        "a_boulders_m": float(np.interp(gs, g, t["a2_boulder_radius_um"])) * 1e-6,
        "b_et1_table": float(np.interp(gs, g, t["b_et1_per_m"])),
        "b_et2_table": float(np.interp(gs, g, t["b_et2_per_m"])),
    }


def shot_table(tables: dict | None = None) -> dict:
    t = (tables or load_tables())["table_S3"]
    return {k: np.array(v) for k, v in t.items() if not k.startswith("_")}
