import json
import os
import platform
import re
import threading
import traceback
from pathlib import Path
from typing import Any

import sympy as sp
import webview

from core.engine import PhysMathEngine
from core.history import HistoryStore

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UI_DIR = BASE_DIR / "ui"

DEFAULT_SETTINGS: dict[str, Any] = {
    "startup_mode": "calculator",   # "calculator" | "last_history"
    "theme": "dark",                # "dark" | "light"
    "sidebar_collapsed": False,
    "unit_system": "SI",            # "SI" | "CGS"
    "angle_mode": "RAD",            # "RAD" | "DEG"
    "eval_mode": "NUMERIC",         # "NUMERIC" | "SYMBOLIC"
    "precision": 4,                 # 3..10
    "decimal_separator": ".",       # "." | ","
}

_RESERVED_CONST_SYMBOLS = {
    "e", "i", "d", r"\pi", r"\mathrm{e}", r"\mathrm{i}", r"\mathrm{d}",
}


class PhysCalcAPI:
    """Публичный API, доступный из JS через window.pywebview.api.*"""

    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.settings_path = DATA_DIR / "settings.json"
        self.base_constants_path = DATA_DIR / "constants.json"
        self.user_constants_path = DATA_DIR / "user_constants.json"
        self.favorites_path = DATA_DIR / "favorites.json"

        self._lock = threading.RLock()
        self.settings = self._load_settings()
        self.constants = self._load_all_constants()
        self.engine = PhysMathEngine(self.constants)
        self.history = HistoryStore(
            DATA_DIR / "history.jsonl",
            device=platform.system().lower() or "desktop",
        )

    # ---------- JSON-утилиты и опции ----------
    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    @staticmethod
    def _write_json_atomic(path: Path, data: Any) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)

    def _extract_calc_opts(self, payload: dict[str, Any]) -> dict[str, Any]:
        unit_system = payload.get("unit_system") or self.settings.get("unit_system", "SI")
        angle_mode = payload.get("angle_mode") or self.settings.get("angle_mode", "RAD")
        eval_mode = payload.get("eval_mode") or self.settings.get("eval_mode", "NUMERIC")
        raw_prec = payload.get("precision", self.settings.get("precision", 4))
        try:
            precision = max(1, min(12, int(raw_prec)))
        except (TypeError, ValueError):
            precision = 4
        return {
            "unit_system": unit_system,
            "angle_mode": angle_mode,
            "eval_mode": eval_mode,
            "precision": precision,
        }

    @staticmethod
    def _parse_const_value(raw: Any, label: str) -> str | None:
        s = str(raw or "").strip().replace(",", ".")
        if not s:
            return None
        try:
            val = sp.Rational(s)
            if not val.is_finite:
                raise ValueError()
        except Exception as exc:
            raise ValueError(
                f"Некорректное числовое значение ({label}): '{raw}'. Используйте формат вида 6.674e-11."
            ) from exc
        return s

    # ---------- Конфиг и константы ----------
    def _load_settings(self) -> dict[str, Any]:
        data = dict(DEFAULT_SETTINGS)
        stored = self._read_json(self.settings_path, {})
        if isinstance(stored, dict):
            for k, v in stored.items():
                if k in DEFAULT_SETTINGS:
                    data[k] = v
        return data

    def _save_settings_file(self) -> None:
        self._write_json_atomic(self.settings_path, self.settings)

    def _load_all_constants(self) -> list[dict[str, Any]]:
        base = self._read_json(self.base_constants_path, [])
        user = self._read_json(self.user_constants_path, [])
        fav_overrides = self._read_json(self.favorites_path, {})
        if not isinstance(base, list):
            base = []
        if not isinstance(user, list):
            user = []
        if not isinstance(fav_overrides, dict):
            fav_overrides = {}

        all_items = base + user
        for c in all_items:
            if c["id"] in fav_overrides:
                c["favorite"] = bool(fav_overrides[c["id"]])
        return all_items

    # ---------- Инициализация ----------
    def get_initial_state(self) -> dict[str, Any]:
        return {
            "settings": self.settings,
            "constants": self.constants,
            "history": self.history.list_items(limit=150),
            "last_record": self.history.get_latest(),
        }

    # ---------- Режим 1: Калькулятор ----------
    def calculate(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            opts = self._extract_calc_opts(payload)
            with self._lock:
                res = self.engine.calculate(
                    latex=payload.get("latex", ""),
                    unit_system=opts["unit_system"],
                    angle_mode=opts["angle_mode"],
                    eval_mode=opts["eval_mode"],
                    precision=opts["precision"],
                    session_vars=payload.get("variables", {}),
                    ans_latex=payload.get("ans_latex", ""),
                )
            record = self.history.add(
                mode="calc",
                inputs={
                    "latex": payload.get("latex", ""),
                    "unit_system": opts["unit_system"],
                    "angle_mode": opts["angle_mode"],
                    "eval_mode": opts["eval_mode"],
                },
                result={
                    "exact_latex": res["exact_latex"],
                    "decimal": res["decimal"],
                    "is_identity": res["is_identity"],
                },
                preview=payload.get("latex", ""),
            )
            return {"ok": True, **res, "history_record": record}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    def transform_expr(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            opts = self._extract_calc_opts(payload)
            with self._lock:
                res = self.engine.transform(
                    latex=payload.get("latex", ""),
                    action=payload.get("action", "simplify"),
                    unit_system=opts["unit_system"],
                    angle_mode=opts["angle_mode"],
                    precision=opts["precision"],
                )
            return {"ok": True, **res}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    # ---------- Режим 2: Уравнения ----------
    def extract_variables(
        self,
        equations: list[str],
        session_vars: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        try:
            with self._lock:
                return {
                    "ok": True,
                    **self.engine.extract_variables(equations, session_vars=session_vars),
                }
        except Exception as err:
            traceback.print_exc()
            return {
                "ok": False,
                "error": str(err),
                "variables": [],
                "has_ode": False,
                "eq_count": max(1, len(equations)),
            }

    def solve_equations(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            opts = self._extract_calc_opts(payload)
            with self._lock:
                res = self.engine.solve_equations(
                    equations=payload.get("equations", []),
                    target_vars=payload.get("target_vars", []),
                    domain=payload.get("domain", "R"),
                    positive_only=bool(payload.get("positive_only", False)),
                    unit_system=opts["unit_system"],
                    angle_mode=opts["angle_mode"],
                    precision=opts["precision"],
                    ode_ics=payload.get("ode_ics", ""),
                    numeric_mode=bool(payload.get("numeric_mode", False)),
                    numeric_guess=str(payload.get("numeric_guess", "1")),
                    numeric_range=payload.get("numeric_range"),
                    session_vars=payload.get("variables"),
                    eval_mode=opts["eval_mode"],
                )
            record = self.history.add(
                mode="equations",
                inputs={
                    "equations": payload.get("equations", []),
                    "target_vars": payload.get("target_vars", []),
                    "domain": payload.get("domain", "R"),
                    "positive_only": bool(payload.get("positive_only", False)),
                    "ode_ics": payload.get("ode_ics", ""),
                    "unit_system": opts["unit_system"],
                    "angle_mode": opts["angle_mode"],
                    "eval_mode": opts["eval_mode"],
                },
                result={"solution_sets": res["solution_sets"]},
                preview=" ; ".join(e for e in payload.get("equations", []) if e.strip()),
            )
            return {"ok": True, **res, "history_record": record}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    def verify_solution(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            opts = self._extract_calc_opts(payload)
            with self._lock:
                checks = self.engine.verify_solution(
                    equations=payload.get("equations", []),
                    solution_map=payload.get("solution_map", {}),
                    unit_system=opts["unit_system"],
                    angle_mode=opts["angle_mode"],
                    precision=opts["precision"],
                    session_vars=payload.get("variables"),
                    eval_mode=opts["eval_mode"],
                )
            return {"ok": True, "checks": checks}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    # ---------- Константы ----------
    def toggle_favorite_constant(self, const_id: str) -> dict[str, Any]:
        try:
            with self._lock:
                fav_overrides = self._read_json(self.favorites_path, {})
                if not isinstance(fav_overrides, dict):
                    fav_overrides = {}

                for c in self.constants:
                    if c["id"] == const_id:
                        c["favorite"] = not c.get("favorite", False)
                        fav_overrides[const_id] = c["favorite"]
                        break

                self._write_json_atomic(self.favorites_path, fav_overrides)
                return {"ok": True, "constants": self.constants}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    def add_custom_constant(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            raw_id = str(payload.get("id", "")).strip()
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", raw_id):
                return {
                    "ok": False,
                    "error": "ID должен начинаться с латинской буквы и содержать только латиницу, цифры и '_'",
                }

            symbol_latex = str(payload.get("symbol_latex") or raw_id).strip()
            if symbol_latex in _RESERVED_CONST_SYMBOLS:
                return {
                    "ok": False,
                    "error": f"Обозначение '{symbol_latex}' зарезервировано математическим ядром",
                }

            si_value = self._parse_const_value(payload.get("si_value"), "СИ")
            cgs_value = self._parse_const_value(payload.get("cgs_value"), "СГС")
            if si_value is None and cgs_value is None:
                return {"ok": False, "error": "Укажите числовое значение хотя бы для СИ или СГС"}

            with self._lock:
                if any(c["id"] == raw_id for c in self.constants):
                    return {"ok": False, "error": f"Константа с ID '{raw_id}' уже существует"}

                new_item = {
                    "id": raw_id,
                    "symbol_latex": symbol_latex,
                    "symbol_text": str(payload.get("symbol_text") or raw_id).strip(),
                    "name_ru": str(payload.get("name_ru", "")).strip() or raw_id,
                    "name_en": str(payload.get("name_en", "")).strip(),
                    "category": "Пользовательские",
                    "si_value": si_value,
                    "si_unit": str(payload.get("si_unit", "")).strip(),
                    "cgs_value": cgs_value,
                    "cgs_unit": str(payload.get("cgs_unit", "")).strip(),
                    "alt_note": str(payload.get("alt_note", "")).strip(),
                    "favorite": True,
                    "custom": True,
                }

                user_list = self._read_json(self.user_constants_path, [])
                if not isinstance(user_list, list):
                    user_list = []
                user_list.append(new_item)
                self._write_json_atomic(self.user_constants_path, user_list)

                self.constants = self._load_all_constants()
                self.engine.set_constants(self.constants)
                return {"ok": True, "constants": self.constants}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    def delete_custom_constant(self, const_id: str) -> dict[str, Any]:
        try:
            with self._lock:
                user_list = self._read_json(self.user_constants_path, [])
                if not isinstance(user_list, list):
                    user_list = []
                new_list = [c for c in user_list if c.get("id") != const_id]
                if len(new_list) == len(user_list):
                    return {"ok": False, "error": "Можно удалять только пользовательские константы"}

                self._write_json_atomic(self.user_constants_path, new_list)

                fav_overrides = self._read_json(self.favorites_path, {})
                if isinstance(fav_overrides, dict) and const_id in fav_overrides:
                    fav_overrides.pop(const_id, None)
                    self._write_json_atomic(self.favorites_path, fav_overrides)

                self.constants = self._load_all_constants()
                self.engine.set_constants(self.constants)
                return {"ok": True, "constants": self.constants}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    # ---------- История и настройки ----------
    def get_history(self, mode_filter: str = "", query: str = "") -> dict[str, Any]:
        try:
            return {"ok": True, "items": self.history.list_items(mode_filter, query)}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err), "items": []}

    def toggle_pin_history(self, record_id: str) -> dict[str, Any]:
        try:
            self.history.toggle_pin(record_id)
            return {"ok": True, "items": self.history.list_items()}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    def delete_history(self, record_id: str) -> dict[str, Any]:
        try:
            self.history.soft_delete(record_id)
            return {"ok": True, "items": self.history.list_items()}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    def clear_history(self) -> dict[str, Any]:
        try:
            self.history.clear_unpinned()
            return {"ok": True, "items": self.history.list_items()}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    def save_settings(self, partial: dict[str, Any]) -> dict[str, Any]:
        try:
            if not isinstance(partial, dict):
                return {"ok": False, "error": "Некорректный формат настроек"}
            with self._lock:
                for k, v in partial.items():
                    if k in DEFAULT_SETTINGS:
                        if k == "precision":
                            v = max(1, min(12, int(v)))
                        self.settings[k] = v
                self._save_settings_file()
                return {"ok": True, "settings": self.settings}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}


def main():
    api = PhysCalcAPI()
    webview.create_window(
        title="PhysCalc — научный калькулятор",
        url=str(UI_DIR / "index.html"),
        js_api=api,
        width=1220,
        height=780,
        min_size=(920, 620),
    )
    webview.start(http_server=True, debug=False)


if __name__ == "__main__":
    main()