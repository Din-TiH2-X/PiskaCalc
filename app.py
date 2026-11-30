import json
import traceback
from pathlib import Path
from typing import Any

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


class PhysCalcAPI:
    """Публичный API, доступный из JS через window.pywebview.api.*"""

    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.settings_path = DATA_DIR / "settings.json"
        self.base_constants_path = DATA_DIR / "constants.json"
        self.user_constants_path = DATA_DIR / "user_constants.json"
        self.favorites_path = DATA_DIR / "favorites.json"

        self.settings = self._load_settings()
        self.constants = self._load_all_constants()
        self.engine = PhysMathEngine(self.constants)
        self.history = HistoryStore(DATA_DIR / "history.jsonl", device="windows")

    # ---------- Конфиг и константы ----------
    def _load_settings(self) -> dict[str, Any]:
        data = dict(DEFAULT_SETTINGS)
        if self.settings_path.exists():
            try:
                data.update(json.loads(self.settings_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        return data

    def _save_settings_file(self) -> None:
        self.settings_path.write_text(
            json.dumps(self.settings, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_all_constants(self) -> list[dict[str, Any]]:
        base = json.loads(self.base_constants_path.read_text(encoding="utf-8"))
        user: list[dict[str, Any]] = []
        if self.user_constants_path.exists():
            try:
                user = json.loads(self.user_constants_path.read_text(encoding="utf-8"))
            except Exception:
                user = []

        fav_overrides: dict[str, bool] = {}
        if self.favorites_path.exists():
            try:
                fav_overrides = json.loads(self.favorites_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        all_items = base + user
        for c in all_items:
            if c["id"] in fav_overrides:
                c["favorite"] = fav_overrides[c["id"]]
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
            res = self.engine.calculate(
                latex=payload.get("latex", ""),
                unit_system=payload.get("unit_system", "SI"),
                angle_mode=payload.get("angle_mode", "RAD"),
                eval_mode=payload.get("eval_mode", "NUMERIC"),
                precision=int(payload.get("precision", 4)),
                session_vars=payload.get("variables", {}),
                ans_latex=payload.get("ans_latex", ""),
            )
            record = self.history.add(
                mode="calc",
                inputs={
                    "latex": payload.get("latex", ""),
                    "unit_system": payload.get("unit_system", "SI"),
                    "angle_mode": payload.get("angle_mode", "RAD"),
                    "eval_mode": payload.get("eval_mode", "NUMERIC"),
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
            res = self.engine.transform(
                latex=payload.get("latex", ""),
                action=payload.get("action", "simplify"),
                unit_system=payload.get("unit_system", "SI"),
                angle_mode=payload.get("angle_mode", "RAD"),
                precision=int(payload.get("precision", 4)),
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
            res = self.engine.solve_equations(
                equations=payload.get("equations", []),
                target_vars=payload.get("target_vars", []),
                domain=payload.get("domain", "R"),
                positive_only=bool(payload.get("positive_only", False)),
                unit_system=payload.get("unit_system", "SI"),
                angle_mode=payload.get("angle_mode", "RAD"),
                precision=int(payload.get("precision", 4)),
                ode_ics=payload.get("ode_ics", ""),
                numeric_mode=bool(payload.get("numeric_mode", False)),
                numeric_guess=str(payload.get("numeric_guess", "1")),
                numeric_range=payload.get("numeric_range"),
                session_vars=payload.get("variables"),
            )
            record = self.history.add(
                mode="equations",
                inputs={
                    "equations": payload.get("equations", []),
                    "target_vars": payload.get("target_vars", []),
                    "domain": payload.get("domain", "R"),
                    "positive_only": bool(payload.get("positive_only", False)),
                    "ode_ics": payload.get("ode_ics", ""),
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
            checks = self.engine.verify_solution(
                equations=payload.get("equations", []),
                solution_map=payload.get("solution_map", {}),
                unit_system=payload.get("unit_system", "SI"),
                angle_mode=payload.get("angle_mode", "RAD"),
                precision=int(payload.get("precision", 4)),
                session_vars=payload.get("variables"),
            )
            return {"ok": True, "checks": checks}
        except Exception as err:
            traceback.print_exc()
            return {"ok": False, "error": str(err)}

    # ---------- Константы ----------
    def toggle_favorite_constant(self, const_id: str) -> dict[str, Any]:
        fav_overrides: dict[str, bool] = {}
        if self.favorites_path.exists():
            try:
                fav_overrides = json.loads(self.favorites_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        for c in self.constants:
            if c["id"] == const_id:
                c["favorite"] = not c.get("favorite", False)
                fav_overrides[const_id] = c["favorite"]
                break

        self.favorites_path.write_text(
            json.dumps(fav_overrides, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {"ok": True, "constants": self.constants}

    def add_custom_constant(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = "".join(ch for ch in payload.get("id", "") if ch.isalnum() or ch == "_")
        if not cid:
            return {"ok": False, "error": "Укажите латинский ID константы (например, rho_Cu)"}
        if any(c["id"] == cid for c in self.constants):
            return {"ok": False, "error": f"Константа с ID '{cid}' уже существует"}

        new_item = {
            "id": cid,
            "symbol_latex": payload.get("symbol_latex") or cid,
            "symbol_text": payload.get("symbol_text") or cid,
            "name_ru": payload.get("name_ru", "").strip() or cid,
            "name_en": payload.get("name_en", "").strip(),
            "category": "Пользовательские",
            "si_value": str(payload.get("si_value", "")).strip() or None,
            "si_unit": payload.get("si_unit", "").strip(),
            "cgs_value": str(payload.get("cgs_value", "")).strip() or None,
            "cgs_unit": payload.get("cgs_unit", "").strip(),
            "alt_note": payload.get("alt_note", "").strip(),
            "favorite": True,
            "custom": True,
        }

        user_list: list[dict[str, Any]] = []
        if self.user_constants_path.exists():
            try:
                user_list = json.loads(self.user_constants_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        user_list.append(new_item)
        self.user_constants_path.write_text(
            json.dumps(user_list, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self.constants = self._load_all_constants()
        self.engine.set_constants(self.constants)
        return {"ok": True, "constants": self.constants}

    # ---------- История и настройки ----------
    def get_history(self, mode_filter: str = "", query: str = "") -> dict[str, Any]:
        return {"ok": True, "items": self.history.list_items(mode_filter, query)}

    def toggle_pin_history(self, record_id: str) -> dict[str, Any]:
        self.history.toggle_pin(record_id)
        return {"ok": True, "items": self.history.list_items()}

    def delete_history(self, record_id: str) -> dict[str, Any]:
        self.history.soft_delete(record_id)
        return {"ok": True, "items": self.history.list_items()}

    def clear_history(self) -> dict[str, Any]:
        self.history.clear_unpinned()
        return {"ok": True, "items": self.history.list_items()}

    def save_settings(self, partial: dict[str, Any]) -> dict[str, Any]:
        self.settings.update(partial)
        self._save_settings_file()
        return {"ok": True, "settings": self.settings}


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