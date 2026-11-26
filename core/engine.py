import math
import re
from typing import Any

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    rationalize,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
    rationalize,
)


def _extract_group(s: str, idx: int) -> tuple[str, int]:
    """Извлекает {...} с учётом произвольной вложенности."""
    while idx < len(s) and s[idx].isspace():
        idx += 1
    if idx >= len(s):
        return "", idx
    if s[idx] != "{":
        # одиночный символ или команда \cmd
        if s[idx] == "\\":
            m = re.match(r"\\[a-zA-Z]+", s[idx:])
            if m:
                return m.group(0), idx + len(m.group(0))
        return s[idx], idx + 1

    depth = 0
    start = idx + 1
    i = idx
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _replace_fracs(s: str) -> str:
    """Рекурсивно преобразует \frac{a}{b}, включая производные \frac{d}{dx} и \frac{d^n}{dx^n}."""
    out: list[str] = []
    i = 0
    while i < len(s):
        if s.startswith(r"\frac", i) or s.startswith(r"\dfrac", i):
            cmd_len = 6 if s.startswith(r"\dfrac", i) else 5
            num, j = _extract_group(s, i + cmd_len)
            den, k = _extract_group(s, j)

            # Проверка на оператор дифференцирования: \frac{d}{dx}(...) или \frac{d^2}{dx^2}(...)
            clean_num = num.replace(r"\differentialD", "d").replace(" ", "")
            clean_den = den.replace(r"\differentialD", "d").replace(" ", "")

            m1 = re.fullmatch(r"d", clean_num)
            m1_d = re.fullmatch(r"d([a-zA-Z])", clean_den)
            mn = re.fullmatch(r"d\^\{?(\d+)\}?", clean_num)
            mn_d = re.fullmatch(r"d([a-zA-Z])\^\{?(\d+)\}?", clean_den)

            if (m1 and m1_d) or (mn and mn_d and mn.group(1) == mn_d.group(2)):
                var = m1_d.group(1) if m1 else mn_d.group(1)
                order = 1 if m1 else int(mn.group(1))
                # Забираем аргумент после оператора (скобки или остаток)
                rest = s[k:].lstrip()
                if rest.startswith("("):
                    depth = 0
                    end_arg = 0
                    for p, ch in enumerate(rest):
                        if ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                            if depth == 0:
                                end_arg = p + 1
                                break
                    arg_raw = rest[1 : end_arg - 1] if end_arg else rest[1:]
                    consumed = (len(s[k:]) - len(rest)) + (end_arg if end_arg else len(rest))
                    arg_conv = _replace_fracs(arg_raw)
                    out.append(f"diff(({arg_conv}), {var}, {order})")
                    i = k + consumed
                    continue

            num_c = _replace_fracs(num)
            den_c = _replace_fracs(den)
            out.append(f"(({num_c})/({den_c}))")
            i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_sqrts(s: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(s):
        if s.startswith(r"\sqrt", i):
            j = i + 5
            root_deg = None
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == "[":
                end_b = s.find("]", j)
                if end_b != -1:
                    root_deg = _replace_sqrts(s[j + 1 : end_b])
                    j = end_b + 1
            body, k = _extract_group(s, j)
            body_c = _replace_sqrts(body)
            if root_deg:
                out.append(f"(({body_c})**(1/({root_deg})))")
            else:
                out.append(f"sqrt({body_c})")
            i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_powers(s: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "^":
            exp_body, k = _extract_group(s, i + 1)
            exp_c = _replace_powers(exp_body)
            out.append(f"**({exp_c})")
            i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_abs(s: str) -> str:
    s = s.replace(r"\left|", "ABS_OPEN(").replace(r"\right|", ")")
    s = re.sub(r"ABS_OPEN\(", "Abs(", s)
    # Одиночные |...|
    while "|" in s:
        p1 = s.find("|")
        p2 = s.find("|", p1 + 1)
        if p2 == -1:
            break
        s = s[:p1] + f"Abs({s[p1+1:p2]})" + s[p2 + 1 :]
    return s


def _replace_integrals_and_limits(s: str) -> str:
    # Определённый интеграл: \int_{a}^{b} expr d x
    def convert_int(text: str) -> str:
        idx = text.find(r"\int")
        if idx == -1:
            return text
        j = idx + 4
        lo = hi = None
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "_":
            lo, j = _extract_group(text, j + 1)
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "^":
            hi, j = _extract_group(text, j + 1)
        rest = text[j:]
        m_dx = re.search(r"(?:\\,|\\;|\\s)*d\s*([a-zA-Z])\b", rest)
        if not m_dx:
            return text
        integrand = rest[: m_dx.start()].strip()
        var = m_dx.group(1)
        after = rest[m_dx.end() :]
        if lo is not None and hi is not None:
            rep = f"integrate(({integrand}), ({var}, ({lo}), ({hi})))"
        else:
            rep = f"integrate(({integrand}), {var})"
        return text[:idx] + rep + convert_int(after)

    s = convert_int(s)

    # Предел: \lim_{x \to a} expr
    idx = s.find(r"\lim")
    if idx != -1:
        j = idx + 4
        while j < len(s) and s[j].isspace():
            j += 1
        if j < len(s) and s[j] == "_":
            sub, k = _extract_group(s, j + 1)
            m_to = re.split(r"\\to|\\rightarrow|->", sub)
            if len(m_to) == 2:
                var = m_to[0].strip()
                pt = m_to[1].strip()
                body = s[k:].strip()
                s = s[:idx] + f"limit(({body}), {var}, ({pt}))"

    # Сумма и произведение: \sum_{k=a}^{b} expr
    for cmd, fn_name in ((r"\sum", "summation"), (r"\prod", "product")):
        idx = s.find(cmd)
        if idx != -1:
            j = idx + len(cmd)
            lo = hi = None
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == "_":
                lo, j = _extract_group(s, j + 1)
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == "^":
                hi, j = _extract_group(s, j + 1)
            if lo and hi and "=" in lo:
                var, start_v = lo.split("=", 1)
                body = s[j:].strip()
                s = s[:idx] + f"{fn_name}(({body}), ({var.strip()}, ({start_v.strip()}), ({hi})))"

    return s


class PhysMathEngine:
    """Локальное математическое ядро на SymPy + NumPy."""

    def __init__(self, constants_list: list[dict[str, Any]]):
        self.constants_by_id: dict[str, dict[str, Any]] = {}
        self.set_constants(constants_list)

    def set_constants(self, constants_list: list[dict[str, Any]]) -> None:
        self.constants_by_id = {c["id"]: c for c in constants_list}

    # ---------- Препроцессинг LaTeX → SymPy ----------
    def _replace_constants_in_latex(self, latex: str) -> tuple[str, list[str]]:
        """Заменяет LaTeX-записи физических констант на безопасные токены C_<id>."""
        used_ids: list[str] = []
        s = latex

        # Сортируем по длине LaTeX по убыванию, чтобы \hbar c_{0} сработал раньше \hbar и c_{0}
        ordered = sorted(
            self.constants_by_id.values(),
            key=lambda c: len(c.get("symbol_latex", "")),
            reverse=True,
        )
        for const in ordered:
            cid = const["id"]
            token = f"C_{cid}"
            raw_ltx = const.get("symbol_latex", "").strip()
            if not raw_ltx:
                continue
            # Учитываем вариации MathLive (с фигурными скобками у нижнего индекса и без)
            variants = {
                raw_ltx,
                re.sub(r"_\{([a-zA-Z0-9])\}", r"_\1", raw_ltx),
                raw_ltx.replace(r"\mathrm{", "").replace("}", ""),
            }
            for v in sorted(variants, key=len, reverse=True):
                if v and v in s:
                    s = s.replace(v, f" {token} ")
                    if cid not in used_ids:
                        used_ids.append(cid)
        return s, used_ids

    def latex_to_sympy_str(self, latex: str) -> tuple[str, list[str], set[str]]:
        s = latex.strip()
        if not s:
            raise ValueError("Пустое выражение")
        if r"\placeholder" in s:
            raise ValueError("Заполните все пустые поля в формуле")

        s, used_consts = self._replace_constants_in_latex(s)

        # Нормализация команд MathLive
        s = s.replace(r"\left(", "(").replace(r"\right)", ")")
        s = s.replace(r"\left[", "(").replace(r"\right]", ")")
        s = s.replace(r"\exponentialE", "E")
        s = s.replace(r"\imaginaryI", "I")
        s = s.replace(r"\differentialD", "d")
        s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
        s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")
        s = s.replace(r"\pi", " pi ").replace(r"\infty", " oo ")

        # Заменяем \mathrm{e}, \mathrm{i}, \mathrm{d}
        s = re.sub(r"\\mathrm\{e\}", " E ", s)
        s = re.sub(r"\\mathrm\{i\}", " I ", s)
        s = re.sub(r"\\mathrm\{([a-zA-Z]+)\}", r"\1", s)

        # Абсолютная величина, дроби, корни, интегралы, степени
        s = _replace_abs(s)
        s = _replace_integrals_and_limits(s)
        s = _replace_fracs(s)
        s = _replace_sqrts(s)

        # Логарифм по основанию: \log_{a}(b) -> log(b, a)
        while r"\log_" in s:
            idx = s.find(r"\log_")
            base, k = _extract_group(s, idx + 5)
            rest = s[k:].lstrip()
            if rest.startswith("("):
                depth = 0
                end_p = 0
                for p, ch in enumerate(rest):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            end_p = p + 1
                            break
                arg = rest[1 : end_p - 1]
                consumed = (len(s[k:]) - len(rest)) + end_p
                s = s[:idx] + f"log(({arg}), ({base}))" + s[k + consumed :]
            else:
                break

        # Функции
        fn_map = [
            (r"\arcsin", "asin"),
            (r"\arccos", "acos"),
            (r"\arctan", "atan"),
            (r"\sinh", "sinh"),
            (r"\cosh", "cosh"),
            (r"\tanh", "tanh"),
            (r"\sin", "sin"),
            (r"\cos", "cos"),
            (r"\tan", "tan"),
            (r"\cot", "cot"),
            (r"\ln", "log"),
            (r"\log", "log10"),
            (r"\exp", "exp"),
        ]
        for ltx_fn, py_fn in fn_map:
            s = s.replace(ltx_fn, py_fn)

        # Ряд Тейлора вида \operatorname{taylor}(f, x, x0, n)
        s = re.sub(r"\\operatorname\{([a-zA-Z_]+)\}", r"\1", s)

        # Факториал (n! -> factorial(n))
        s = re.sub(r"(\([^()]+\)|[a-zA-Z0-9_]+)!", r"factorial(\1)", s)

        s = _replace_powers(s)
        s = s.replace("{", "(").replace("}", ")")

        # Извлекаем связанные переменные операторов анализа (чтобы они перекрывали сессионные переменные)
        bound_vars: set[str] = set()
        for m in re.finditer(r"\b(?:diff|integrate|limit|series|summation|product)\s*\([^,]+,\s*\(?([a-zA-Z]\w*)", s):
            bound_vars.add(m.group(1))

        return s, used_consts, bound_vars

    def _build_local_dict(
        self,
        unit_system: str,
        angle_mode: str,
        eval_mode: str,
        used_consts: list[str],
    ) -> tuple[dict[str, Any], dict[sp.Symbol, str], list[str]]:
        warnings: list[str] = []
        symbol_latex_map: dict[sp.Symbol, str] = {}

        deg_factor = sp.pi / 180
        if angle_mode == "DEG":
            sin_f = lambda a: sp.sin(a * deg_factor)
            cos_f = lambda a: sp.cos(a * deg_factor)
            tan_f = lambda a: sp.tan(a * deg_factor)
            cot_f = lambda a: sp.cot(a * deg_factor)
            asin_f = lambda a: sp.asin(a) / deg_factor
            acos_f = lambda a: sp.acos(a) / deg_factor
            atan_f = lambda a: sp.atan(a) / deg_factor
        else:
            sin_f, cos_f, tan_f, cot_f = sp.sin, sp.cos, sp.tan, sp.cot
            asin_f, acos_f, atan_f = sp.asin, sp.acos, sp.atan

        local_dict: dict[str, Any] = {
            "pi": sp.pi,
            "E": sp.E,
            "e": sp.E,
            "I": sp.I,
            "i": sp.I,
            "oo": sp.oo,
            "sin": sin_f,
            "cos": cos_f,
            "tan": tan_f,
            "cot": cot_f,
            "asin": asin_f,
            "acos": acos_f,
            "atan": atan_f,
            "sinh": sp.sinh,
            "cosh": sp.cosh,
            "tanh": sp.tanh,
            "exp": sp.exp,
            "log": sp.log,
            "ln": sp.log,
            "log10": lambda a: sp.log(a, 10),
            "sqrt": sp.sqrt,
            "Abs": sp.Abs,
            "factorial": sp.factorial,
            "diff": sp.diff,
            "integrate": sp.integrate,
            "limit": sp.limit,
            "summation": sp.summation,
            "product": sp.product,
            "taylor": lambda expr, x, x0=0, n=5: sp.series(expr, x, x0, int(n)).removeO(),
        }

        for cid in used_consts:
            c = self.constants_by_id.get(cid)
            if not c:
                continue
            token = f"C_{cid}"
            sym = sp.Symbol(token, real=True, positive=True)
            symbol_latex_map[sym] = c["symbol_latex"]

            if eval_mode == "NUMERIC":
                raw_val = c["si_value"] if unit_system == "SI" else c["cgs_value"]
                if raw_val is None:
                    warnings.append(
                        f"Константа {c['symbol_text']} ({c['name_ru']}) не используется в системе СГС — оставлена символом."
                    )
                    local_dict[token] = sym
                else:
                    local_dict[token] = sp.Rational(str(raw_val))
            else:
                local_dict[token] = sym

        return local_dict, symbol_latex_map, warnings

    def parse_latex(
        self,
        latex: str,
        unit_system: str = "SI",
        angle_mode: str = "RAD",
        eval_mode: str = "NUMERIC",
        session_vars: dict[str, str] | None = None,
        ans_latex: str = "",
    ) -> tuple[sp.Expr, dict[sp.Symbol, str], list[str]]:
        clean = latex.strip()
        if ans_latex and r"\mathrm{Ans}" in clean:
            clean = clean.replace(r"\mathrm{Ans}", f"({ans_latex})")
        elif ans_latex and "Ans" in clean:
            clean = clean.replace("Ans", f"({ans_latex})")

        sympy_str, used_consts, bound_vars = self.latex_to_sympy_str(clean)
        local_dict, sym_map, warnings = self._build_local_dict(
            unit_system, angle_mode, eval_mode, used_consts
        )

        expr = parse_expr(sympy_str, local_dict=local_dict, transformations=TRANSFORMS)

        # Подстановка сессионных переменных (не трогая связанные переменные операторов анализа)
        if session_vars:
            subs_map: dict[sp.Symbol, sp.Expr] = {}
            for var_name, var_ltx in session_vars.items():
                if var_name in bound_vars:
                    continue
                sym = sp.Symbol(var_name)
                if sym in expr.free_symbols:
                    v_expr, _, _ = self.parse_latex(
                        var_ltx, unit_system, angle_mode, eval_mode, None, ""
                    )
                    subs_map[sym] = v_expr
            if subs_map:
                expr = expr.subs(subs_map)

        return expr, sym_map, warnings

    # ---------- Форматирование вывода (двойной формат + комплексные) ----------
    @staticmethod
    def _fmt_float(val: float, precision: int) -> str:
        if math.isnan(val) or math.isinf(val):
            return str(val)
        if abs(val) < 1e-15:
            return "0"
        if 1e-4 <= abs(val) < 1e6:
            return f"{val:.{precision}f}".rstrip("0").rstrip(".") or "0"
        return f"{val:.{precision}e}"

    def format_result(
        self,
        expr: sp.Expr,
        sym_map: dict[sp.Symbol, str],
        precision: int = 4,
        angle_mode: str = "RAD",
    ) -> dict[str, str]:
        simplified = sp.simplify(expr.doit())
        exact_latex = sp.latex(simplified, symbol_names=sym_map)
        exact_text = str(simplified)

        decimal = ""
        complex_polar = ""

        if not simplified.free_symbols:
            try:
                num = complex(simplified.evalf(precision + 8))
                re_v, im_v = num.real, num.imag
                if abs(im_v) < 1e-12:
                    decimal = self._fmt_float(re_v, precision)
                else:
                    re_s = self._fmt_float(re_v, precision)
                    im_s = self._fmt_float(abs(im_v), precision)
                    sign = "+" if im_v >= 0 else "-"
                    decimal = f"{re_s} {sign} {im_s}i"

                    r = math.hypot(re_v, im_v)
                    phi = math.atan2(im_v, re_v)
                    r_s = self._fmt_float(r, precision)
                    if angle_mode == "DEG":
                        phi_s = self._fmt_float(math.degrees(phi), precision) + "°"
                    else:
                        phi_s = self._fmt_float(phi, precision) + " рад"
                    complex_polar = f"{r_s} · exp(i · {phi_s})"
            except Exception:
                pass

        return {
            "exact_latex": exact_latex,
            "exact_text": exact_text,
            "decimal": decimal,
            "complex_polar": complex_polar,
        }

    # ---------- РЕЖИМ 1: КАЛЬКУЛЯТОР ----------
    def calculate(
        self,
        latex: str,
        unit_system: str = "SI",
        angle_mode: str = "RAD",
        eval_mode: str = "NUMERIC",
        precision: int = 4,
        session_vars: dict[str, str] | None = None,
        ans_latex: str = "",
    ) -> dict[str, Any]:
        text = latex.strip()
        if not text:
            raise ValueError("Введите выражение")

        # 1. Присваивание временной переменной: L := 0.45
        if ":=" in text or r"\coloneqq" in text:
            sep = ":=" if ":=" in text else r"\coloneqq"
            lhs, rhs = text.split(sep, 1)
            var_name = re.sub(r"[^a-zA-Z0-9_]", "", lhs.strip())
            if not var_name or not var_name[0].isalpha():
                raise ValueError("Некорректное имя переменной слева от ':='")
            expr, sym_map, warnings = self.parse_latex(
                rhs, unit_system, angle_mode, eval_mode, session_vars, ans_latex
            )
            fmt = self.format_result(expr, sym_map, precision, angle_mode)
            return {
                **fmt,
                "is_equality": False,
                "is_identity": None,
                "solve_var": "",
                "warnings": warnings,
                "assigned_var": {"name": var_name, "latex": fmt["exact_latex"]},
            }

        # 2. Знак равенства '=' в классическом режиме -> проверка тождества
        if "=" in text and not any(op in text for op in (r"\sum", r"\prod")):
            lhs_s, rhs_s = text.split("=", 1)
            lhs_e, map_l, w1 = self.parse_latex(
                lhs_s, unit_system, angle_mode, eval_mode, session_vars, ans_latex
            )
            rhs_e, map_r, w2 = self.parse_latex(
                rhs_s, unit_system, angle_mode, eval_mode, session_vars, ans_latex
            )
            sym_map = {**map_l, **map_r}
            diff_expr = sp.simplify((lhs_e - rhs_e).doit())
            is_id = diff_expr == 0
            free_vars = sorted(
                [str(s) for s in diff_expr.free_symbols if not str(s).startswith("C_")]
            )
            solve_var = "x" if "x" in free_vars else (free_vars[0] if free_vars else "")
            fmt = self.format_result(diff_expr, sym_map, precision, angle_mode)
            return {
                **fmt,
                "is_equality": True,
                "is_identity": is_id,
                "solve_var": solve_var,
                "warnings": list(dict.fromkeys(w1 + w2)),
                "assigned_var": None,
            }

        # 3. Обычное вычисление / матанализ
        expr, sym_map, warnings = self.parse_latex(
            text, unit_system, angle_mode, eval_mode, session_vars, ans_latex
        )
        fmt = self.format_result(expr, sym_map, precision, angle_mode)
        return {
            **fmt,
            "is_equality": False,
            "is_identity": None,
            "solve_var": "",
            "warnings": warnings,
            "assigned_var": None,
        }

    def transform(
        self,
        latex: str,
        action: str,
        unit_system: str = "SI",
        angle_mode: str = "RAD",
        precision: int = 4,
    ) -> dict[str, str]:
        expr, sym_map, _ = self.parse_latex(latex, unit_system, angle_mode, "SYMBOLIC")
        if action == "expand":
            res = sp.expand(expr)
        elif action == "factor":
            res = sp.factor(expr)
        else:
            res = sp.simplify(expr)
        return self.format_result(res, sym_map, precision, angle_mode)

    # ---------- РЕЖИМ 2: УРАВНЕНИЯ И ОДУ ----------
    @staticmethod
    def _has_ode_markers(equations: list[str]) -> bool:
        joined = " ".join(equations)
        return bool(
            re.search(r"[a-zA-Z]\s*'|\\ddot|\\dot|\\frac\{d(?:\^\d)?[a-zA-Z]?\}\{d[a-zA-Z]", joined)
        )

    def extract_variables(self, equations: list[str]) -> dict[str, Any]:
        has_ode = self._has_ode_markers(equations)
        found: set[str] = set()
        for eq in equations:
            if not eq.strip():
                continue
            parts = eq.split("=")
            for p in parts:
                if not p.strip():
                    continue
                try:
                    expr, _, _ = self.parse_latex(p, "SI", "RAD", "SYMBOLIC")
                    for sym in expr.free_symbols:
                        name = str(sym)
                        if not name.startswith("C_"):
                            found.add(name)
                except Exception:
                    # Запасной поиск букв для ОДУ-записей
                    for m in re.findall(r"\b([a-zA-Z])\b", p):
                        if m not in ("d", "e", "i"):
                            found.add(m)

        priority = ["x", "y", "z", "t"]
        ordered = [v for v in priority if v in found] + sorted(found - set(priority))
        return {"variables": ordered, "has_ode": has_ode}

    def _solve_ode(
        self,
        eq_latex: str,
        ics_str: str,
        unit_system: str,
        angle_mode: str,
        precision: int,
    ) -> dict[str, Any]:
        s = eq_latex.strip()
        # Определяем зависимую и независимую переменные
        if r"\ddot" in s or r"\dot" in s:
            m = re.search(r"\\d?dot\{?([a-zA-Z])\}?", s)
            dep = m.group(1) if m else "x"
            indep = "t"
            s = re.sub(rf"\\ddot\{{?{dep}\}}?", f"Derivative({dep}({indep}), {indep}, 2)", s)
            s = re.sub(rf"\\dot\{{?{dep}\}}?", f"Derivative({dep}({indep}), {indep})", s)
        else:
            m = re.search(r"([a-zA-Z])\s*''?", s)
            dep = m.group(1) if m else "y"
            indep = "x" if re.search(r"\bx\b", s) and dep != "x" else "t"
            s = re.sub(rf"\b{dep}\s*''", f"Derivative({dep}({indep}), {indep}, 2)", s)
            s = re.sub(rf"\b{dep}\s*'", f"Derivative({dep}({indep}), {indep})", s)

        indep_sym = sp.Symbol(indep)
        func = sp.Function(dep)

        lhs_s, rhs_s = s.split("=", 1) if "=" in s else (s, "0")
        lhs_py, c1, _ = self.latex_to_sympy_str(lhs_s)
        rhs_py, c2, _ = self.latex_to_sympy_str(rhs_s)
        # Заменяем одиночную зависимую переменную dep на dep(indep)
        lhs_py = re.sub(rf"\b{dep}\b(?!\s*\()", f"{dep}({indep})", lhs_py)
        rhs_py = re.sub(rf"\b{dep}\b(?!\s*\()", f"{dep}({indep})", rhs_py)

        local_dict, sym_map, warnings = self._build_local_dict(
            unit_system, angle_mode, "SYMBOLIC", list(set(c1 + c2))
        )
        local_dict[dep] = func
        local_dict[indep] = indep_sym
        local_dict["Derivative"] = sp.Derivative

        lhs_e = parse_expr(lhs_py, local_dict=local_dict, transformations=TRANSFORMS)
        rhs_e = parse_expr(rhs_py, local_dict=local_dict, transformations=TRANSFORMS)

        ics_dict = {}
        if ics_str.strip():
            for item in ics_str.split(";"):
                item = item.strip()
                if "=" not in item:
                    continue
                k_s, v_s = item.split("=", 1)
                v_e, _, _ = self.parse_latex(v_s, unit_system, angle_mode, "NUMERIC")
                m_d = re.fullmatch(rf"{dep}'\(([^)]+)\)", k_s.replace(" ", ""))
                m_0 = re.fullmatch(rf"{dep}\(([^)]+)\)", k_s.replace(" ", ""))
                if m_d:
                    pt, _, _ = self.parse_latex(m_d.group(1), unit_system, angle_mode, "NUMERIC")
                    ics_dict[func(indep_sym).diff(indep_sym).subs(indep_sym, pt)] = v_e
                elif m_0:
                    pt, _, _ = self.parse_latex(m_0.group(1), unit_system, angle_mode, "NUMERIC")
                    ics_dict[func(pt)] = v_e

        sol = sp.dsolve(sp.Eq(lhs_e, rhs_e), func(indep_sym), ics=ics_dict or None)
        sols = sol if isinstance(sol, list) else [sol]
        sets = []
        for s_item in sols:
            rhs_fmt = self.format_result(s_item.rhs, sym_map, precision, angle_mode)
            sets.append([{"var": f"{dep}({indep})", **rhs_fmt}])

        return {
            "is_ode": True,
            "solution_sets": sets,
            "needs_numeric": False,
            "warnings": warnings,
        }

    def solve_equations(
        self,
        equations: list[str],
        target_vars: list[str],
        domain: str = "R",
        positive_only: bool = False,
        unit_system: str = "SI",
        angle_mode: str = "RAD",
        precision: int = 4,
        ode_ics: str = "",
        numeric_mode: bool = False,
        numeric_guess: str = "1",
        numeric_range: list[float] | None = None,
    ) -> dict[str, Any]:
        clean_eqs = [e.strip() for e in equations if e.strip()]
        if not clean_eqs:
            raise ValueError("Введите хотя бы одно уравнение")

        # ОДУ
        if len(clean_eqs) == 1 and self._has_ode_markers(clean_eqs):
            return self._solve_ode(clean_eqs[0], ode_ics, unit_system, angle_mode, precision)

        if not target_vars:
            raise ValueError("Выберите хотя бы одну неизвестную для поиска")

        warnings: list[str] = []
        if len(clean_eqs) != len(target_vars):
            warnings.append(
                f"Уравнений: {len(clean_eqs)}, выбрано неизвестных: {len(target_vars)} — часть переменных может остаться параметрами."
            )

        sym_eqs: list[sp.Eq] = []
        sym_map: dict[sp.Symbol, str] = {}
        for eq_str in clean_eqs:
            if "=" in eq_str:
                l_s, r_s = eq_str.split("=", 1)
                l_e, m1, w1 = self.parse_latex(l_s, unit_system, angle_mode, "NUMERIC")
                r_e, m2, w2 = self.parse_latex(r_s, unit_system, angle_mode, "NUMERIC")
                sym_eqs.append(sp.Eq(l_e, r_e))
                sym_map.update(m1)
                sym_map.update(m2)
                warnings.extend(w1 + w2)
            else:
                l_e, m1, w1 = self.parse_latex(eq_str, unit_system, angle_mode, "NUMERIC")
                sym_eqs.append(sp.Eq(l_e, 0))
                sym_map.update(m1)
                warnings.extend(w1)

        symbols = [sp.Symbol(v) for v in target_vars]
        warnings = list(dict.fromkeys(warnings))

        # Численный режим (nsolve / поиск нескольких корней на отрезке)
        if numeric_mode:
            if len(sym_eqs) == 1 and len(symbols) == 1 and numeric_range and len(numeric_range) == 2:
                a, b = float(numeric_range[0]), float(numeric_range[1])
                f_expr = sym_eqs[0].lhs - sym_eqs[0].rhs
                guesses = np.linspace(a, b, 25)
                roots: list[float] = []
                for g in guesses:
                    try:
                        r = complex(sp.nsolve(f_expr, symbols[0], float(g)))
                        if abs(r.imag) < 1e-8 and a - 1e-6 <= r.real <= b + 1e-6:
                            if not any(abs(r.real - prev) < 1e-5 for prev in roots):
                                if not positive_only or r.real > 0:
                                    roots.append(r.real)
                    except Exception:
                        continue
                roots.sort()
                sets = [
                    [
                        {
                            "var": target_vars[0],
                            "exact_latex": self._fmt_float(rv, precision),
                            "exact_text": self._fmt_float(rv, precision),
                            "decimal": self._fmt_float(rv, precision),
                            "complex_polar": "",
                        }
                    ]
                    for rv in roots
                ]
                return {
                    "is_ode": False,
                    "solution_sets": sets,
                    "needs_numeric": False,
                    "warnings": warnings,
                }
            else:
                guesses_list = [float(x.strip()) for x in numeric_guess.split(",") if x.strip()]
                if len(guesses_list) < len(symbols):
                    guesses_list += [1.0] * (len(symbols) - len(guesses_list))
                sol_vec = sp.nsolve(sym_eqs, symbols, guesses_list[: len(symbols)])
                row = []
                for sym, val in zip(symbols, sol_vec):
                    fmt = self.format_result(sp.sympify(val), sym_map, precision, angle_mode)
                    row.append({"var": str(sym), **fmt})
                return {
                    "is_ode": False,
                    "solution_sets": [row],
                    "needs_numeric": False,
                    "warnings": warnings,
                }

        # Аналитическое решение
        try:
            raw_sols = sp.solve(sym_eqs, symbols, dict=True)
        except NotImplementedError:
            return {
                "is_ode": False,
                "solution_sets": [],
                "needs_numeric": True,
                "warnings": warnings
                + ["Уравнение трансцендентное — аналитического решения нет. Используйте численный поиск ниже."],
            }

        if not raw_sols:
            return {
                "is_ode": False,
                "solution_sets": [],
                "needs_numeric": True,
                "warnings": warnings
                + ["Аналитические корни не найдены. Можно попробовать численный поиск (nsolve)."],
            }

        filtered_sets: list[list[dict[str, str]]] = []
        for sol in raw_sols:
            keep = True
            row: list[dict[str, str]] = []
            for sym in symbols:
                if sym not in sol:
                    continue
                val = sp.simplify(sol[sym])
                if not val.free_symbols:
                    try:
                        cval = complex(val.evalf(12))
                        if domain == "R" and abs(cval.imag) > 1e-10:
                            keep = False
                            break
                        if positive_only and (abs(cval.imag) > 1e-10 or cval.real <= 0):
                            keep = False
                            break
                    except Exception:
                        pass
                fmt = self.format_result(val, sym_map, precision, angle_mode)
                row.append({"var": str(sym), **fmt})
            if keep and row:
                filtered_sets.append(row)

        return {
            "is_ode": False,
            "solution_sets": filtered_sets,
            "needs_numeric": False,
            "warnings": warnings,
        }

    def verify_solution(
        self,
        equations: list[str],
        solution_map: dict[str, str],
        unit_system: str = "SI",
        angle_mode: str = "RAD",
        precision: int = 4,
    ) -> list[dict[str, Any]]:
        subs: dict[sp.Symbol, sp.Expr] = {}
        for var, val_ltx in solution_map.items():
            v_expr, _, _ = self.parse_latex(val_ltx, unit_system, angle_mode, "NUMERIC")
            subs[sp.Symbol(var)] = v_expr

        checks = []
        for idx, eq_str in enumerate(equations, start=1):
            if not eq_str.strip():
                continue
            l_s, r_s = eq_str.split("=", 1) if "=" in eq_str else (eq_str, "0")
            l_e, _, _ = self.parse_latex(l_s, unit_system, angle_mode, "NUMERIC")
            r_e, _, _ = self.parse_latex(r_s, unit_system, angle_mode, "NUMERIC")
            diff = sp.simplify((l_e - r_e).subs(subs))
            passed = diff == 0
            residual = "0"
            if not passed and not diff.free_symbols:
                cval = abs(complex(diff.evalf(12)))
                passed = cval < 1e-6
                residual = self._fmt_float(cval, precision)
            elif not passed:
                residual = str(diff)
            checks.append({"eq_index": idx, "residual": residual, "passed": passed})
        return checks