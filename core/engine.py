from decimal import Decimal, ROUND_HALF_UP, localcontext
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

_KNOWN_FUNCS = {
    "sin", "cos", "tan", "cot",
    "asin", "acos", "atan",
    "sinh", "cosh", "tanh",
    "exp", "log", "ln", "log10",
    "sqrt", "Abs", "factorial",
    "diff", "integrate", "limit",
    "summation", "product", "taylor",
    "Derivative", "Matrix",
    "det", "tr", "trace", "inv",
    "transpose", "adjoint", "dagger",
    "eye", "zeros", "rank", "rref",
    "eig", "comm", "anticomm",
    "dot", "cross", "norm",
}

_GREEK_LETTERS: list[tuple[str, str]] = [
    ("varepsilon", r"\varepsilon"),
    ("vartheta", r"\vartheta"),
    ("varphi", r"\varphi"),
    ("varrho", r"\varrho"),
    ("varsigma", r"\varsigma"),
    ("alpha", r"\alpha"),
    ("beta", r"\beta"),
    ("gamma", r"\gamma"),
    ("delta", r"\delta"),
    ("epsilon", r"\epsilon"),
    ("zeta", r"\zeta"),
    ("eta", r"\eta"),
    ("theta", r"\theta"),
    ("iota", r"\iota"),
    ("kappa", r"\kappa"),
    ("lambda", r"\lambda"),
    ("mu", r"\mu"),
    ("nu", r"\nu"),
    ("xi", r"\xi"),
    ("rho", r"\rho"),
    ("sigma", r"\sigma"),
    ("tau", r"\tau"),
    ("upsilon", r"\upsilon"),
    ("phi", r"\phi"),
    ("chi", r"\chi"),
    ("psi", r"\psi"),
    ("omega", r"\omega"),
    ("Gamma", r"\Gamma"),
    ("Delta", r"\Delta"),
    ("Theta", r"\Theta"),
    ("Lambda", r"\Lambda"),
    ("Xi", r"\Xi"),
    ("Pi", r"\Pi"),
    ("Sigma", r"\Sigma"),
    ("Phi", r"\Phi"),
    ("Psi", r"\Psi"),
    ("Omega", r"\Omega"),
]
_GREEK_BY_NAME = dict(_GREEK_LETTERS)

_GREEK_UNICODE = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ",
    "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

_SCI_UPPER_EXP = 10   # >= 10^10 -> научная запись
_SCI_LOWER_EXP = -4   # < 10^-4 (или < 10^-precision) -> научная запись
_BIG_NUM_THRESHOLD = 10**10


def _extract_group(s: str, idx: int) -> tuple[str, int]:
    """Извлекает {...} с учётом произвольной вложенности."""
    while idx < len(s) and s[idx].isspace():
        idx += 1
    if idx >= len(s):
        return "", idx
    if s[idx] != "{":
        if s[idx] == "\\":
            m = re.match(r"\\[a-zA-Z]+", s[idx:])
            if m:
                return m.group(0), idx + len(m.group(0))
        m_tok = re.match(r"(?:C|G)_[a-zA-Z0-9_]+|pi\b|oo\b", s[idx:])
        if m_tok:
            return m_tok.group(0), idx + len(m_tok.group(0))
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
    r"""Рекурсивно преобразует \frac{a}{b}, включая производные \frac{d}{dx} и \frac{d^n}{dx^n}."""
    out: list[str] = []
    i = 0
    while i < len(s):
        if s.startswith(r"\frac", i) or s.startswith(r"\dfrac", i):
            cmd_len = 6 if s.startswith(r"\dfrac", i) else 5
            num, j = _extract_group(s, i + cmd_len)
            den, k = _extract_group(s, j)

            clean_num = num.replace(r"\differentialD", "d").replace(" ", "")
            clean_den = den.replace(r"\differentialD", "d").replace(" ", "")

            m1 = re.fullmatch(r"d", clean_num)
            m1_d = re.fullmatch(r"d([a-zA-Z])", clean_den)
            mn = re.fullmatch(r"d\^\{?(\d+)\}?", clean_num)
            mn_d = re.fullmatch(r"d([a-zA-Z])\^\{?(\d+)\}?", clean_den)

            if (m1 and m1_d) or (mn and mn_d and mn.group(1) == mn_d.group(2)):
                var = m1_d.group(1) if m1 else mn_d.group(1)
                order = 1 if m1 else int(mn.group(1))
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
    s = re.sub(r"\{\s*\}\s*(?=[\^_])", "", s)
    out: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "^":
            exp_body, k = _extract_group(s, i + 1)
            clean_exp = exp_body.strip()
            while clean_exp.startswith("^"):
                inner, rest_idx = _extract_group(clean_exp, 1)
                if clean_exp[rest_idx:].strip():
                    break
                clean_exp = inner.strip()

            if clean_exp in (r"\top", r"\mathrm{T}", r"\mathsf{T}", r"\intercal"):
                out.append(".T")
            elif clean_exp in (r"\dagger", r"\dag", r"\mathrm{H}"):
                out.append(".H")
            else:
                exp_c = _replace_powers(clean_exp)
                out.append(f"**({exp_c})")
            i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_matrices(s: str) -> str:
    r"""Преобразует LaTeX-матрицы (\begin{pmatrix}...\end{pmatrix} и др.) в sp.Matrix."""
    pattern = re.compile(
        r"\\begin\{((?:p|b|B|v|V|small)?)matrix\}((?:(?!\\begin\{(?:p|b|B|v|V|small)?matrix\}).)*?)\\end\{\1matrix\}",
        re.DOTALL,
    )

    def _convert(m: re.Match[str]) -> str:
        env = m.group(1) or ""
        body = m.group(2).strip()
        raw_rows = re.split(r"\\\\(?:\[[^\]]*\])?|\\cr\b", body)
        py_rows: list[str] = []
        for idx, row in enumerate(raw_rows):
            if not row.strip():
                if idx == len(raw_rows) - 1:
                    continue
                raise ValueError("Обнаружена пустая строка в матрице")
            cells = [c.strip() for c in row.split("&")]
            if any(not c for c in cells):
                raise ValueError("Заполните все ячейки матрицы")
            py_rows.append("[" + ", ".join(f"({c})" for c in cells) + "]")
        if not py_rows:
            raise ValueError("Пустая матрица")
        mat_str = f"Matrix([{', '.join(py_rows)}])"
        if env == "v":
            return f" det({mat_str})"
        if env == "V":
            return f" norm({mat_str})"
        return f" ({mat_str})"

    while pattern.search(s):
        s = pattern.sub(_convert, s)
    return s


def _replace_abs(s: str) -> str:
    s = s.replace(r"\left|", "ABS_OPEN(").replace(r"\right|", ")")
    s = re.sub(r"ABS_OPEN\(", "Abs(", s)
    while "|" in s:
        p1 = s.find("|")
        p2 = s.find("|", p1 + 1)
        if p2 == -1:
            break
        s = s[:p1] + f"Abs({s[p1+1:p2]})" + s[p2 + 1 :]
    return s

def _find_top_level_diff(rest: str) -> re.Match[str] | None:
    """Ищет дифференциал d<var> вне скобок (поддерживает x, x_1, G_theta, G_theta_{0})."""
    diff_pat = re.compile(
        r"(?:\\[ ,;!:]|\s)*"
        r"(?<![a-zA-Z_\\])d\s*"
        r"(G_[a-zA-Z]+(?:_\{[a-zA-Z0-9]+\}|_[a-zA-Z0-9])?|"
        r"[a-zA-Z](?:_\{[a-zA-Z0-9]+\}|_[a-zA-Z0-9])?)"
        r"(?![a-zA-Z0-9_])"
    )
    depth_brace = 0
    depth_paren = 0
    depths: list[tuple[int, int]] = []
    for ch in rest:
        depths.append((depth_brace, depth_paren))
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)

    for m in diff_pat.finditer(rest):
        d_pos = m.start()
        while d_pos < m.end() and rest[d_pos] != "d":
            d_pos += 1
        if d_pos < len(depths) and depths[d_pos] == (0, 0):
            return m
    return None

def _extract_operator_body(text: str, start: int) -> tuple[str, int]:
    """Извлекает тело оператора (\\lim, \\sum, \\prod) до верхнеуровневого +, -, запятой или закрывающей скобки."""
    i = start
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    body_start = i

    if i < n and text[i] in "+-":
        i += 1

    depth_brace = 0
    depth_paren = 0
    depth_bracket = 0

    while i < n:
        ch = text[i]
        if ch == "\\":
            m = re.match(r"\\[a-zA-Z]+|\\.", text[i:])
            i += len(m.group(0)) if m else 1
            continue
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            if depth_brace == 0:
                break
            depth_brace -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            if depth_paren == 0:
                break
            depth_paren -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            if depth_bracket == 0:
                break
            depth_bracket -= 1
        elif depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
            if ch in ",;=":
                break
            if ch in "+-":
                prev = text[body_start:i].rstrip()
                if prev and prev[-1] not in "^*/(":
                    break
        i += 1

    return text[body_start:i].strip(), i

def _replace_integrals_and_limits(s: str) -> str:
    def convert_int(text: str) -> str:
        idx = text.find(r"\int")
        if idx == -1:
            return text
        j = idx + 4
        lo = hi = None
        while j < len(text) and text[j].isspace():
            j += 1
        if text.startswith(r"\limits", j):
            j += 7
        elif text.startswith(r"\nolimits", j):
            j += 9
        for _ in range(2):
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] == "_" and lo is None:
                lo, j = _extract_group(text, j + 1)
            elif j < len(text) and text[j] == "^" and hi is None:
                hi, j = _extract_group(text, j + 1)
            else:
                break
        rest = text[j:]
        m_dx = _find_top_level_diff(rest)
        if not m_dx:
            return text
        integrand = rest[: m_dx.start()].strip() or "1"
        var = m_dx.group(1)
        after = rest[m_dx.end() :]
        if lo is not None and hi is not None:
            rep = f"integrate(({integrand}), ({var}, ({lo}), ({hi})))"
        else:
            rep = f"integrate(({integrand}), {var})"
        return text[:idx] + rep + convert_int(after)

    s = convert_int(s)

    def convert_ops(text: str) -> str:
        # Пределы (\lim)
        search_pos = 0
        while True:
            m_lim = re.search(r"\\lim(?![a-zA-Z])", text[search_pos:])
            if not m_lim:
                break
            idx = search_pos + m_lim.start()
            j = search_pos + m_lim.end()
            while j < len(text) and text[j].isspace():
                j += 1
            if text.startswith(r"\limits", j):
                j += 7
            elif text.startswith(r"\nolimits", j):
                j += 9
            while j < len(text) and text[j].isspace():
                j += 1
            if j >= len(text) or text[j] != "_":
                search_pos = j
                continue
            sub, k = _extract_group(text, j + 1)
            m_to = re.split(r"\\to|\\rightarrow|->", sub)
            if len(m_to) != 2:
                search_pos = k
                continue
            var = m_to[0].strip()
            pt = m_to[1].strip()
            body_raw, end_idx = _extract_operator_body(text, k)
            body_conv = convert_ops(body_raw)
            rep = f"limit(({body_conv}), {var}, ({pt}))"
            text = text[:idx] + rep + text[end_idx:]
            search_pos = idx + len(rep)

        # Суммы (\sum) и произведения (\prod)
        for cmd, fn_name in ((r"\sum", "summation"), (r"\prod", "product")):
            search_pos = 0
            while True:
                m_op = re.search(re.escape(cmd) + r"(?![a-zA-Z])", text[search_pos:])
                if not m_op:
                    break
                idx = search_pos + m_op.start()
                j = search_pos + m_op.end()
                lo = hi = None
                while j < len(text) and text[j].isspace():
                    j += 1
                if text.startswith(r"\limits", j):
                    j += 7
                elif text.startswith(r"\nolimits", j):
                    j += 9
                for _ in range(2):
                    while j < len(text) and text[j].isspace():
                        j += 1
                    if j < len(text) and text[j] == "_" and lo is None:
                        lo, j = _extract_group(text, j + 1)
                    elif j < len(text) and text[j] == "^" and hi is None:
                        hi, j = _extract_group(text, j + 1)
                    else:
                        break
                if not (lo and hi and "=" in lo):
                    search_pos = j
                    continue
                var, start_v = lo.split("=", 1)
                body_raw, end_idx = _extract_operator_body(text, j)
                body_conv = convert_ops(body_raw)
                rep = f"{fn_name}(({body_conv}), ({var.strip()}, ({start_v.strip()}), ({hi})))"
                text = text[:idx] + rep + text[end_idx:]
                search_pos = idx + len(rep)

        return text

    return convert_ops(s)


def _apply_implicit_multiplication(s: str) -> str:
    """Нормализует неявное умножение: )(... -> )*(..., )2 -> )*2, A.T B -> A.T*B, x eye(2) -> x*eye(2), x2 -> x*2."""
    s = re.sub(r"\)\s*(?=[a-zA-Z0-9(])", ")*", s)
    s = re.sub(r"\.([TH])\s*(?=[a-zA-Z0-9(])", r".\1*", s)

    s = re.sub(r"\b(C_[a-zA-Z0-9_]+|G_[a-zA-Z0-9_]+|[a-zA-Z]_[a-zA-Z0-9]+)\s*\(", r"\1*(", s)
    s = re.sub(r"\b(C_[a-zA-Z0-9_]+|G_[a-zA-Z0-9_]+|[a-zA-Z]_[a-zA-Z0-9]+)\s+(\d)", r"\1*\2", s)

    # Переменная или число перед вызовом функции через пробел: x eye(2) -> x*eye(2)
    def _mul_before_func_call(m: re.Match[str]) -> str:
        left, fn = m.group(1), m.group(2)
        if left in _KNOWN_FUNCS:
            return m.group(0)
        if fn in _KNOWN_FUNCS:
            return f"{left}*{fn}("
        return m.group(0)

    s = re.sub(r"\b([a-zA-Z0-9_]+)\s+([a-zA-Z][a-zA-Z0-9_]*)\s*\(", _mul_before_func_call, s)

    # Переменная или число перед матрицей в скобках: x (Matrix(...)) -> x*(Matrix(...))
    def _mul_before_matrix(m: re.Match[str]) -> str:
        left = m.group(1)
        if left in _KNOWN_FUNCS:
            return m.group(0)
        return f"{left}*(Matrix("

    s = re.sub(r"\b([a-zA-Z0-9_]+)\s*\(\s*Matrix\(", _mul_before_matrix, s)

    def _split_sym_num(m: re.Match[str]) -> str:
        letters, digits = m.group(1), m.group(2)
        full = m.group(0)
        if full in _KNOWN_FUNCS:
            return full
        if letters in _KNOWN_FUNCS:
            return f"{letters} {digits}"
        return f"{letters}*{digits}"

    s = re.sub(r"(?<![0-9._a-zA-Z])([a-zA-Z]+)(\d+)", _split_sym_num, s)

    def _mul_sym_space_num(m: re.Match[str]) -> str:
        ident, digits = m.group(1), m.group(2)
        if ident in _KNOWN_FUNCS:
            return m.group(0)
        return f"{ident}*{digits}"

    s = re.sub(r"(?<![0-9._a-zA-Z])([a-zA-Z]+)\s+(\d+)", _mul_sym_space_num, s)
    return s


def _var_to_latex(var_name: str) -> str:
    """Форматирует внутренние имена переменных (x_1, G_lambda, G_omega_0) в LaTeX."""
    if var_name.startswith("G_"):
        parts = var_name.split("_")
        g_ltx = _GREEK_BY_NAME.get(parts[1], parts[1]) if len(parts) > 1 else var_name
        if len(parts) > 2:
            sub = "_".join(parts[2:])
            return f"{g_ltx}_{{{sub}}}"
        return g_ltx
    if "_" in var_name and not var_name.startswith("C_"):
        base, sub = var_name.split("_", 1)
        return f"{base}_{{{sub}}}"
    return var_name


def _natural_var_key(name: str) -> tuple[int, str, int, str]:
    if name.startswith("G_"):
        parts = name.split("_")
        base = parts[1] if len(parts) > 1 else name
        sub = "_".join(parts[2:]) if len(parts) > 2 else ""
        if sub.isdigit():
            return (5, base, int(sub), "")
        return (5, base, -1 if not sub else 10**9, sub)
    base, _, sub = name.partition("_")
    priority_map = {"x": 0, "y": 1, "z": 2, "t": 3}
    p = priority_map.get(base, 10)
    if sub.isdigit():
        return (p, base, int(sub), "")
    return (p, base, -1 if not sub else 10**9, sub)


# ---------- Матричные и векторные функции для SymPy ----------
def _mat_det(a: Any) -> sp.Expr:
    if not isinstance(a, sp.MatrixBase) or not a.is_square:
        raise ValueError("Определитель (det) вычисляется только для квадратной матрицы")
    return a.det()


def _mat_trace(a: Any) -> sp.Expr:
    if not isinstance(a, sp.MatrixBase) or not a.is_square:
        raise ValueError("След (tr) вычисляется только для квадратной матрицы")
    return a.trace()


def _mat_inv(a: Any) -> sp.Matrix:
    if not isinstance(a, sp.MatrixBase) or not a.is_square:
        raise ValueError("Обратная матрица (inv) существует только для квадратной матрицы")
    return a.inv()


def _mat_transpose(a: Any) -> Any:
    return a.T if isinstance(a, sp.MatrixBase) else sp.transpose(a)


def _mat_adjoint(a: Any) -> Any:
    return a.H if isinstance(a, sp.MatrixBase) else sp.conjugate(a)


def _mat_rank(a: Any) -> sp.Integer:
    if not isinstance(a, sp.MatrixBase):
        raise ValueError("Ранг (rank) вычисляется только для матрицы")
    return sp.Integer(a.rank())


def _mat_rref(a: Any) -> sp.Matrix:
    if not isinstance(a, sp.MatrixBase):
        raise ValueError("rref применяется только к матрице")
    return a.rref()[0]


def _mat_eig(a: Any) -> sp.Matrix:
    if not isinstance(a, sp.MatrixBase) or not a.is_square:
        raise ValueError("Собственные значения (eig) определены только для квадратной матрицы")
    vals = [val for val, mult in a.eigenvals().items() for _ in range(mult)]
    return sp.Matrix(vals)


def _mat_eye(n: Any) -> sp.Matrix:
    return sp.eye(int(n))


def _mat_zeros(r: Any, c: Any = None) -> sp.Matrix:
    return sp.zeros(int(r), int(c) if c is not None else int(r))


def _mat_comm(a: Any, b: Any) -> Any:
    return a * b - b * a


def _mat_anticomm(a: Any, b: Any) -> Any:
    return a * b + b * a


def _vec_dot(u: Any, v: Any) -> sp.Expr:
    if not isinstance(u, sp.MatrixBase) or not isinstance(v, sp.MatrixBase):
        raise ValueError("Скалярное произведение (dot) требует два вектора")
    if len(u) != len(v):
        raise ValueError(f"Несовместимые длины векторов для dot: {len(u)} и {len(v)}")
    return u.dot(v)


def _vec_cross(u: Any, v: Any) -> sp.Matrix:
    if not isinstance(u, sp.MatrixBase) or not isinstance(v, sp.MatrixBase):
        raise ValueError("Векторное произведение (cross) требует два 3D-вектора")
    if len(u) != 3 or len(v) != 3:
        raise ValueError("Векторное произведение (cross) определено для 3D-векторов длины 3")
    u3 = sp.Matrix([u[0], u[1], u[2]])
    v3 = sp.Matrix([v[0], v[1], v[2]])
    return u3.cross(v3)


def _safe_norm(a: Any) -> sp.Expr:
    if isinstance(a, sp.MatrixBase):
        return a.norm()
    return sp.Abs(a)


def _safe_abs(a: Any) -> sp.Expr:
    if isinstance(a, sp.MatrixBase):
        return a.det() if a.is_square else a.norm()
    return sp.Abs(a)


def _safe_exp(a: Any) -> Any:
    if isinstance(a, sp.MatrixBase):
        return a.exp()
    return sp.exp(a)


def _safe_simplify(expr: sp.Basic) -> sp.Basic:
    try:
        return sp.simplify(expr)
    except Exception:
        return expr


def _format_convergence_cond(cond: sp.Basic, constants_by_id: dict[str, dict[str, Any]]) -> str:
    try:
        cond = sp.simplify(cond)
    except Exception:
        pass
    if isinstance(cond, sp.core.relational.Relational):
        lhs, rhs = cond.lhs, cond.rhs
        if isinstance(lhs, sp.Mul) and lhs.args[0].is_Number and lhs.args[0].is_positive:
            c = lhs.args[0]
            cond = cond.func(lhs / c, rhs / c)

    s = str(cond)
    s = re.sub(
        r"\bC_([a-zA-Z0-9_]+)\b",
        lambda m: constants_by_id.get(m.group(1), {}).get("symbol_text", m.group(1)),
        s,
    )

    def _rep_greek(m: re.Match[str]) -> str:
        parts = m.group(1).split("_")
        base = _GREEK_UNICODE.get(parts[0], parts[0])
        return f"{base}_{'_'.join(parts[1:])}" if len(parts) > 1 else base

    s = re.sub(r"\bG_([a-zA-Z0-9_]+)\b", _rep_greek, s)
    s = re.sub(r"\bNe\(([^,()]+),\s*([^()]+)\)", r"\1 ≠ \2", s)

    while "Abs(" in s:
        idx = s.find("Abs(")
        depth = 0
        end = -1
        for p in range(idx + 3, len(s)):
            if s[p] == "(":
                depth += 1
            elif s[p] == ")":
                depth -= 1
                if depth == 0:
                    end = p
                    break
        if end == -1:
            break
        s = s[:idx] + f"|{s[idx + 4 : end]}|" + s[end + 1 :]

    s = re.sub(r"\bre\(", "Re(", s)
    s = re.sub(r"\bim\(", "Im(", s)
    s = re.sub(r"\bpi\b", "π", s)
    s = s.replace("<=", "≤").replace(">=", "≥").replace(" & ", " и ").replace(" | ", " или ")
    s = s.replace("**", "^")
    return s

def _split_top_level_eq(text: str) -> tuple[str, str] | None:
    """Разбивает выражение по первому '=' вне фигурных/круглых/квадратных скобок."""
    depth_brace = 0
    depth_paren = 0
    depth_bracket = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif ch == "=" and depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if prev_ch in (":", "<", ">", "!", "=") or next_ch == "=":
                i += 1
                continue
            return text[:i], text[i + 1 :]
        i += 1
    return None

_LEIBNIZ_OP_RE = re.compile(
    r"\\d?frac\{\s*(?:\\differentialD|\\mathrm\{d\}|d)(?:\^\s*\{?(\d+)\}?)?\s*\}"
    r"\{\s*(?:\\differentialD|\\mathrm\{d\}|d)\s*([a-zA-Z])(?:\^\s*\{?(\d+)\}?)?\s*\}"
    r"\s*(?:\\left)?\(\s*([a-zA-Z])(?:\s*(?:\\left)?\(\s*\2\s*(?:\\right)?\))?\s*(?:\\right)?\)"
)

_LEIBNIZ_FRAC_RE = re.compile(
    r"\\d?frac\{\s*(?:\\differentialD|\\mathrm\{d\}|d)(?:\^\s*\{?(\d+)\}?)?\s*([a-zA-Z])\s*\}"
    r"\{\s*(?:\\differentialD|\\mathrm\{d\}|d)\s*([a-zA-Z])(?:\^\s*\{?(\d+)\}?)?\s*\}"
)


def _normalize_ode_primes(s: str) -> str:
    """Приводит все LaTeX/MathLive-записи штрихов производной к ASCII ', '', '''."""
    s = s.replace("\u2034", "'''").replace("\u2033", "''").replace("\u2032", "'")
    s = re.sub(r"\^\{\s*(?:\\tripleprime|\\prime\s*\\prime\s*\\prime)\s*\}", "'''", s)
    s = re.sub(r"\^\{\s*(?:\\doubleprime|\\prime\s*\\prime)\s*\}", "''", s)
    s = re.sub(r"\^\{\s*\\prime\s*\}", "'", s)
    s = re.sub(r"\^\s*\\tripleprime(?![a-zA-Z])", "'''", s)
    s = re.sub(r"\^\s*\\doubleprime(?![a-zA-Z])", "''", s)
    s = re.sub(r"\^\s*\\prime(?![a-zA-Z])", "'", s)
    s = re.sub(r"\\tripleprime(?![a-zA-Z])", "'''", s)
    s = re.sub(r"\\doubleprime(?![a-zA-Z])", "''", s)
    s = re.sub(r"\\prime(?![a-zA-Z])", "'", s)
    s = re.sub(r'([a-zA-Z])\s*"', r"\1''", s)
    s = re.sub(r"'\s+'", "''", s)
    s = re.sub(r"'\s+'", "''", s)
    return s

class PhysMathEngine:
    """Локальное математическое ядро на SymPy + NumPy."""

    def __init__(self, constants_list: list[dict[str, Any]]):
        self.constants_by_id: dict[str, dict[str, Any]] = {}
        self._var_exact_cache: dict[str, tuple[str, sp.Basic, dict[sp.Symbol, str]]] = {}
        self._sol_exact_cache: dict[str, sp.Basic] = {}
        self.set_constants(constants_list)

    def set_constants(self, constants_list: list[dict[str, Any]]) -> None:
        self.constants_by_id = {c["id"]: c for c in constants_list}

    # ---------- Препроцессинг LaTeX → SymPy ----------
    @staticmethod
    def _strip_empty_scripts(latex: str) -> str:
        """Удаляет пустые нижние/верхние индексы после случайного нажатия Shift+- или ^."""
        s = re.sub(r"_\{\s*(?:\\placeholder(?:\{\})?)?\s*\}", "", latex)
        s = re.sub(r"\^\{\s*(?:\\placeholder(?:\{\})?)?\s*\}", "", s)
        s = re.sub(r"_\\placeholder(?:\{\})?", "", s)
        s = re.sub(r"\^\\placeholder(?:\{\})?", "", s)
        return s

    @staticmethod
    def _replace_greek_letters(s: str) -> str:
        for name, cmd in _GREEK_LETTERS:
            s = re.sub(re.escape(cmd) + r"(?![a-zA-Z])(?=_)", f" G_{name}", s)
            s = re.sub(re.escape(cmd) + r"(?![a-zA-Z_])", f" G_{name} ", s)
        return s

    @staticmethod
    def _populate_sym_map(expr: sp.Basic, sym_map: dict[sp.Symbol, str]) -> None:
        for sym in expr.free_symbols:
            if sym in sym_map:
                continue
            name = str(sym)
            if name.startswith("G_") or ("_" in name and not name.startswith("C_")):
                sym_map[sym] = _var_to_latex(name)

    def _replace_constants_in_latex(self, latex: str) -> tuple[str, list[str]]:
        """Заменяет LaTeX-записи физических констант на C_<id>, не затрагивая LaTeX-команды и служебные теги."""
        used_ids: list[str] = []
        protected_re = re.compile(
            r"\\(?:begin|end|operatorname)\{[^}]*\}"
            r"|\\mathrm\{[TH]\}"
            r"|\bC_[a-zA-Z0-9_]+\b"
        )

        ordered = sorted(
            self.constants_by_id.values(),
            key=lambda c: len(c.get("symbol_latex", "")),
            reverse=True,
        )

        s = latex
        for const in ordered:
            cid = const["id"]
            token = f"C_{cid}"
            raw_ltx = const.get("symbol_latex", "").strip()
            if not raw_ltx:
                continue
            no_mathrm = re.sub(r"\\mathrm\{([a-zA-Z0-9]+)\}", r"\1", raw_ltx)
            variants = {
                raw_ltx,
                re.sub(r"_\{([a-zA-Z0-9])\}", r"_\1", raw_ltx),
                re.sub(r"_([a-zA-Z0-9])(?![a-zA-Z0-9_])", r"_{\1}", raw_ltx),
                re.sub(r"_\{(\\mathrm\{[a-zA-Z0-9]+\})\}", r"_\1", raw_ltx),
                re.sub(r"\\mathrm\{([a-zA-Z0-9])\}", r"\\mathrm \1", raw_ltx),
                no_mathrm,
                re.sub(r"_\{([a-zA-Z0-9])\}", r"_\1", no_mathrm),
                re.sub(r"_([a-zA-Z0-9])(?![a-zA-Z0-9_])", r"_{\1}", no_mathrm),
            }

            for v in sorted((x for x in variants if x), key=len, reverse=True):
                esc = re.escape(v)
                prefix = "" if v[0] == "\\" else r"(?<![a-zA-Z_\\])"

                last = v[-1]
                if last.isalpha():
                    suffix = r"(?![a-zA-Z_])"
                elif last.isdigit():
                    suffix = r"(?![0-9_])"
                else:
                    suffix = r"(?!_)"

                pat = re.compile(prefix + esc + suffix)

                replaced_here = False
                parts: list[str] = []
                pos = 0
                for m_skip in protected_re.finditer(s):
                    chunk = s[pos : m_skip.start()]
                    if chunk:
                        new_chunk, cnt = pat.subn(f" {token} ", chunk)
                        if cnt:
                            replaced_here = True
                        parts.append(new_chunk)
                    parts.append(m_skip.group(0))
                    pos = m_skip.end()
                tail = s[pos:]
                if tail:
                    new_tail, cnt = pat.subn(f" {token} ", tail)
                    if cnt:
                        replaced_here = True
                    parts.append(new_tail)
                s = "".join(parts)

                if replaced_here and cid not in used_ids:
                    used_ids.append(cid)

        return s, used_ids

    def latex_to_sympy_str(self, latex: str) -> tuple[str, list[str], set[str]]:
        s = self._strip_empty_scripts(latex).strip()
        if not s:
            raise ValueError("Пустое выражение")
        if r"\placeholder" in s:
            raise ValueError("Заполните все пустые поля в формуле")

        s, used_consts = self._replace_constants_in_latex(s)
        s = re.sub(r"\\pi(?![a-zA-Z_])", " pi ", s)
        s = self._replace_greek_letters(s)

        # Нормализация команд MathLive (не затрагивая разделитель строк \\ в матрицах)
        s = s.replace(r"\left(", "(").replace(r"\right)", ")")
        s = s.replace(r"\left[", "(").replace(r"\right]", ")")
        s = s.replace(r"\exponentialE", " e ")
        s = s.replace(r"\imaginaryI", " i ")
        s = s.replace(r"\differentialD", "d")
        s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
        s = re.sub(r"(?<!\\)\\[,;!:]", " ", s)
        s = s.replace(r"\qquad", " ").replace(r"\quad", " ")
        s = s.replace(r"\infty", " oo ")

        s = re.sub(r"\\mathrm\{e\}", " e ", s)
        s = re.sub(r"\\mathrm\{i\}", " i ", s)
        s = re.sub(r"\\mathrm\{d\}", "d", s)
        s = re.sub(r"\\mathrm\{(?!T\b|H\b)([a-zA-Z]+)\}", r"\1", s)

        # Абсолютная величина, интегралы/пределы/суммы, дроби, корни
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
                s = s[:idx] + f" log(({arg}), ({base})) " + s[k + consumed :]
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
            (r"\det", "det"),
        ]
        for ltx_fn, py_fn in fn_map:
            s = s.replace(ltx_fn, f" {py_fn}")

        s = re.sub(r"\\operatorname\{([a-zA-Z_]+)\}", r" \1", s)

        # Нижние индексы переменных (греческие и латинские): \omega_{0}, x_{1}, v_0
        s = re.sub(r"\bG_([a-zA-Z]+)_\{([a-zA-Z0-9]+)\}", r"G_\1_\2 ", s)
        s = re.sub(r"\bG_([a-zA-Z]+)_([a-zA-Z0-9])(?![a-zA-Z0-9_])", r"G_\1_\2 ", s)
        s = re.sub(r"(?<![a-zA-Z_\\])(?!C_|G_)([a-zA-Z])_\{([a-zA-Z0-9]+)\}", r"\1_\2 ", s)
        s = re.sub(r"(?<![a-zA-Z_\\])(?!C_|G_)([a-zA-Z])_([a-zA-Z0-9])(?![a-zA-Z0-9_])", r"\1_\2 ", s)

        # Факториал
        s = re.sub(r"(\([^()]+\)|[a-zA-Z0-9_]+)\s*!", r"factorial(\1)", s)

        # Степени (включая ^\top, ^\dagger) и матрицы
        s = _replace_powers(s)
        s = re.sub(r"\\mathrm\{([TH])\}", r"\1", s)
        s = _replace_matrices(s)
        s = s.replace("{", "(").replace("}", ")")
        s = _apply_implicit_multiplication(s)

        bound_vars: set[str] = set()
        for m in re.finditer(r"\b(?:diff|integrate|limit|series|summation|product)\s*\([^,]+,\s*\(?([a-zA-Z]\w*)", s):
            bound_vars.add(m.group(1))

        return s, used_consts, bound_vars

    def _exact_numeric_constant(self, const: dict[str, Any], unit_system: str) -> sp.Expr | None:
        r"""Возвращает точное значение константы (для \hbar использует точное h / (2*pi))."""
        raw_val = const["si_value"] if unit_system == "SI" else const["cgs_value"]
        if raw_val is None:
            return None

        if const["id"] == "hbar" or const.get("symbol_latex", "").strip() == r"\hbar":
            h_const = self.constants_by_id.get("h") or next(
                (c for c in self.constants_by_id.values() if c.get("symbol_text") == "h"),
                None,
            )
            if h_const:
                h_raw = h_const["si_value"] if unit_system == "SI" else h_const["cgs_value"]
                if h_raw is not None:
                    return sp.Rational(str(h_raw)) / (2 * sp.pi)

        return sp.Rational(str(raw_val))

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

        def _smart_integrate(*args: Any, **kwargs: Any) -> sp.Basic:
            if args:
                integrand = sp.sympify(args[0])
                bound_syms: set[sp.Symbol] = set()
                for lim in args[1:]:
                    if isinstance(lim, tuple) and lim:
                        bound_syms.add(lim[0])
                    elif isinstance(lim, sp.Symbol):
                        bound_syms.add(lim)

                seen_denoms: set[str] = set()
                nonzero_parts: list[str] = []
                for node in sp.preorder_traversal(integrand):
                    if isinstance(node, sp.Pow) and node.exp.is_number and node.exp < 0:
                        base = node.base
                        if (
                            base.free_symbols
                            and not (base.free_symbols & bound_syms)
                            and not all(str(s).startswith("C_") for s in base.free_symbols)
                        ):
                            txt = _format_convergence_cond(base, self.constants_by_id)
                            if txt not in seen_denoms:
                                seen_denoms.add(txt)
                                nonzero_parts.append(f"{txt} ≠ 0")
                if nonzero_parts:
                    msg = f"Ограничение ОДЗ: {', '.join(nonzero_parts)}"
                    if msg not in warnings:
                        warnings.append(msg)

            try:
                res = sp.integrate(*args, conds="separate", **kwargs)
            except ValueError:
                return sp.integrate(*args, conds="none", **kwargs)

            if isinstance(res, tuple) and len(res) == 2:
                val, cond = res
                if cond is sp.S.false or cond is False:
                    msg = "Интеграл расходится при данных параметрах."
                    if msg not in warnings:
                        warnings.append(msg)
                elif cond is not sp.S.true and cond is not True:
                    cond_txt = _format_convergence_cond(cond, self.constants_by_id)
                    msg = f"Условие сходимости интеграла: {cond_txt}"
                    if msg not in warnings:
                        warnings.append(msg)
                return val
            return res

        local_dict: dict[str, Any] = {
            "pi": sp.pi,
            "e": sp.E,
            "i": sp.I,
            "E": sp.Symbol("E"),
            "I": sp.Symbol("I"),
            "N": sp.Symbol("N"),
            "O": sp.Symbol("O"),
            "S": sp.Symbol("S"),
            "Q": sp.Symbol("Q"),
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
            "exp": _safe_exp,
            "log": sp.log,
            "ln": sp.log,
            "log10": lambda a: sp.log(a, 10),
            "sqrt": sp.sqrt,
            "Abs": _safe_abs,
            "factorial": sp.factorial,
            "diff": sp.diff,
            "integrate": _smart_integrate,
            "limit": sp.limit,
            "summation": sp.summation,
            "product": sp.product,
            "taylor": lambda expr, x, x0=0, n=5: sp.series(expr, x, x0, int(n)).removeO(),
            "Matrix": sp.Matrix,
            "det": _mat_det,
            "tr": _mat_trace,
            "trace": _mat_trace,
            "inv": _mat_inv,
            "transpose": _mat_transpose,
            "adjoint": _mat_adjoint,
            "dagger": _mat_adjoint,
            "eye": _mat_eye,
            "zeros": _mat_zeros,
            "rank": _mat_rank,
            "rref": _mat_rref,
            "eig": _mat_eig,
            "comm": _mat_comm,
            "anticomm": _mat_anticomm,
            "dot": _vec_dot,
            "cross": _vec_cross,
            "norm": _safe_norm,
        }

        for cid in used_consts:
            c = self.constants_by_id.get(cid)
            if not c:
                continue
            token = f"C_{cid}"
            sym = sp.Symbol(token, real=True, positive=True)
            symbol_latex_map[sym] = c["symbol_latex"]

            if eval_mode == "NUMERIC":
                exact_val = self._exact_numeric_constant(c, unit_system)
                if exact_val is None:
                    warnings.append(
                        f"Константа {c['symbol_text']} ({c['name_ru']}) не используется в системе СГС — оставлена символом."
                    )
                    local_dict[token] = sym
                else:
                    local_dict[token] = exact_val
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
        exclude_vars: set[str] | None = None,
    ) -> tuple[sp.Basic, dict[sp.Symbol, str], list[str]]:
        clean = latex.strip()
        if ans_latex and r"\mathrm{Ans}" in clean:
            clean = clean.replace(r"\mathrm{Ans}", f"({ans_latex})")
        elif ans_latex and "Ans" in clean:
            clean = clean.replace("Ans", f"({ans_latex})")

        sympy_str, used_consts, bound_vars = self.latex_to_sympy_str(clean)
        local_dict, sym_map, warnings = self._build_local_dict(
            unit_system, angle_mode, eval_mode, used_consts
        )

        # Загружаем сессионные переменные ДО parse_expr, чтобы работали матрицы (A^T, A^\dagger, det(A), A*B)
        skip = set(bound_vars) | (exclude_vars or set())
        if session_vars:
            for var_name, var_ltx in session_vars.items():
                if var_name in skip or not var_ltx:
                    continue
                if re.search(rf"\b{re.escape(var_name)}\b", sympy_str):
                    cached = self._var_exact_cache.get(var_name)
                    if cached and cached[0] == var_ltx:
                        local_dict[var_name] = cached[1]
                        sym_map.update(cached[2])
                        sympy_str = re.sub(rf"\b({re.escape(var_name)})\s*\(", r"\1*(", sympy_str)
                        continue
                    try:
                        v_expr, v_map, _ = self.parse_latex(
                            var_ltx, unit_system, angle_mode, eval_mode, None, ""
                        )
                        local_dict[var_name] = v_expr
                        sym_map.update(v_map)
                        sympy_str = re.sub(rf"\b({re.escape(var_name)})\s*\(", r"\1*(", sympy_str)
                    except Exception:
                        pass

        try:
            expr = parse_expr(sympy_str, local_dict=local_dict, transformations=TRANSFORMS) 
        except AttributeError as exc:
            if "'T'" in str(exc) or "'H'" in str(exc):
                raise ValueError(
                    "Операции транспонирования (ᵀ) и эрмитова сопряжения (†) применимы только к матрицам и векторам"
                ) from exc
            raise

        self._populate_sym_map(expr, sym_map)
        return expr, sym_map, warnings

    # ---------- Задел под Этап 2 (Графики и Погрешности) ----------
    def compile_callable(
        self,
        latex: str,
        var_names: list[str],
        unit_system: str = "SI",
        angle_mode: str = "RAD",
        session_vars: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Компилирует LaTeX-формулу в быструю NumPy-функцию для графиков и анализа погрешностей."""
        expr, sym_map, warnings = self.parse_latex(
            latex,
            unit_system=unit_system,
            angle_mode=angle_mode,
            eval_mode="NUMERIC",
            session_vars=session_vars,
            exclude_vars=set(var_names),
        )
        expr = expr.doit()
        syms = [sp.Symbol(v) for v in var_names]
        func = sp.lambdify(syms, expr, modules=["numpy"])
        return {
            "expr": expr,
            "symbols": syms,
            "func": func,
            "sym_map": sym_map,
            "warnings": warnings,
        }

    # ---------- Точное форматирование больших и малых чисел ----------
    @staticmethod
    def _sympy_real_to_decimal(val: sp.Expr, dps: int = 60) -> Decimal:
        if val == 0:
            return Decimal(0)
        fval = sp.N(val, dps)
        if fval == 0:
            return Decimal(0)
        with localcontext() as ctx:
            ctx.prec = dps + 20
            ctx.Emax = 10**9
            ctx.Emin = -(10**9)
            return Decimal(str(fval))

    @classmethod
    def _eval_to_decimals(cls, expr: sp.Expr, dps: int = 60) -> tuple[Decimal, Decimal] | None:
        if expr.has(sp.oo, -sp.oo, sp.zoo, sp.nan):
            return None
        fval = sp.N(expr, dps)
        if fval.has(sp.oo, -sp.oo, sp.zoo, sp.nan):
            return None
        re_f, im_f = fval.as_real_imag()
        re_d = cls._sympy_real_to_decimal(re_f, dps)
        im_d = Decimal(0) if expr.is_real is True else cls._sympy_real_to_decimal(im_f, dps)

        with localcontext() as ctx:
            ctx.prec = dps + 20
            ctx.Emax = 10**9
            ctx.Emin = -(10**9)
            noise_ratio = Decimal("1e-25")
            if im_d != 0 and re_d != 0 and abs(im_d) < abs(re_d) * noise_ratio:
                im_d = Decimal(0)
            if re_d != 0 and im_d != 0 and abs(re_d) < abs(im_d) * noise_ratio:
                re_d = Decimal(0)
        return re_d, im_d

    @staticmethod
    def _fmt_decimal(d: Decimal, precision: int, force_sci: bool = False) -> str:
        with localcontext() as ctx:
            ctx.prec = max(precision + 40, 80)
            ctx.Emax = 10**9
            ctx.Emin = -(10**9)

            if d.is_nan() or d.is_infinite():
                return str(d)
            if d == 0:
                return "0"

            sign = "-" if d < 0 else ""
            ad = abs(d)
            exp = ad.adjusted()
            min_fixed_exp = max(_SCI_LOWER_EXP, -precision)

            use_sci = force_sci or exp >= _SCI_UPPER_EXP or exp < min_fixed_exp
            if not use_sci:
                if exp >= 0:
                    q_exp = -precision
                else:
                    q_exp = min(-precision, exp - precision + 1)
                ad_q = ad.quantize(Decimal(1).scaleb(q_exp), rounding=ROUND_HALF_UP)
                if ad_q.adjusted() >= _SCI_UPPER_EXP:
                    use_sci = True
                    ad = ad_q
                    exp = ad.adjusted()
                else:
                    out = format(ad_q, "f").rstrip("0").rstrip(".") or "0"
                    return f"{sign}{out}"

            mant = ad.scaleb(-exp).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)
            if mant >= 10:
                mant = (mant / Decimal(10)).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)
                exp += 1
            mant_s = format(mant, "f").rstrip("0").rstrip(".")
            return f"{sign}{mant_s}e{exp}"

    @staticmethod
    def _sci_str_to_latex(s: str) -> str:
        if "e" not in s and "E" not in s:
            return s
        mant, exp_s = re.split(r"[eE]", s, maxsplit=1)
        exp_i = int(exp_s)
        if mant == "1":
            return f"10^{{{exp_i}}}"
        if mant == "-1":
            return f"-10^{{{exp_i}}}"
        return f"{mant} \\cdot 10^{{{exp_i}}}"

    @staticmethod
    def _decimal_str_to_rational(dec_str: str) -> sp.Rational | None:
        try:
            with localcontext() as ctx:
                ctx.prec = 100
                ctx.Emax = 10**9
                ctx.Emin = -(10**9)
                d = Decimal(dec_str)
            if not d.is_finite():
                return None
            sign, digits, exp = d.as_tuple()
            num = int("".join(str(x) for x in digits))
            if sign:
                num = -num
            if exp >= 0:
                return sp.Integer(num) * (sp.Integer(10) ** exp)
            return sp.Rational(num, 10 ** (-exp))
        except Exception:
            return None

    @classmethod
    def _check_exact_real(cls, expr: sp.Expr, dec_str: str) -> bool:
        if not dec_str or isinstance(expr, sp.Float) or expr.has(sp.Float):
            return False
        rat = cls._decimal_str_to_rational(dec_str)
        if rat is None:
            return False
        if isinstance(expr, (sp.Integer, sp.Rational)):
            return expr == rat
        if expr.is_rational:
            return _safe_simplify(expr - rat) == 0
        return False

    @classmethod
    def _check_exact_complex(cls, expr: sp.Expr, re_s: str, im_s: str, im_neg: bool) -> bool:
        if isinstance(expr, sp.Float) or expr.has(sp.Float):
            return False
        re_rat = cls._decimal_str_to_rational(re_s)
        im_rat = cls._decimal_str_to_rational(f"-{im_s}" if im_neg else im_s)
        if re_rat is None or im_rat is None:
            return False
        try:
            re_e, im_e = expr.as_real_imag()
            if (re_e.is_rational or isinstance(re_e, (sp.Integer, sp.Rational))) and (
                im_e.is_rational or isinstance(im_e, (sp.Integer, sp.Rational))
            ):
                return _safe_simplify(re_e - re_rat) == 0 and _safe_simplify(im_e - im_rat) == 0
        except Exception:
            pass
        return False

    @staticmethod
    def _has_huge_atom(expr: sp.Basic) -> bool:
        for atom in expr.atoms(sp.Integer, sp.Rational):
            if isinstance(atom, sp.Rational) and not atom.is_Integer:
                if abs(atom.p) >= _BIG_NUM_THRESHOLD or atom.q >= _BIG_NUM_THRESHOLD:
                    return True
            elif isinstance(atom, sp.Integer) and abs(atom) >= _BIG_NUM_THRESHOLD:
                return True
        return False

    @staticmethod
    def _compact_huge_atom(node: sp.Basic, precision: int) -> sp.Basic:
        if isinstance(node, sp.Rational) and not node.is_Integer:
            if abs(node.p) >= _BIG_NUM_THRESHOLD or node.q >= _BIG_NUM_THRESHOLD:
                return sp.N(node, precision + 1)
        elif isinstance(node, sp.Integer) and abs(node) >= _BIG_NUM_THRESHOLD:
            return sp.N(node, precision + 1)
        return node
    @classmethod
    def _compact_numeric_factors(cls, expr: sp.Basic, precision: int) -> sp.Basic:
        if isinstance(expr, sp.Add):
            return sp.Add(*(cls._compact_numeric_factors(arg, precision) for arg in expr.args))
        if isinstance(expr, sp.Mul) and cls._has_huge_atom(expr):
            num_args = [a for a in expr.args if not a.free_symbols]
            sym_args = [a for a in expr.args if a.free_symbols]
            if num_args and sym_args:
                num_val = sp.N(sp.Mul(*num_args), precision + 1)
                return num_val * sp.Mul(*(cls._compact_numeric_factors(a, precision) for a in sym_args))
            if num_args and not sym_args:
                return sp.N(expr, precision + 1)
        return expr.replace(
            lambda x: isinstance(x, (sp.Integer, sp.Rational)),
            lambda n: cls._compact_huge_atom(n, precision),
        )

    def format_result(
        self,
        expr: sp.Basic,
        sym_map: dict[sp.Symbol, str],
        precision: int = 4,
        angle_mode: str = "RAD",
    ) -> dict[str, Any]:
        simplified = _safe_simplify(expr.doit())
        self._populate_sym_map(simplified, sym_map)

        # Матрицы и векторы (1×1 автоматически сворачивается в скаляр)
        if isinstance(simplified, sp.MatrixBase):
            if simplified.shape == (1, 1):
                simplified = _safe_simplify(simplified[0, 0])
            else:
                display_mat = simplified.applyfunc(
                    lambda el: self._compact_numeric_factors(el, precision)
                )
                rows, cols = display_mat.shape
                exact_text = (
                    str(display_mat.tolist())
                    if rows * cols <= 4
                    else f"Матрица {rows}×{cols}"
                )
                return {
                    "exact_latex": sp.latex(display_mat, symbol_names=sym_map),
                    "exact_text": exact_text,
                    "decimal": "",
                    "is_decimal_exact": True,
                    "complex_polar": "",
                }

        dps = max(precision + 30, 60)
        decimal = ""
        complex_polar = ""
        is_decimal_exact = False
        exact_latex: str | None = None
        exact_text: str | None = None

        if not simplified.free_symbols:
            eval_pair = self._eval_to_decimals(simplified, dps)
            if eval_pair is not None:
                re_d, im_d = eval_pair
                if im_d == 0:
                    decimal = self._fmt_decimal(re_d, precision)
                    is_decimal_exact = self._check_exact_real(simplified, decimal)
                else:
                    re_s = self._fmt_decimal(re_d, precision)
                    im_s = self._fmt_decimal(abs(im_d), precision)
                    if re_d == 0:
                        decimal = f"{'-' if im_d < 0 else ''}{im_s}i"
                    else:
                        sign = "+" if im_d >= 0 else "-"
                        decimal = f"{re_s} {sign} {im_s}i"
                    is_decimal_exact = self._check_exact_complex(simplified, re_s, im_s, im_d < 0)

                    fval = sp.N(simplified, dps)
                    re_f, im_f = fval.as_real_imag()
                    r_d = self._sympy_real_to_decimal(sp.sqrt(re_f**2 + im_f**2), dps)
                    phi_expr = sp.atan2(im_f, re_f)
                    if angle_mode == "DEG":
                        phi_d = self._sympy_real_to_decimal(phi_expr * 180 / sp.pi, dps)
                        phi_s = self._fmt_decimal(phi_d, precision) + "°"
                    else:
                        phi_d = self._sympy_real_to_decimal(phi_expr, dps)
                        phi_s = self._fmt_decimal(phi_d, precision) + " рад"
                    r_s = self._fmt_decimal(r_d, precision)
                    complex_polar = f"{r_s} · exp(i · {phi_s})"

            if isinstance(simplified, sp.Integer) and abs(simplified) >= _BIG_NUM_THRESHOLD and decimal:
                exact_latex = self._sci_str_to_latex(decimal)
                exact_text = decimal
            elif isinstance(simplified, sp.Rational) and not simplified.is_Integer and decimal:
                p, q = int(simplified.p), int(simplified.q)
                if q >= _BIG_NUM_THRESHOLD or abs(p) >= _BIG_NUM_THRESHOLD:
                    if abs(p) <= 9999 and q >= _BIG_NUM_THRESHOLD:
                        q_d = self._sympy_real_to_decimal(sp.Integer(q), dps)
                        q_sci = self._fmt_decimal(q_d, precision, force_sci=True)
                        q_ltx = self._sci_str_to_latex(q_sci)
                        sign_prefix = "-" if p < 0 else ""
                        exact_latex = f"{sign_prefix}\\frac{{{abs(p)}}}{{{q_ltx}}}"
                        exact_text = f"{p}/{q_sci}"
                    else:
                        exact_latex = self._sci_str_to_latex(decimal)
                        exact_text = decimal
            elif decimal and self._has_huge_atom(simplified) and "i" not in decimal:
                exact_latex = self._sci_str_to_latex(decimal)
                exact_text = decimal

        if exact_latex is None:
            display_expr = simplified
            if simplified.free_symbols or self._has_huge_atom(simplified):
                display_expr = self._compact_numeric_factors(simplified, precision)
            exact_latex = sp.latex(display_expr, symbol_names=sym_map)
            exact_text = str(display_expr)

        return {
            "exact_latex": exact_latex,
            "exact_text": exact_text,
            "decimal": decimal,
            "is_decimal_exact": is_decimal_exact,
            "complex_polar": complex_polar,
        }

    # ---------- РЕЖИМ 1: КАЛЬКУЛЯТОР ----------
    def _parse_var_name(self, raw_lhs: str) -> str:
        lhs_py, _, _ = self.latex_to_sympy_str(raw_lhs)
        var_name = lhs_py.strip()
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", var_name):
            raise ValueError("Некорректное имя переменной слева от ':='")
        return var_name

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
        text = self._strip_empty_scripts(latex).strip()
        if not text:
            raise ValueError("Введите выражение")

        # 1. Присваивание переменной или матрицы: H := ..., L := 0.45, \omega_{0} := 10
        if ":=" in text or r"\coloneqq" in text:
            sep = ":=" if ":=" in text else r"\coloneqq"
            lhs, rhs = text.split(sep, 1)
            var_name = self._parse_var_name(lhs)
            expr, sym_map, warnings = self.parse_latex(
                rhs, unit_system, angle_mode, eval_mode, session_vars, ans_latex
            )
            simplified = _safe_simplify(expr.doit())
            if isinstance(simplified, sp.MatrixBase) and simplified.shape == (1, 1):
                simplified = _safe_simplify(simplified[0, 0])
            fmt = self.format_result(simplified, sym_map, precision, angle_mode)
            if not any(str(s).startswith("C_") for s in simplified.free_symbols):
                self._var_exact_cache[var_name] = (fmt["exact_latex"], simplified, dict(sym_map))
            else:
                self._var_exact_cache.pop(var_name, None)
            return {
                **fmt,
                "is_equality": False,
                "is_identity": None,
                "solve_var": "",
                "warnings": warnings,
                "assigned_var": {"name": var_name, "latex": fmt["exact_latex"]},
            }

        # 2. Знак равенства '=' в классическом режиме -> проверка тождества
        eq_parts = _split_top_level_eq(text)
        if eq_parts is not None:
            lhs_s, rhs_s = eq_parts
            lhs_e, map_l, w1 = self.parse_latex(
                lhs_s, unit_system, angle_mode, eval_mode, session_vars, ans_latex
            )
            rhs_e, map_r, w2 = self.parse_latex(
                rhs_s, unit_system, angle_mode, eval_mode, session_vars, ans_latex
            )
            sym_map = {**map_l, **map_r}
            if isinstance(lhs_e, sp.MatrixBase) and rhs_e == 0:
                rhs_e = sp.zeros(*lhs_e.shape)
            elif isinstance(rhs_e, sp.MatrixBase) and lhs_e == 0:
                lhs_e = sp.zeros(*rhs_e.shape)

            diff_expr = _safe_simplify((lhs_e - rhs_e).doit())
            if isinstance(diff_expr, sp.MatrixBase):
                is_id = all(_safe_simplify(el) == 0 for el in diff_expr)
            else:
                is_id = diff_expr == 0

            free_vars = sorted(
                [str(s) for s in diff_expr.free_symbols if not str(s).startswith("C_")],
                key=_natural_var_key,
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

        # 3. Обычное вычисление / матанализ / матричная алгебра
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
    ) -> dict[str, Any]:
        expr, sym_map, _ = self.parse_latex(latex, unit_system, angle_mode, "SYMBOLIC")
        if isinstance(expr, sp.MatrixBase):
            fn = {"expand": sp.expand, "factor": sp.factor}.get(action, _safe_simplify)
            res = expr.applyfunc(fn)
        elif action == "expand":
            res = sp.expand(expr)
        elif action == "factor":
            res = sp.factor(expr)
        else:
            res = _safe_simplify(expr)
        return self.format_result(res, sym_map, precision, angle_mode)

    # ---------- РЕЖИМ 2: УРАВНЕНИЯ, МАТРИЧНЫЕ УРАВНЕНИЯ И ОДУ ----------
    @staticmethod
    def _has_ode_markers(equations: list[str]) -> bool:
        joined = _normalize_ode_primes(" ".join(equations))
        return bool(
            re.search(r"[a-zA-Z]\s*'|\\ddot|\\dot", joined)
            or re.search(
                r"\\d?frac\{\s*(?:\\differentialD|\\mathrm\{d\}|d)(?:\^\s*\{?\d+\}?)?(?:\s*[a-zA-Z])?\s*\}"
                r"\{\s*(?:\\differentialD|\\mathrm\{d\}|d)\s*[a-zA-Z](?:\^\s*\{?\d+\}?)?\s*\}",
                joined,
            )
        )

    @staticmethod
    def _matrix_only_session(session_vars: dict[str, str] | None) -> dict[str, str]:
        if not session_vars:
            return {}
        return {
            k: v for k, v in session_vars.items()
            if isinstance(v, str) and (r"\begin{" in v or "Matrix(" in v)
        }

    def extract_variables(
        self,
        equations: list[str],
        session_vars: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        has_ode = self._has_ode_markers(equations)
        mat_session = self._matrix_only_session(session_vars)
        found: set[str] = set()
        eq_count = 0

        for eq in equations:
            eq_clean = self._strip_empty_scripts(eq).strip()
            if not eq_clean:
                continue
            row_eqs = 1
            eq_parts = _split_top_level_eq(eq_clean)
            parts_to_parse = list(eq_parts) if eq_parts is not None else [eq_clean]
            for p in parts_to_parse:
                if not p.strip():
                    continue
                try:
                    expr, _, _ = self.parse_latex(p, "SI", "RAD", "SYMBOLIC", mat_session)
                    if isinstance(expr, sp.MatrixBase):
                        row_eqs = max(row_eqs, expr.rows * expr.cols)
                    for sym in expr.free_symbols:
                        name = str(sym)
                        if not name.startswith("C_"):
                            found.add(name)
                except Exception:
                    p_g = self._replace_greek_letters(p)
                    for m in re.findall(r"\b(G_[a-zA-Z]+(?:_[a-zA-Z0-9]+)?|[a-zA-Z](?:_[a-zA-Z0-9]+)?)\b", p_g):
                        if m not in ("d", "e", "i") and m not in mat_session:
                            found.add(m)
            eq_count += row_eqs

        ordered = sorted(found, key=_natural_var_key)
        return {
            "variables": ordered,
            "has_ode": has_ode,
            "eq_count": max(1, eq_count),
        }

    def _solve_ode(
        self,
        eq_latex: str,
        ics_str: str,
        unit_system: str,
        angle_mode: str,
        precision: int,
        eval_mode: str = "SYMBOLIC",
    ) -> dict[str, Any]:
        s = _normalize_ode_primes(self._strip_empty_scripts(eq_latex).strip())

        m_lop = _LEIBNIZ_OP_RE.search(s)
        m_lfr = _LEIBNIZ_FRAC_RE.search(s)

        if m_lop or m_lfr:
            if m_lop:
                indep = m_lop.group(2)
                dep = m_lop.group(4)
            else:
                dep = m_lfr.group(2)
                indep = m_lfr.group(3)

            def _rep_lop(m: re.Match[str]) -> str:
                ord_n = int(m.group(1)) if m.group(1) else 1
                v_ind, v_dep = m.group(2), m.group(4)
                return (
                    f"Derivative({v_dep}({v_ind}), {v_ind}, {ord_n})"
                    if ord_n > 1
                    else f"Derivative({v_dep}({v_ind}), {v_ind})"
                )

            def _rep_lfr(m: re.Match[str]) -> str:
                ord_n = int(m.group(1)) if m.group(1) else 1
                v_dep, v_ind = m.group(2), m.group(3)
                return (
                    f"Derivative({v_dep}({v_ind}), {v_ind}, {ord_n})"
                    if ord_n > 1
                    else f"Derivative({v_dep}({v_ind}), {v_ind})"
                )

            s = _LEIBNIZ_OP_RE.sub(_rep_lop, s)
            s = _LEIBNIZ_FRAC_RE.sub(_rep_lfr, s)
        elif r"\ddot" in s or r"\dot" in s:
            m = re.search(r"\\d?dot\s*\{?([a-zA-Z])\}?", s)
            dep = m.group(1) if m else "x"
            indep = "t"
            s = re.sub(rf"\\ddot\s*\{{?{dep}\}}?", f"Derivative({dep}({indep}), {indep}, 2)", s)
            s = re.sub(rf"\\dot\s*\{{?{dep}\}}?", f"Derivative({dep}({indep}), {indep})", s)
        else:
            m = re.search(r"([a-zA-Z])\s*'+", s)
            dep = m.group(1) if m else "y"
            m_arg = re.search(rf"\b{dep}\s*'+\s*(?:\\left)?\(\s*([a-zA-Z])\s*(?:\\right)?\)", s)
            if m_arg:
                indep = m_arg.group(1)
            else:
                indep = "x" if re.search(r"\bx\b", s) and dep != "x" else "t"
            s = re.sub(
                rf"\b{dep}\s*'''(?:\s*(?:\\left)?\(\s*{indep}\s*(?:\\right)?\))?",
                f"Derivative({dep}({indep}), {indep}, 3)",
                s,
            )
            s = re.sub(
                rf"\b{dep}\s*''(?:\s*(?:\\left)?\(\s*{indep}\s*(?:\\right)?\))?",
                f"Derivative({dep}({indep}), {indep}, 2)",
                s,
            )
            s = re.sub(
                rf"\b{dep}\s*'(?:\s*(?:\\left)?\(\s*{indep}\s*(?:\\right)?\))?",
                f"Derivative({dep}({indep}), {indep})",
                s,
            )

        indep_sym = sp.Symbol(indep)
        func = sp.Function(dep)

        eq_parts = _split_top_level_eq(s)
        lhs_s, rhs_s = eq_parts if eq_parts is not None else (s, "0")
        lhs_py, c1, _ = self.latex_to_sympy_str(lhs_s)
        rhs_py, c2, _ = self.latex_to_sympy_str(rhs_s)
        lhs_py = re.sub(rf"\b{dep}\b(?!\s*\()", f"{dep}({indep})", lhs_py)
        rhs_py = re.sub(rf"\b{dep}\b(?!\s*\()", f"{dep}({indep})", rhs_py)

        local_dict, sym_map, warnings = self._build_local_dict(
            unit_system, angle_mode, eval_mode, list(set(c1 + c2))
        )
        local_dict[dep] = func
        local_dict[indep] = indep_sym
        local_dict["Derivative"] = sp.Derivative

        lhs_e = parse_expr(lhs_py, local_dict=local_dict, transformations=TRANSFORMS)
        rhs_e = parse_expr(rhs_py, local_dict=local_dict, transformations=TRANSFORMS)

        ics_dict = {}
        if ics_str.strip():
            for item in _normalize_ode_primes(ics_str).split(";"):
                item = item.strip()
                if "=" not in item:
                    continue
                k_s, v_s = item.split("=", 1)
                v_e, _, _ = self.parse_latex(v_s, unit_system, angle_mode, eval_mode)
                k_clean = k_s.replace(" ", "")
                m_d2 = re.fullmatch(rf"{dep}''\(([^)]+)\)", k_clean)
                m_d1 = re.fullmatch(rf"{dep}'\(([^)]+)\)", k_clean)
                m_0 = re.fullmatch(rf"{dep}\(([^)]+)\)", k_clean)
                if m_d2:
                    pt, _, _ = self.parse_latex(m_d2.group(1), unit_system, angle_mode, eval_mode)
                    ics_dict[func(indep_sym).diff(indep_sym, 2).subs(indep_sym, pt)] = v_e
                elif m_d1:
                    pt, _, _ = self.parse_latex(m_d1.group(1), unit_system, angle_mode, eval_mode)
                    ics_dict[func(indep_sym).diff(indep_sym).subs(indep_sym, pt)] = v_e
                elif m_0:
                    pt, _, _ = self.parse_latex(m_0.group(1), unit_system, angle_mode, eval_mode)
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
        session_vars: dict[str, str] | None = None,
        eval_mode: str = "NUMERIC",
    ) -> dict[str, Any]:
        clean_eqs = [self._strip_empty_scripts(e).strip() for e in equations if self._strip_empty_scripts(e).strip()]
        if not clean_eqs:
            raise ValueError("Введите хотя бы одно уравнение")

        if len(clean_eqs) == 1 and self._has_ode_markers(clean_eqs):
            return self._solve_ode(
                clean_eqs[0], ode_ics, unit_system, angle_mode, precision, eval_mode
            )

        if not target_vars:
            raise ValueError("Выберите хотя бы одну неизвестную для поиска")
        self._sol_exact_cache.clear()
        warnings: list[str] = []
        sym_eqs: list[sp.Eq] = []
        sym_map: dict[sp.Symbol, str] = {}
        exclude = set(target_vars)
        # Для численного поиска корней (nsolve) константы обязаны быть числами
        const_eval_mode = "NUMERIC" if numeric_mode else eval_mode

        for eq_str in clean_eqs:
            eq_parts = _split_top_level_eq(eq_str)
            if eq_parts is not None:
                l_s, r_s = eq_parts
                l_e, m1, w1 = self.parse_latex(l_s, unit_system, angle_mode, const_eval_mode, session_vars, "", exclude)
                r_e, m2, w2 = self.parse_latex(r_s, unit_system, angle_mode, const_eval_mode, session_vars, "", exclude)
                sym_map.update(m1)
                sym_map.update(m2)
                warnings.extend(w1 + w2)
            else:
                l_e, m1, w1 = self.parse_latex(eq_str, unit_system, angle_mode, const_eval_mode, session_vars, "", exclude)
                r_e = sp.Integer(0)
                sym_map.update(m1)
                warnings.extend(w1)

            # Разворачивание матричных уравнений в поэлементную систему
            if isinstance(l_e, sp.MatrixBase) or isinstance(r_e, sp.MatrixBase):
                if isinstance(l_e, sp.MatrixBase) and r_e == 0:
                    r_e = sp.zeros(*l_e.shape)
                elif isinstance(r_e, sp.MatrixBase) and l_e == 0:
                    l_e = sp.zeros(*r_e.shape)
                if not (isinstance(l_e, sp.MatrixBase) and isinstance(r_e, sp.MatrixBase)):
                    raise ValueError("Нельзя приравнивать матрицу к ненулевому скаляру")
                if l_e.shape != r_e.shape:
                    raise ValueError(f"Размеры матриц слева {l_e.shape} и справа {r_e.shape} не совпадают")
                diff_m = l_e - r_e
                for el in diff_m:
                    sym_eqs.append(sp.Eq(el, 0))
            else:
                sym_eqs.append(sp.Eq(l_e, r_e))

        if len(sym_eqs) != len(target_vars):
            warnings.append(
                f"Уравнений: {len(sym_eqs)}, выбрано неизвестных: {len(target_vars)} — часть переменных может остаться параметрами."
            )

        symbols = [sp.Symbol(v) for v in target_vars]
        warnings = list(dict.fromkeys(warnings))

        # Численный режим (nsolve)
        if numeric_mode:
            if len(sym_eqs) == 1 and len(symbols) == 1 and numeric_range and len(numeric_range) == 2:
                a, b = float(numeric_range[0]), float(numeric_range[1])
                f_expr = sym_eqs[0].lhs - sym_eqs[0].rhs
                guesses = np.linspace(a, b, 25)
                roots: list[Decimal] = []
                for g in guesses:
                    try:
                        r_sym = sp.nsolve(f_expr, symbols[0], float(g))
                        pair = self._eval_to_decimals(sp.sympify(r_sym), 35)
                        if pair is None:
                            continue
                        re_d, im_d = pair
                        if (
                            abs(im_d) < Decimal("1e-8")
                            and Decimal(str(a)) - Decimal("1e-6") <= re_d <= Decimal(str(b)) + Decimal("1e-6")
                        ):
                            if not any(abs(re_d - prev) < Decimal("1e-5") for prev in roots):
                                if not positive_only or re_d > 0:
                                    roots.append(re_d)
                    except Exception:
                        continue
                roots.sort()
                sets = []
                for rv in roots:
                    val_s = self._fmt_decimal(rv, precision)
                    sets.append(
                        [
                            {
                                "var": _var_to_latex(target_vars[0]),
                                "var_id": target_vars[0],
                                "exact_latex": self._sci_str_to_latex(val_s),
                                "exact_text": val_s,
                                "decimal": val_s,
                                "is_decimal_exact": False,
                                "complex_polar": "",
                            }
                        ]
                    )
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
                    row.append({"var": _var_to_latex(str(sym)), "var_id": str(sym), **fmt})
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

        filtered_sets: list[list[dict[str, Any]]] = []
        for sol in raw_sols:
            keep = True
            row: list[dict[str, Any]] = []
            for sym in symbols:
                if sym not in sol:
                    continue
                val = _safe_simplify(sol[sym])
                if not val.free_symbols:
                    pair = self._eval_to_decimals(val, 40)
                    if pair is not None:
                        re_d, im_d = pair
                        if domain == "R" and im_d != 0:
                            keep = False
                            break
                        if positive_only and (im_d != 0 or re_d <= 0):
                            keep = False
                            break
                fmt = self.format_result(val, sym_map, precision, angle_mode)
                self._sol_exact_cache[fmt["exact_latex"]] = val
                row.append({"var": _var_to_latex(str(sym)), "var_id": str(sym), **fmt})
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
        session_vars: dict[str, str] | None = None,
        eval_mode: str = "NUMERIC",
    ) -> list[dict[str, Any]]:
        subs: dict[sp.Symbol, sp.Basic] = {}
        exclude: set[str] = set()
        for var, val_ltx in solution_map.items():
            clean_var = var.replace("{", "").replace("}", "")
            if clean_var.startswith("\\"):
                clean_var = self._parse_var_name(var)
            if val_ltx in self._sol_exact_cache:
                v_expr = self._sol_exact_cache[val_ltx]
            else:
                v_expr, _, _ = self.parse_latex(val_ltx, unit_system, angle_mode, eval_mode, session_vars)
            subs[sp.Symbol(clean_var)] = v_expr
            exclude.add(clean_var)

        checks = []
        for idx, eq_str in enumerate(equations, start=1):
            eq_clean = self._strip_empty_scripts(eq_str).strip()
            if not eq_clean:
                continue
            eq_parts = _split_top_level_eq(eq_clean)
            l_s, r_s = eq_parts if eq_parts is not None else (eq_clean, "0")
            l_e, _, _ = self.parse_latex(l_s, unit_system, angle_mode, eval_mode, session_vars, "", exclude)
            r_e, _, _ = self.parse_latex(r_s, unit_system, angle_mode, eval_mode, session_vars, "", exclude)
            if isinstance(l_e, sp.MatrixBase) and r_e == 0:
                r_e = sp.zeros(*l_e.shape)
            elif isinstance(r_e, sp.MatrixBase) and l_e == 0:
                l_e = sp.zeros(*r_e.shape)

            diff = _safe_simplify((l_e - r_e).subs(subs))
            if isinstance(diff, sp.MatrixBase):
                max_res = Decimal(0)
                passed = True
                symbolic_rem = ""
                for el in diff:
                    if el == 0:
                        continue
                    if el.free_symbols:
                        passed = False
                        symbolic_rem = str(el)
                        break
                    pair = self._eval_to_decimals(el, 40)
                    if pair is not None:
                        re_d, im_d = pair
                        mag_f = sp.sqrt(sp.Float(str(re_d)) ** 2 + sp.Float(str(im_d)) ** 2)
                        mag_d = self._sympy_real_to_decimal(mag_f, 40)
                        if mag_d > max_res:
                            max_res = mag_d
                        if mag_d >= Decimal("1e-6"):
                            passed = False
                residual = (
                    symbolic_rem
                    if symbolic_rem
                    else ("0" if max_res == 0 else self._fmt_decimal(max_res, precision))
                )
            else:
                passed = diff == 0
                residual = "0"
                if not passed and not diff.free_symbols:
                    pair = self._eval_to_decimals(diff, 40)
                    if pair is not None:
                        re_d, im_d = pair
                        mag_f = sp.sqrt(sp.Float(str(re_d)) ** 2 + sp.Float(str(im_d)) ** 2)
                        mag_d = self._sympy_real_to_decimal(mag_f, 40)
                        passed = mag_d < Decimal("1e-6")
                        residual = self._fmt_decimal(mag_d, precision)
                    else:
                        residual = str(diff)
                elif not passed:
                    residual = str(diff)
            checks.append({"eq_index": idx, "residual": residual, "passed": passed})
        return checks