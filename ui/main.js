const VIEW_TITLES = {
  calc: "Калькулятор",
  equations: "Уравнения",
  plots: "Графики",
  vectors: "Векторы и поля",
  errors: "Погрешности",
  converter: "Конвертер единиц",
  constants: "Таблица констант",
  history: "История расчётов",
  settings: "Настройки",
};

const DOCK_VIEWS = new Set(["calc", "equations"]);
const SESSION_BAR_VIEWS = new Set(["calc", "equations"]);

const GREEK_UNICODE = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε",
  zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ",
  lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", rho: "ρ", varrho: "ϱ",
  sigma: "σ", varsigma: "ς", tau: "τ", upsilon: "υ", phi: "φ", varphi: "φ",
  chi: "χ", psi: "ψ", omega: "ω",
  Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ", Pi: "Π",
  Sigma: "Σ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
};

const BLOCKED_MF_MENU_KEYWORDS = [
  "border", "delimiter", "enclose",
  "mode",
  "font", "variant", "style",
  "accent", "decoration",
  "color", "background",
];

const state = {
  settings: {},
  constants: [],
  sessionVars: {},
  ansLatex: "",
  activeView: "calc",
  lastFormulaView: "calc",
  activeMathField: null,
  eqSelectedVars: new Set(),
  eqAutoVars: true,
  eqDomain: "R",
  eqVarsData: { variables: [], has_ode: false, eq_count: 1 },
  eqVarsReqId: 0,
};

function api() {
  return window.pywebview.api;
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 2200);
}

function copyText(text, applyDecSep = false) {
  let out = text;
  if (applyDecSep && state.settings.decimal_separator === ",") {
    out = out.replace(/\./g, ",");
  }
  navigator.clipboard
    .writeText(out)
    .then(() => showToast("Скопировано"))
    .catch(() => showToast("Не удалось скопировать"));
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function formatSymbolHtml(sym) {
  const raw = String(sym ?? "");
  if (raw.startsWith("G_")) {
    const parts = raw.split("_");
    const base = GREEK_UNICODE[parts[1]] || parts[1] || raw;
    if (parts.length > 2) {
      return `${escapeHtml(base)}<sub>${escapeHtml(parts.slice(2).join("_"))}</sub>`;
    }
    return escapeHtml(base);
  }
  return escapeHtml(raw).replace(/_([A-Za-z0-9]+)/g, "<sub>$1</sub>");
}

function varIdToLatex(varId) {
  const raw = String(varId ?? "");
  if (raw.startsWith("G_")) {
    const parts = raw.split("_");
    const base = `\\${parts[1]}`;
    if (parts.length > 2) {
      return `${base}_{${parts.slice(2).join("_")}}`;
    }
    return base;
  }
  if (raw.includes("_")) {
    const idx = raw.indexOf("_");
    return `${raw.slice(0, idx)}_{${raw.slice(idx + 1)}}`;
  }
  return raw;
}

function formatSciText(raw) {
  return escapeHtml(raw).replace(
    /([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)/g,
    (_, mant, exp) => `${mant} · 10<sup>${parseInt(exp, 10)}</sup>`
  );
}

function formatValueUnitHtml(val, unit) {
  if (val === null || val === undefined || val === "") return "—";
  const formatted = formatSciText(String(val));
  return unit ? `${formatted} ${escapeHtml(unit)}` : formatted;
}

function describeSessionValue(ltx) {
  const s = String(ltx || "").trim();
  const matMatch = s.match(/\\begin\{(?:[pbBvV]|small)?matrix\}([\s\S]*?)\\end\{(?:[pbBvV]|small)?matrix\}/);
  if (matMatch) {
    const rows = matMatch[1]
      .split(/\\\\|\\cr\b/)
      .map((r) => r.trim())
      .filter(Boolean);
    const cols = rows.length ? rows[0].split("&").length : 0;
    return `[${rows.length}×${cols}]`;
  }
  if (s.length > 24) return s.slice(0, 22) + "…";
  return s;
}

function sanitizeLatex(latex) {
  return String(latex || "")
    .replace(/_\{\s*(?:\\placeholder(?:\{\})?)?\s*\}/g, "")
    .replace(/\^\{\s*(?:\\placeholder(?:\{\})?)?\s*\}/g, "")
    .trim();
}

function getMenuItemText(item) {
  const id = String(item.id || "").toLowerCase();
  let label = "";
  try {
    const raw = typeof item.label === "function" ? item.label({}) : item.label;
    label = String(raw || "").toLowerCase();
  } catch (_) {}
  return `${id} ${label}`;
}

function cleanMathFieldMenu(mf) {
  try {
    if (!Array.isArray(mf.menuItems) || !mf.menuItems.length) return;
    const filtered = mf.menuItems.filter((item) => {
      const text = getMenuItemText(item);
      return !BLOCKED_MF_MENU_KEYWORDS.some((kw) => text.includes(kw));
    });
    const compact = [];
    for (const it of filtered) {
      if (it.type === "divider") {
        if (!compact.length || compact[compact.length - 1].type === "divider") continue;
      }
      compact.push(it);
    }
    if (compact.length && compact[compact.length - 1].type === "divider") {
      compact.pop();
    }
    mf.menuItems = compact;
  } catch (_) {}
}

function configureMathField(mf) {
  mf.mathVirtualKeyboardPolicy = "manual";
  mf.readOnly = false;
  if (window.customElements?.whenDefined) {
    customElements.whenDefined("math-field").then(() => cleanMathFieldMenu(mf));
  } else {
    cleanMathFieldMenu(mf);
  }

  mf.addEventListener("focus", () => {
    state.activeMathField = mf;
  });

  // Точное позиционирование курсора по клику мышью без помех выделению и кнопкам MathLive
  let downPos = null;
  mf.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const path = e.composedPath ? e.composedPath() : [];
    const isUiBtn = path.some(
      (el) =>
        el &&
        el.nodeType === 1 &&
        (el.tagName === "BUTTON" ||
          el.getAttribute?.("part") === "virtual-keyboard-toggle" ||
          el.getAttribute?.("part") === "menu-toggle")
    );
    downPos = isUiBtn ? null : { x: e.clientX, y: e.clientY };
  });

  mf.addEventListener("pointerup", (e) => {
    if (!downPos || e.detail >= 2) {
      downPos = null;
      return;
    }
    const dist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
    downPos = null;
    if (dist < 4 && typeof mf.getOffsetFromPoint === "function") {
      requestAnimationFrame(() => {
        if (!mf.selectionIsCollapsed) return;
        const offset = mf.getOffsetFromPoint(e.clientX, e.clientY, { bias: 0 });
        if (typeof offset === "number" && offset >= 0) {
          mf.focus();
          mf.position = offset;
        }
      });
    }
  });
}

// ---------- НАВИГАЦИЯ И БОКОВАЯ ПАНЕЛЬ ----------
function switchView(viewId) {
  state.activeView = viewId;
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.getElementById(`view-${viewId}`).classList.add("active");

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  document.getElementById("view-title").textContent = VIEW_TITLES[viewId] || viewId;

  const dock = document.getElementById("shared-bottom-dock");
  dock.classList.toggle("hidden", !DOCK_VIEWS.has(viewId));
  renderSessionVars();

  if (DOCK_VIEWS.has(viewId)) {
    state.lastFormulaView = viewId;
  }
  if (viewId === "calc") {
    state.activeMathField = document.getElementById("calc-mf");
  } else if (viewId === "equations") {
    const fields = getEquationFields();
    if (fields.length && !fields.includes(state.activeMathField)) {
      state.activeMathField = fields[0];
    }
    refreshEquationVariables();
  }

  if (viewId === "history") loadHistory();
  if (viewId === "constants") renderConstantsTable();
}

function setSidebarCollapsed(collapsed, persist = true) {
  const sb = document.getElementById("sidebar");
  const btn = document.getElementById("sidebar-toggle");
  sb.classList.toggle("collapsed", collapsed);
  btn.textContent = collapsed ? "▶" : "◀";
  if (persist) {
    state.settings.sidebar_collapsed = collapsed;
    api().save_settings({ sidebar_collapsed: collapsed });
  }
}

// ---------- ГЛОБАЛЬНЫЕ ПЕРЕКЛЮЧАТЕЛИ ----------
function bindSegGroup(groupId, settingKey, onChange) {
  const group = document.getElementById(groupId);
  group.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      group.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const val = btn.dataset.val;
      if (settingKey) {
        state.settings[settingKey] = val;
        api().save_settings({ [settingKey]: val });
      }
      if (onChange) onChange(val);
    });
  });
}

function setSegValue(groupId, val) {
  document.querySelectorAll(`#${groupId} button`).forEach((b) => {
    b.classList.toggle("active", b.dataset.val === val);
  });
}

// ---------- КОНСТАНТЫ И АКТИВНОЕ ПОЛЕ ----------
function getTargetMathField() {
  if (state.activeView === "equations") {
    const fields = getEquationFields();
    if (fields.includes(state.activeMathField)) return state.activeMathField;
    return fields[0] || null;
  }
  if (state.activeView === "calc") {
    return document.getElementById("calc-mf");
  }
  return state.activeMathField || document.getElementById("calc-mf");
}

function insertLatex(ltx) {
  const target = getTargetMathField();
  if (!target) return;
  target.focus();
  target.executeCommand(["insert", ltx]);
}

function renderQuickConstants() {
  const list = document.getElementById("quick-constants-list");
  list.innerHTML = "";
  const sys = state.settings.unit_system || "SI";

  state.constants
    .filter((c) => c.favorite)
    .forEach((c) => {
      const btn = document.createElement("button");
      btn.className = "const-chip";
      const valPreview =
        sys === "SI"
          ? `${c.si_value || "—"} ${c.si_unit}`
          : `${c.cgs_value || "нет в СГС"} ${c.cgs_unit}`;
      btn.title = `${c.name_ru} (${valPreview.trim()})`;
      btn.innerHTML = formatSymbolHtml(c.symbol_text);
      btn.addEventListener("mousedown", (e) => e.preventDefault());
      btn.addEventListener("click", () => insertLatex(c.symbol_latex));
      list.appendChild(btn);
    });
}

function renderConstantsModal(filter = "") {
  const box = document.getElementById("modal-const-list");
  box.innerHTML = "";
  const q = filter.trim().toLowerCase();
  const sys = state.settings.unit_system || "SI";

  state.constants
    .filter(
      (c) =>
        !q ||
        c.name_ru.toLowerCase().includes(q) ||
        (c.name_en || "").toLowerCase().includes(q) ||
        c.symbol_text.toLowerCase().includes(q) ||
        c.id.toLowerCase().includes(q)
    )
    .forEach((c) => {
      const row = document.createElement("div");
      row.className = "modal-const-row";
      const valHtml =
        sys === "SI"
          ? formatValueUnitHtml(c.si_value, c.si_unit)
          : c.cgs_value
            ? formatValueUnitHtml(c.cgs_value, c.cgs_unit)
            : "нет в СГС";
      row.innerHTML = `
        <div><strong>${formatSymbolHtml(c.symbol_text)}</strong> — ${escapeHtml(c.name_ru)}</div>
        <div class="muted">${valHtml}</div>
      `;
      row.addEventListener("click", () => {
        document.getElementById("constants-modal").classList.add("hidden");
        insertLatex(c.symbol_latex);
      });
      box.appendChild(row);
    });
}

function renderConstantsTable() {
  const tbody = document.getElementById("constants-tbody");
  const q = (document.getElementById("const-search").value || "").trim().toLowerCase();
  tbody.innerHTML = "";

  state.constants
    .filter(
      (c) =>
        !q ||
        c.name_ru.toLowerCase().includes(q) ||
        (c.name_en || "").toLowerCase().includes(q) ||
        c.symbol_text.toLowerCase().includes(q) ||
        c.category.toLowerCase().includes(q)
    )
    .forEach((c) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><button class="star-btn ${c.favorite ? "active" : ""}" title="На быструю панель">★</button></td>
        <td><strong>${formatSymbolHtml(c.symbol_text)}</strong></td>
        <td>${escapeHtml(c.name_ru)}<div class="muted">${escapeHtml(c.category)}</div></td>
        <td>${formatValueUnitHtml(c.si_value, c.si_unit)}</td>
        <td>${formatValueUnitHtml(c.cgs_value, c.cgs_unit)}</td>
        <td class="muted">${formatSciText(c.alt_note || "—").replace(/_([A-Za-z0-9]+)/g, "<sub>$1</sub>")}</td>
        <td>
          <button class="secondary-btn small insert-c-btn">Вставить</button>
          ${c.custom ? `<button class="secondary-btn small del-c-btn" title="Удалить константу">✕</button>` : ""}
        </td>
      `;
      tr.querySelector(".star-btn").addEventListener("click", async () => {
        const res = await api().toggle_favorite_constant(c.id);
        if (res.ok) {
          state.constants = res.constants;
          renderQuickConstants();
          renderConstantsTable();
        }
      });
      tr.querySelector(".insert-c-btn").addEventListener("click", () => {
        switchView(state.lastFormulaView || "calc");
        insertLatex(c.symbol_latex);
      });
      const delBtn = tr.querySelector(".del-c-btn");
      if (delBtn) {
        delBtn.addEventListener("click", async () => {
          const res = await api().delete_custom_constant(c.id);
          if (res.ok) {
            state.constants = res.constants;
            renderQuickConstants();
            renderConstantsTable();
            showToast("Константа удалена");
          } else {
            showToast(res.error || "Не удалось удалить");
          }
        });
      }
      tbody.appendChild(tr);
    });
}

// ---------- ОБЩАЯ ПАМЯТЬ ПЕРЕМЕННЫХ И МАТРИЦ СЕССИИ ----------
function renderSessionVars() {
  const bar = document.getElementById("session-vars-bar");
  const keys = Object.keys(state.sessionVars);
  if (!keys.length || !SESSION_BAR_VIEWS.has(state.activeView)) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  bar.innerHTML = "";
  keys.forEach((k) => {
    const pill = document.createElement("span");
    pill.className = "var-pill";
    const preview = describeSessionValue(state.sessionVars[k]);
    pill.innerHTML = `
      <span class="var-pill-insert" title="Нажмите, чтобы вставить в формулу">${formatSymbolHtml(k)} = ${escapeHtml(preview)}</span>
      <button title="Удалить из памяти">×</button>
    `;
    const ins = pill.querySelector(".var-pill-insert");
    ins.addEventListener("mousedown", (e) => e.preventDefault());
    ins.addEventListener("click", () => insertLatex(varIdToLatex(k)));
    pill.querySelector("button").addEventListener("click", () => {
      delete state.sessionVars[k];
      renderSessionVars();
      if (state.activeView === "equations") refreshEquationVariables();
    });
    bar.appendChild(pill);
  });
}

// ---------- РЕЖИМ 1: КАЛЬКУЛЯТОР ----------
async function runCalculate() {
  const mf = document.getElementById("calc-mf");
  const latex = sanitizeLatex(mf.value);
  if (!latex) return;

  const card = document.getElementById("calc-result-card");
  card.classList.remove("hidden");

  const res = await api().calculate({
    latex,
    unit_system: state.settings.unit_system,
    angle_mode: state.settings.angle_mode,
    eval_mode: state.settings.eval_mode,
    precision: state.settings.precision,
    variables: state.sessionVars,
    ans_latex: state.ansLatex,
  });

  if (!res.ok) {
    card.innerHTML = `<div class="badge-err">Ошибка: ${escapeHtml(res.error)}</div>`;
    return;
  }

  if (res.assigned_var) {
    state.sessionVars[res.assigned_var.name] = res.assigned_var.latex;
    renderSessionVars();
  } else if (!res.is_equality) {
    state.ansLatex = res.exact_latex;
  }

  renderCalcResultCard(latex, res);
  addToTape(latex, res);
}

function renderCalcResultCard(inputLatex, res) {
  const card = document.getElementById("calc-result-card");
  let html = "";

  if (res.is_equality) {
    if (res.is_identity) {
      html += `<div class="badge-ok">✓ Тождество верно</div>`;
    } else {
      html += `<div class="badge-warn">Выражение не является тождеством (разность ≠ 0)</div>`;
    }
  }

  const eqSign = res.is_decimal_exact ? "=" : "≈";
  html += `<div class="result-dual">`;
  html += `<math-field read-only class="result-exact"></math-field>`;
  if (res.decimal && res.decimal !== res.exact_text) {
    html += `<span class="result-decimal">${eqSign} ${formatSciText(res.decimal)}</span>`;
  }
  html += `</div>`;

  if (res.complex_polar) {
    html += `<div class="muted">Показательная форма: ${escapeHtml(res.complex_polar)}</div>`;
  }
  if (res.warnings && res.warnings.length) {
    res.warnings.forEach((w) => (html += `<div class="badge-warn">⚠ ${escapeHtml(w)}</div>`));
  }

  html += `<div class="result-actions">`;
  if (res.decimal) {
    html += `<button class="secondary-btn small" id="act-copy-num">Копировать число</button>`;
  }
  html += `<button class="secondary-btn small" id="act-copy-ltx">Копировать LaTeX</button>`;
  if (!res.decimal) {
    html += `<button class="secondary-btn small" data-tr="simplify">Упростить</button>`;
    html += `<button class="secondary-btn small" data-tr="expand">Раскрыть</button>`;
    html += `<button class="secondary-btn small" data-tr="factor">На множители</button>`;
  }
  if (res.is_equality && !res.is_identity && res.solve_var) {
    html += `<button class="primary-btn small" id="act-send-solve">Решить относительно ${formatSymbolHtml(res.solve_var)} →</button>`;
  }
  html += `</div>`;
  card.innerHTML = html;
  card.querySelector(".result-exact").value = res.exact_latex || "";

  const copyNumBtn = card.querySelector("#act-copy-num");
  if (copyNumBtn) copyNumBtn.addEventListener("click", () => copyText(res.decimal, true));

  card.querySelector("#act-copy-ltx").addEventListener("click", () => copyText(res.exact_latex));

  card.querySelectorAll("[data-tr]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const tr = await api().transform_expr({
        latex: res.exact_latex,
        action: btn.dataset.tr,
        unit_system: state.settings.unit_system,
        angle_mode: state.settings.angle_mode,
        precision: state.settings.precision,
      });
      if (tr.ok) {
        if (!res.is_equality) state.ansLatex = tr.exact_latex;
        renderCalcResultCard(inputLatex, { ...res, ...tr });
      }
    });
  });

  const sendSolveBtn = card.querySelector("#act-send-solve");
  if (sendSolveBtn) {
    sendSolveBtn.addEventListener("click", () => {
      switchView("equations");
      setEquationsList([inputLatex], [res.solve_var]);
      runSolveEquations(false);
    });
  }
}

function addToTape(inputLatex, res) {
  const tape = document.getElementById("calc-tape");
  const item = document.createElement("div");
  item.className = "tape-item";
  item.title = "Нажмите, чтобы подставить в строку ввода";
  const summary = res.is_equality
    ? res.is_identity ? "Тождество верно" : "Не тождество"
    : res.decimal || res.exact_text;
  const sep = res.is_equality ? "→" : "=";
  item.innerHTML = `
    <math-field read-only class="tape-mf"></math-field>
    <span>${sep}</span>
    <span class="tape-res">${formatSciText(summary)}</span>
  `;
  item.querySelector(".tape-mf").value = inputLatex;
  item.addEventListener("click", () => {
    const mf = document.getElementById("calc-mf");
    mf.value = inputLatex;
    mf.focus();
  });
  tape.appendChild(item);
  tape.scrollTop = tape.scrollHeight;
}

// ---------- РЕЖИМ 2: УРАВНЕНИЯ И СИСТЕМЫ ----------
function getEquationFields() {
  return Array.from(document.querySelectorAll("#eq-rows math-field"));
}

function updateSystemBrace() {
  const rows = getEquationFields();
  document.getElementById("eq-system-wrapper").classList.toggle("has-brace", rows.length > 1);
}

function addEquationRow(initialValue = "", focus = true, skipRefresh = false) {
  const container = document.getElementById("eq-rows");
  const row = document.createElement("div");
  row.className = "eq-row";

  const mf = document.createElement("math-field");
  mf.className = "main-mf";
  mf.setAttribute("smart-fence", "true");
  mf.placeholder = "Например: x^2 - 5x + 6 = 0";
  mf.value = initialValue;
  configureMathField(mf);

  mf.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.shiftKey) {
      e.preventDefault();
      addEquationRow("", true);
    } else if (e.key === "Enter") {
      e.preventDefault();
      runSolveEquations(false);
    } else if (e.key === "ArrowDown") {
      const prevPos = mf.position;
      const fields = getEquationFields();
      const idx = fields.indexOf(mf);
      requestAnimationFrame(() => {
        if (mf.position === prevPos) {
          if (idx < fields.length - 1) {
            fields[idx + 1].focus();
          } else if (mf.value.trim() !== "") {
            addEquationRow("", true);
          }
        }
      });
    } else if (e.key === "Backspace" && mf.value.trim() === "") {
      const fields = getEquationFields();
      if (fields.length > 1) {
        e.preventDefault();
        const idx = fields.indexOf(mf);
        row.remove();
        updateSystemBrace();
        refreshEquationVariables();
        const remaining = getEquationFields();
        if (remaining[Math.max(0, idx - 1)]) remaining[Math.max(0, idx - 1)].focus();
      }
    }
  });

  mf.addEventListener("input", () => {
    clearTimeout(refreshEquationVariables._t);
    refreshEquationVariables._t = setTimeout(refreshEquationVariables, 260);
  });

  const delBtn = document.createElement("button");
  delBtn.className = "icon-btn";
  delBtn.textContent = "×";
  delBtn.title = "Удалить строку";
  delBtn.addEventListener("click", () => {
    if (getEquationFields().length > 1) {
      row.remove();
      updateSystemBrace();
      refreshEquationVariables();
    } else {
      mf.value = "";
      refreshEquationVariables();
    }
  });

  row.appendChild(mf);
  row.appendChild(delBtn);
  container.appendChild(row);
  updateSystemBrace();
  if (focus) mf.focus();
  if (!skipRefresh) refreshEquationVariables();
}

function setEquationsList(eqs, targetVars = null) {
  const container = document.getElementById("eq-rows");
  container.innerHTML = "";
  state.eqAutoVars = !targetVars;
  state.eqSelectedVars = new Set(targetVars || []);
  (eqs.length ? eqs : [""]).forEach((eq, i) => addEquationRow(eq, i === 0, true));
  refreshEquationVariables();
}

function renderEquationVariablesUI() {
  const res = state.eqVarsData;
  const chipsBox = document.getElementById("eq-vars-chips");
  const counter = document.getElementById("eq-vars-counter");
  const odePanel = document.getElementById("ode-ics-panel");

  odePanel.classList.toggle("hidden", !res.has_ode);

  const vars = res.variables || [];
  const needCount = Math.max(1, res.eq_count || 1);

  if (state.eqAutoVars) {
    state.eqSelectedVars = new Set(vars.slice(0, needCount));
  } else {
    for (const v of Array.from(state.eqSelectedVars)) {
      if (!vars.includes(v)) state.eqSelectedVars.delete(v);
    }
    if (!state.eqSelectedVars.size && vars.length) {
      vars.slice(0, needCount).forEach((v) => state.eqSelectedVars.add(v));
    }
  }

  counter.textContent = res.has_ode
    ? "Обнаружено ОДУ (дифференциальное уравнение)"
    : `Найти (${state.eqSelectedVars.size} из ${needCount}):`;

  chipsBox.innerHTML = "";
  vars.forEach((v) => {
    const btn = document.createElement("button");
    btn.className = `var-chip ${state.eqSelectedVars.has(v) ? "selected" : ""}`;
    btn.innerHTML = formatSymbolHtml(v);
    btn.addEventListener("click", () => {
      state.eqAutoVars = false;
      if (state.eqSelectedVars.has(v)) state.eqSelectedVars.delete(v);
      else state.eqSelectedVars.add(v);
      renderEquationVariablesUI();
    });
    chipsBox.appendChild(btn);
  });
}

async function refreshEquationVariables() {
  const eqs = getEquationFields().map((f) => sanitizeLatex(f.value)).filter(Boolean);
  const reqId = ++state.eqVarsReqId;
  let res;
  try {
    res = await api().extract_variables(eqs, state.sessionVars);
  } catch (_) {
    res = await api().extract_variables(eqs);
  }
  if (reqId !== state.eqVarsReqId) return;
  state.eqVarsData = {
    variables: res.variables || [],
    has_ode: Boolean(res.has_ode),
    eq_count: Math.max(1, res.eq_count || eqs.length || 1),
  };
  renderEquationVariablesUI();
}

async function runSolveEquations(numericMode = false) {
  const equations = getEquationFields().map((f) => sanitizeLatex(f.value)).filter(Boolean);
  const targetVars = Array.from(state.eqSelectedVars);
  const out = document.getElementById("eq-results");
  const numPanel = document.getElementById("numeric-panel");

  let numericRange = null;
  if (numericMode && equations.length === 1 && targetVars.length === 1) {
    const minVal = parseFloat(String(document.getElementById("num-min").value || "").replace(",", "."));
    const maxVal = parseFloat(String(document.getElementById("num-max").value || "").replace(",", "."));
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal) || minVal >= maxVal) {
      out.innerHTML = `<div class="sol-card badge-err">Укажите корректный интервал [min, max], где min &lt; max</div>`;
      return;
    }
    numericRange = [minVal, maxVal];
  }

  const payload = {
    equations,
    target_vars: targetVars,
    domain: state.eqDomain,
    positive_only: document.getElementById("eq-positive-only").checked,
    unit_system: state.settings.unit_system,
    angle_mode: state.settings.angle_mode,
    eval_mode: state.settings.eval_mode,
    precision: state.settings.precision,
    ode_ics: document.getElementById("ode-ics-input").value,
    numeric_mode: numericMode,
    numeric_guess: document.getElementById("num-guess").value,
    variables: state.sessionVars,
    numeric_range: numericRange,
  };

  const res = await api().solve_equations(payload);
  if (!res.ok) {
    out.innerHTML = `<div class="sol-card badge-err">Ошибка: ${escapeHtml(res.error)}</div>`;
    return;
  }

  numPanel.classList.toggle("hidden", !res.needs_numeric && !numericMode);

  let html = "";
  if (res.warnings && res.warnings.length) {
    html += `<div class="sol-card">${res.warnings
      .map((w) => `<div class="badge-warn">⚠ ${escapeHtml(w)}</div>`)
      .join("")}</div>`;
  }

  if (!res.solution_sets.length) {
    html += `<div class="sol-card muted">Решений в выбранной области не найдено.</div>`;
    out.innerHTML = html;
    return;
  }

  out.innerHTML = html;
  res.solution_sets.forEach((solSet, idx) => {
    const card = document.createElement("div");
    card.className = "sol-card";
    const rowsHtml = solSet
      .map((s, sIdx) => {
        const eqSign = s.is_decimal_exact ? "=" : "≈";
        return `
        <div class="result-dual">
          <math-field read-only class="result-exact" data-sol-idx="${sIdx}"></math-field>
          ${s.decimal && s.decimal !== s.exact_text ? `<span class="result-decimal">${eqSign} ${formatSciText(s.decimal)}</span>` : ""}
          ${s.complex_polar ? `<span class="muted">(${escapeHtml(s.complex_polar)})</span>` : ""}
        </div>`;
      })
      .join("");

    card.innerHTML = `
      <div class="muted" style="margin-bottom:6px;">Решение ${idx + 1}</div>
      ${rowsHtml}
      ${!res.is_ode ? `<button class="secondary-btn small verify-btn">Проверить подстановкой</button><div class="verify-out"></div>` : ""}
    `;

    card.querySelectorAll("math-field[data-sol-idx]").forEach((mf) => {
      const s = solSet[Number(mf.dataset.solIdx)];
      mf.value = `${s.var} = ${s.exact_latex}`;
    });

    const verifyBtn = card.querySelector(".verify-btn");
    if (verifyBtn) {
      verifyBtn.addEventListener("click", async () => {
        const solMap = {};
        solSet.forEach((s) => (solMap[s.var_id || s.var] = s.exact_latex));
        const vRes = await api().verify_solution({
          equations,
          solution_map: solMap,
          unit_system: state.settings.unit_system,
          angle_mode: state.settings.angle_mode,
          eval_mode: state.settings.eval_mode,
          precision: state.settings.precision,
          variables: state.sessionVars,
        });
        const vBox = card.querySelector(".verify-out");
        if (vRes.ok) {
          vBox.innerHTML = vRes.checks
            .map(
              (c) =>
                `<div class="${c.passed ? "badge-ok" : "badge-err"}" style="font-size:12px; margin-top:4px;">
                  Уравнение ${c.eq_index}: ${c.passed ? "✓ верно" : `невязка ${escapeHtml(c.residual)}`}
                </div>`
            )
            .join("");
        } else {
          vBox.innerHTML = `<div class="badge-err" style="font-size:12px; margin-top:4px;">Ошибка проверки: ${escapeHtml(vRes.error || "неизвестная ошибка")}</div>`;
        }
      });
    }
    out.appendChild(card);
  });
}

// ---------- ИСТОРИЯ ----------
async function loadHistory() {
  const mode = document.getElementById("history-filter").value;
  const query = document.getElementById("history-search").value;
  const res = await api().get_history(mode, query);
  const list = document.getElementById("history-list");
  list.innerHTML = "";

  if (!res.items.length) {
    list.innerHTML = `<div class="muted">История пока пуста.</div>`;
    return;
  }

  res.items.forEach((item) => {
    const el = document.createElement("div");
    el.className = "history-item";
    const dt = new Date(item.timestamp).toLocaleString("ru-RU");
    const modeName = item.mode === "equations" ? "Уравнения" : "Калькулятор";
    const ansSummary =
      item.mode === "calc"
        ? item.result.decimal || item.result.exact_latex || ""
        : `${(item.result.solution_sets || []).length} реш.`;

    el.innerHTML = `
      <div>
        <div class="history-meta">${item.pinned ? "📌 " : ""}${modeName} · ${dt}</div>
        <div><code>${escapeHtml(item.preview)}</code> → <strong>${formatSciText(ansSummary)}</strong></div>
      </div>
      <div class="history-actions">
        <button class="secondary-btn small open-h-btn">Открыть</button>
        <button class="secondary-btn small pin-h-btn" title="Закрепить">📌</button>
        <button class="secondary-btn small del-h-btn" title="Удалить">✕</button>
      </div>
    `;

    el.querySelector(".open-h-btn").addEventListener("click", () => restoreRecord(item));
    el.querySelector(".pin-h-btn").addEventListener("click", async () => {
      await api().toggle_pin_history(item.id);
      loadHistory();
    });
    el.querySelector(".del-h-btn").addEventListener("click", async () => {
      await api().delete_history(item.id);
      loadHistory();
    });
    list.appendChild(el);
  });
}

function restoreRecord(item) {
  if (item.mode === "calc") {
    switchView("calc");
    const mf = document.getElementById("calc-mf");
    mf.value = item.inputs.latex || "";
    mf.focus();
  } else if (item.mode === "equations") {
    switchView("equations");
    const dom = item.inputs.domain || "R";
    state.eqDomain = dom;
    setSegValue("eq-domain", dom);
    document.getElementById("eq-positive-only").checked = Boolean(item.inputs.positive_only);
    setEquationsList(item.inputs.equations || [""], item.inputs.target_vars || null);
    document.getElementById("ode-ics-input").value = item.inputs.ode_ics || "";
  }
}

// ---------- ПУБЛИЧНЫЙ API ДЛЯ БУДУЩИХ МОДУЛЕЙ ЭТАПА 2 ----------
window.PhysCalcUI = {
  api,
  configureMathField,
  getTargetMathField,
  insertLatex,
  getSessionVars: () => ({ ...state.sessionVars }),
  getSettings: () => ({ ...state.settings }),
  registerDockView: (viewId, showSessionBar = true) => {
    DOCK_VIEWS.add(viewId);
    if (showSessionBar) SESSION_BAR_VIEWS.add(viewId);
  },
  showToast,
  copyText,
  formatSciText,
  formatSymbolHtml,
  sanitizeLatex,
};

// ---------- ИНИЦИАЛИЗАЦИЯ ----------
async function initApp() {
  const init = await api().get_initial_state();
  state.settings = init.settings;
  state.constants = init.constants;

  document.documentElement.setAttribute("data-theme", state.settings.theme);
  setSidebarCollapsed(state.settings.sidebar_collapsed, false);
  setSegValue("seg-units", state.settings.unit_system);
  setSegValue("seg-angle", state.settings.angle_mode);
  setSegValue("seg-eval", state.settings.eval_mode);
  document.getElementById("precision-select").value = String(state.settings.precision);

  document.getElementById("set-startup").value = state.settings.startup_mode;
  document.getElementById("set-theme").value = state.settings.theme;
  document.getElementById("set-dec-sep").value = state.settings.decimal_separator;

  const calcMf = document.getElementById("calc-mf");
  configureMathField(calcMf);
  state.activeMathField = calcMf;
  calcMf.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runCalculate();
    }
  });

  addEquationRow("x^2 - 5x + 6 = 0", false);
  renderQuickConstants();

  // Навигация
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.getElementById("sidebar-toggle").addEventListener("click", () => {
    const collapsed = document.getElementById("sidebar").classList.contains("collapsed");
    setSidebarCollapsed(!collapsed, true);
  });
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey && e.key.toLowerCase() === "b") {
      e.preventDefault();
      const collapsed = document.getElementById("sidebar").classList.contains("collapsed");
      setSidebarCollapsed(!collapsed, true);
    } else if (e.key === "Escape") {
      document.getElementById("constants-modal").classList.add("hidden");
    }
  });

  // Глобальные тумблеры
  bindSegGroup("seg-units", "unit_system", () => renderQuickConstants());
  bindSegGroup("seg-angle", "angle_mode");
  bindSegGroup("seg-eval", "eval_mode");
  document.getElementById("precision-select").addEventListener("change", (e) => {
    state.settings.precision = parseInt(e.target.value, 10);
    api().save_settings({ precision: state.settings.precision });
  });

  // Калькулятор и общая панель шаблонов
  document.getElementById("calc-run-btn").addEventListener("click", runCalculate);
  document.querySelectorAll(".kp-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".kp-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".kp-grid").forEach((g) => g.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`kp-${tab.dataset.kptab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".keypad-panel button[data-tpl], .keypad-panel button[data-action]").forEach((btn) => {
    btn.addEventListener("mousedown", (e) => e.preventDefault());
    btn.addEventListener("click", () => {
      const target = getTargetMathField();
      if (!target) return;
      target.focus();
      if (btn.dataset.tpl) {
        target.executeCommand(["insert", btn.dataset.tpl]);
      } else if (btn.dataset.action === "parens") {
        if (!target.selectionIsCollapsed) {
          target.executeCommand(["insert", "\\left(#@\\right)"]);
        } else {
          target.executeCommand(["insert", "\\left(#?\\right)"]);
        }
      } else if (btn.dataset.action === "backspace") {
        target.executeCommand("deleteBackward");
      } else if (btn.dataset.action === "clear") {
        target.value = "";
        if (state.activeView === "equations") refreshEquationVariables();
      }
    });
  });

  // Модалка всех констант
  const modal = document.getElementById("constants-modal");
  document.getElementById("open-const-modal-btn").addEventListener("click", () => {
    modal.classList.remove("hidden");
    const inp = document.getElementById("modal-const-search");
    inp.value = "";
    renderConstantsModal("");
    inp.focus();
  });
  document.getElementById("close-const-modal-btn").addEventListener("click", () => {
    modal.classList.add("hidden");
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.add("hidden");
  });
  document.getElementById("modal-const-search").addEventListener("input", (e) => {
    renderConstantsModal(e.target.value);
  });

  // Таблица констант
  document.getElementById("const-search").addEventListener("input", renderConstantsTable);
  document.getElementById("toggle-add-const-btn").addEventListener("click", () => {
    document.getElementById("add-const-form").classList.toggle("hidden");
  });
  document.getElementById("add-const-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await api().add_custom_constant({
      id: document.getElementById("nc-id").value,
      symbol_latex: document.getElementById("nc-latex").value,
      symbol_text: document.getElementById("nc-id").value,
      name_ru: document.getElementById("nc-name").value,
      si_value: document.getElementById("nc-si").value,
      si_unit: document.getElementById("nc-si-u").value,
      cgs_value: document.getElementById("nc-cgs").value,
      cgs_unit: document.getElementById("nc-cgs-u").value,
    });
    if (!res.ok) {
      showToast(res.error);
      return;
    }
    state.constants = res.constants;
    e.target.reset();
    e.target.classList.add("hidden");
    renderQuickConstants();
    renderConstantsTable();
    showToast("Константа добавлена");
  });

  // Уравнения
  bindSegGroup("eq-domain", null, (val) => (state.eqDomain = val));
  document.getElementById("eq-add-row-btn").addEventListener("click", () => addEquationRow("", true));
  document.getElementById("eq-solve-btn").addEventListener("click", () => runSolveEquations(false));
  document.getElementById("eq-solve-num-btn").addEventListener("click", () => runSolveEquations(true));

  // История
  document.getElementById("history-search").addEventListener("input", loadHistory);
  document.getElementById("history-filter").addEventListener("change", loadHistory);
  document.getElementById("history-clear-btn").addEventListener("click", async () => {
    await api().clear_history();
    loadHistory();
    showToast("Незакреплённая история очищена");
  });

  // Настройки
  document.getElementById("set-startup").addEventListener("change", (e) => {
    state.settings.startup_mode = e.target.value;
    api().save_settings({ startup_mode: e.target.value });
  });
  document.getElementById("set-theme").addEventListener("change", (e) => {
    state.settings.theme = e.target.value;
    document.documentElement.setAttribute("data-theme", e.target.value);
    api().save_settings({ theme: e.target.value });
  });
  document.getElementById("set-dec-sep").addEventListener("change", (e) => {
    state.settings.decimal_separator = e.target.value;
    api().save_settings({ decimal_separator: e.target.value });
  });

  if (state.settings.startup_mode === "last_history" && init.last_record) {
    restoreRecord(init.last_record);
  }
}

if (window.pywebview) {
  initApp();
} else {
  window.addEventListener("pywebviewready", initApp);
}