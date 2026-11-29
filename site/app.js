// Match prediction in the browser. Mirrors `web_predict` in src/export_web.py, which tests check against the CLI:
// each side's expected goals = exp(intercept + coef · standardised features), then an independent Poisson score matrix.
(() => {
  const $ = (id) => document.getElementById(id);
  const home = $("home"), away = $("away"), swapBtn = $("swap"), result = $("result"), status = $("status");
  const STORE_KEY = "fmp-site-pair";
  const DEFAULTS = { E0: ["Arsenal", "Chelsea"], SP1: ["Real Madrid", "Barcelona"] };
  let data = null;

  const pct = (p) => (p * 100).toFixed(1).replace(".", ",") + "%";
  const dec = (x, n = 2) => x.toFixed(n).replace(".", ",");
  const ruDate = (iso) => iso.split("-").reverse().join(".");
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  const league = () => document.querySelector('input[name="league"]:checked').value;

  function expectedGoals(side, x) {
    const m = data.model[side];
    let eta = m.intercept;
    for (let i = 0; i < x.length; i++) {
      const v = x[i] === null ? m.median[i] : x[i];  // same imputation as training: median of the training data
      eta += m.coef[i] * (v - m.mean[i]) / m.scale[i];
    }
    return Math.exp(eta);
  }

  function poissonPmf(k, lam) {
    let logFact = 0;
    for (let i = 2; i <= k; i++) logFact += Math.log(i);
    return Math.exp(k * Math.log(lam) - lam - logFact);
  }

  function predict(h, a) {
    const x = data.teams[h].home.concat(data.teams[a].away);
    const lamH = expectedGoals("home", x), lamA = expectedGoals("away", x);
    const n = data.max_goals + 1, matrix = [];
    let total = 0;
    for (let i = 0; i < n; i++) {
      matrix.push([]);
      for (let j = 0; j < n; j++) { const p = poissonPmf(i, lamH) * poissonPmf(j, lamA); matrix[i].push(p); total += p; }
    }
    let pH = 0, pD = 0, pA = 0;
    const cells = [];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const p = matrix[i][j] / total; matrix[i][j] = p;
      if (i > j) pH += p; else if (i === j) pD += p; else pA += p;
      cells.push([i, j, p]);
    }
    cells.sort((u, v) => v[2] - u[2]);
    return { lamH, lamA, pH, pD, pA, matrix, top: cells.slice(0, 5) };
  }

  const feature = (team, side, name) => data.teams[team][side][data.features.indexOf(name)];

  function fillSelect(select, teams, value) {
    select.replaceChildren(...teams.map((t) => new Option(t, t)));
    select.value = value;
  }

  function syncDisabled() {  // the team picked on one side can't be picked on the other
    for (const [sel, other] of [[home, away], [away, home]]) for (const o of sel.options) o.disabled = o.value === other.value;
  }

  function setLeague(code, pair) {
    const teams = data.leagues[code].teams;
    const ok = pair && teams.includes(pair[0]) && teams.includes(pair[1]) && pair[0] !== pair[1];
    const [h, a] = ok ? pair : (teams.includes(DEFAULTS[code][0]) && teams.includes(DEFAULTS[code][1]) ? DEFAULTS[code] : teams.slice(0, 2));
    fillSelect(home, teams, h);
    fillSelect(away, teams, a);
  }

  function render() {
    syncDisabled();
    const h = home.value, a = away.value, r = predict(h, a);
    const eloH = feature(h, "home", "elo"), eloA = feature(a, "away", "elo");
    const xg = (t, side) => [feature(t, side, "xg_for_5"), feature(t, side, "xg_against_5")];
    const [xfH, xaH] = xg(h, "home"), [xfA, xaA] = xg(a, "away");
    const row = (label, p, cls) =>
      `<div class="prob-row" role="listitem"><span>${esc(label)}</span><div class="bar"><i class="${cls}" style="width:${(p * 100).toFixed(1)}%"></i></div><b>${pct(p)}</b></div>`;

    result.innerHTML = `
      <h3>${esc(h)} (дома) — ${esc(a)}</h3>
      <div class="prob" role="list" aria-label="Вероятности исхода">
        ${row("Победа " + h, r.pH, "")}${row("Ничья", r.pD, "d")}${row("Победа " + a, r.pA, "a")}
      </div>
      <div class="xg"><span><b>${dec(r.lamH)}</b>ожидаемых гола ${esc(h)}</span><span><b>${dec(r.lamA)}</b>ожидаемых гола ${esc(a)}</span></div>
      <div>
        <p class="caption">Самые вероятные счета</p>
        <ul class="scores">${r.top.map(([i, j, p]) => `<li>${i}:${j}<small>${pct(p)}</small></li>`).join("")}</ul>
      </div>
      <table class="compare">
        <caption class="visually-hidden">Сила команд и создание моментов</caption>
        <thead><tr><th scope="col"></th><th scope="col">${esc(h)}</th><th scope="col">${esc(a)}</th></tr></thead>
        <tbody>
          <tr><td>Рейтинг Эло <span class="muted">(среднее ≈ 1500)</span></td><td>${Math.round(eloH)}</td><td>${Math.round(eloA)}</td></tr>
          <tr><td>xG создаёт за матч, 5 игр</td><td>${xfH === null ? "—" : dec(xfH)}</td><td>${xfA === null ? "—" : dec(xfA)}</td></tr>
          <tr><td>xG пропускает за матч, 5 игр</td><td>${xaH === null ? "—" : dec(xaH)}</td><td>${xaA === null ? "—" : dec(xaA)}</td></tr>
        </tbody>
      </table>
      <p class="status">Модель не знает о составах и травмах. Прогноз — вероятность, а не гарантия.</p>`;
    result.setAttribute("aria-busy", "false");
    renderMatrix(h, a, r);
    $("cmd-predict").textContent = `python -m src.predict --home "${h}" --away "${a}"`;
    try { localStorage.setItem(STORE_KEY, JSON.stringify({ league: league(), home: h, away: a })); } catch (e) {}
  }

  function renderMatrix(h, a, r) {
    const N = 6;
    let best = [0, 0];
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (r.matrix[i][j] > r.matrix[best[0]][best[1]]) best = [i, j];
    let html = `<thead><tr><th scope="col"><span class="visually-hidden">Голы ${esc(h)} / ${esc(a)}</span></th>${[...Array(N).keys()].map((j) => `<th scope="col">${j}</th>`).join("")}</tr></thead><tbody>`;
    for (let i = 0; i < N; i++) {
      html += `<tr><th scope="row">${i}</th>`;
      for (let j = 0; j < N; j++) {
        const p = r.matrix[i][j], top = i === best[0] && j === best[1];
        const mix = Math.round(Math.min(1, p / 0.13) * 70);
        html += `<td class="${top ? "top" : ""}" style="background: color-mix(in srgb, var(--primary) ${mix}%, var(--surface-2))" aria-label="${i}:${j}, ${pct(p)}">${(p * 100).toFixed(1).replace(".", ",")}</td>`;
      }
      html += "</tr>";
    }
    $("matrix").innerHTML = html + "</tbody>";
    $("matrix-caption").textContent =
      `Строки — голы ${h}, столбцы — голы ${a}, в процентах. Рамкой отмечен самый вероятный счёт, ${best[0]}:${best[1]}: ` +
      `${pct(r.matrix[best[0]][best[1]])}. Ожидаемые голы ${dec(r.lamH)} и ${dec(r.lamA)} — среднее, а не прогноз счёта.`;
  }

  function init(json) {
    data = json;
    $("data-date").textContent = `Результаты по ${ruDate(data.data_through)}`;
    $("footer-date").textContent = `Результаты матчей по ${ruDate(data.data_through)}; модель обучена на матчах по ${ruDate(data.trained_through)}.`;
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(STORE_KEY) || "null"); } catch (e) {}
    const code = saved && data.leagues[saved.league] ? saved.league : "E0";
    $(code === "SP1" ? "league-sp1" : "league-e0").checked = true;
    setLeague(code, saved && [saved.home, saved.away]);
    for (const el of [home, away, swapBtn]) el.disabled = false;
    document.querySelectorAll('input[name="league"]').forEach((i) => i.addEventListener("change", () => { setLeague(i.value); render(); }));
    home.addEventListener("change", render);
    away.addEventListener("change", render);
    swapBtn.addEventListener("click", () => { const h = home.value; home.value = away.value; away.value = h; render(); });
    $("predict").addEventListener("submit", (e) => e.preventDefault());
    render();
  }

  function fail(err) {
    result.setAttribute("aria-busy", "false");
    status.className = "status error";
    status.textContent = "Не удалось загрузить модель. Обновите страницу; если ошибка повторится, прогноз можно сделать в командной строке (раздел «Запуск»).";
    $("data-date").textContent = "";
    console.error(err);
  }

  fetch("data/model.json", { cache: "no-cache" })
    .then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
    .then(init)
    .catch(fail);

  // One-click copy with visible feedback; falls back to selecting the text if the clipboard is blocked.
  document.querySelectorAll(".copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const code = $(btn.dataset.copyTarget), label = btn.querySelector(".copy-label");
      try {
        await navigator.clipboard.writeText(code.innerText);
        label.textContent = "Скопировано";
        $("copy-status").textContent = "Команда скопирована в буфер обмена";
      } catch (e) {
        const range = document.createRange(); range.selectNodeContents(code);
        const sel = getSelection(); sel.removeAllRanges(); sel.addRange(range);
        label.textContent = "Нажмите Ctrl+C";
      }
      btn.dataset.state = "done";
      clearTimeout(btn._t);
      btn._t = setTimeout(() => { label.textContent = "Копировать"; delete btn.dataset.state; }, 2000);
    });
  });

  // Highlight the nav item of the section in view.
  const links = [...document.querySelectorAll(".nav ul a")];
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      links.forEach((l) => l.getAttribute("href") === `#${e.target.id}` ? l.setAttribute("aria-current", "true") : l.removeAttribute("aria-current"));
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  document.querySelectorAll("main section:not(.hero), #predict").forEach((s) => observer.observe(s));
})();
