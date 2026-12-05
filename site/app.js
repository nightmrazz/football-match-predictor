// Match prediction in the browser. Mirrors `web_predict` in src/export_web.py, which tests check against the CLI:
// each side's expected goals = exp(intercept + coef · standardised features), then an independent Poisson score matrix.
(() => {
  const $ = (id) => document.getElementById(id);
  const home = $("home"), away = $("away"), swapBtn = $("swap"), result = $("result"), status = $("status");
  const STORE_KEY = "fmp-site-pair";
  const DEFAULTS = { E0: ["Arsenal", "Chelsea"], SP1: ["Real Madrid", "Barcelona"], I1: ["Inter", "Milan"] };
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

  const vector = (h, a) => data.teams[h].home.concat(data.teams[a].away);

  function predict(h, a) { return predictX(vector(h, a)); }

  function predictX(x) {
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

  // "Both teams to score" and "over 2.5 goals" from the score matrix (the same numbers as the overview).
  function markets(matrix) {
    let over25 = 0, h0 = 0, a0 = 0;
    matrix.forEach((row, i) => row.forEach((q, j) => { if (i + j >= 3) over25 += q; if (i === 0) h0 += q; if (j === 0) a0 += q; }));
    return { btts: 1 - h0 - a0 + matrix[0][0], over25 };
  }

  // When the two most likely scores are (almost) equally likely, say what they have in common: that
  // statement is far more likely than either exact score. All numbers come from the score matrix.
  const TIE_GAP = 0.003;
  const goalsWord = (n) => (n % 10 === 1 && n % 100 !== 11 ? "гол" : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? "гола" : "голов");

  function tieNote(h, a, r) {
    const [[i1, j1, p1], [i2, j2, p2]] = r.top;
    if (p1 - p2 >= TIE_GAP) return "";
    const sum = (test) => r.matrix.reduce((s, row, i) => s + row.reduce((t, q, j) => t + (test(i, j) ? q : 0), 0), 0);
    let what, p;
    if (i1 === i2) { what = `${esc(h)} забьёт ровно ${i1} ${goalsWord(i1)}`; p = sum((i) => i === i1); }
    else if (j1 === j2) { what = `${esc(a)} забьёт ровно ${j1} ${goalsWord(j1)}`; p = sum((i, j) => j === j1); }
    else if (i1 - j1 === i2 - j2) {
      const d = i1 - j1;
      what = d === 0 ? "ничья" : `${esc(d > 0 ? h : a)} выиграет с разницей в ${Math.abs(d)} ${Math.abs(d) === 1 ? "мяч" : "мяча"}`;
      p = sum((i, j) => i - j === d);
    } else if (i1 + j1 === i2 + j2) { what = `всего ${i1 + j1} ${goalsWord(i1 + j1)} в матче`; p = sum((i, j) => i + j === i1 + j1); }
    const head = `${i1}:${j1} и ${i2}:${j2} почти поровну — ${pct(p1)} и ${pct(p2)}`;
    return what ? `
      <div class="tie-callout">
        <p class="tie-head">${head}</p>
        <div class="tie-main"><b>${pct(p)}</b><span>${what}</span></div>
        <p class="tie-foot">Это общее у обоих счетов, и оно в ${dec(p / p1, 1)} раза вероятнее любого из них.</p>
      </div>` : `<p class="tie-note">${head}.</p>`;
  }

  function render() {
    syncDisabled();
    const h = home.value, a = away.value, r = predict(h, a);
    const eloH = feature(h, "home", "elo"), eloA = feature(a, "away", "elo");
    const xg = (t, side) => [feature(t, side, "xg_for_5"), feature(t, side, "xg_against_5")];
    const [xfH, xaH] = xg(h, "home"), [xfA, xaA] = xg(a, "away");
    // Bold the better value of each row; for goals conceded lower is better.
    const pair = (u, v, fmt, lowerBetter = false) => {
      if (u === null || v === null) return `<td>${u === null ? "—" : fmt(u)}</td><td>${v === null ? "—" : fmt(v)}</td>`;
      const uBetter = lowerBetter ? u < v : u > v, vBetter = lowerBetter ? v < u : v > u;
      return `<td class="${uBetter ? "lead" : ""}">${fmt(u)}</td><td class="${vBetter ? "lead" : ""}">${fmt(v)}</td>`;
    };
    const share = (p) => (p * 100).toFixed(1);
    const mk = markets(r.matrix);
    const tie = tieNote(h, a, r);
    const played = justPlayed(league(), h, a);

    result.innerHTML = `
      <h3 class="visually-hidden">${esc(h)} (дома) — ${esc(a)}</h3>
      <div class="board">
        <div class="board-team home"><small>Хозяева</small><b>${esc(h)}</b></div>
        <div class="board-score" aria-label="Ожидаемые голы: ${dec(r.lamH)} и ${dec(r.lamA)}">
          <div class="digits" aria-hidden="true"><span>${dec(r.lamH)}</span><i>:</i><span>${dec(r.lamA)}</span></div>
          <small aria-hidden="true">ожидаемые голы</small>
        </div>
        <div class="board-team away"><small>Гости</small><b>${esc(a)}</b></div>
      </div>
      <ul class="markets-board" aria-label="Популярные рынки">
        <li><small>Обе забьют</small><b>${pct(mk.btts)}</b><span>да</span></li>
        <li><small>Тотал голов</small><b>${pct(mk.over25)}</b><span>больше 2,5</span></li>
      </ul>
      <div>
        <div class="split" aria-hidden="true"><i class="h" style="flex-basis:${share(r.pH)}%"></i><i class="d" style="flex-basis:${share(r.pD)}%"></i><i class="a" style="flex-basis:${share(r.pA)}%"></i></div>
        <ul class="split-legend" aria-label="Вероятности исхода">
          <li><b>${pct(r.pH)}</b><span>Победа ${esc(h)}</span></li>
          <li><b>${pct(r.pD)}</b><span>Ничья</span></li>
          <li><b>${pct(r.pA)}</b><span>Победа ${esc(a)}</span></li>
        </ul>
      </div>
      <div>
        <p class="block-label">Самые вероятные счета</p>
        <ul class="scores">${r.top.map(([i, j, p], k) => `<li class="${k === 1 && tie ? "tie" : ""}">${i}:${j}<small>${pct(p)}</small></li>`).join("")}</ul>
        ${tie}
      </div>
      <table class="compare">
        <caption class="visually-hidden">Сила команд и создание моментов</caption>
        <thead><tr><th scope="col"><span class="visually-hidden">Показатель</span></th><th scope="col">${esc(h)}</th><th scope="col">${esc(a)}</th></tr></thead>
        <tbody>
          <tr><td>Рейтинг Эло <span class="muted">(среднее ≈ 1500)</span></td>${pair(eloH, eloA, Math.round)}</tr>
          <tr><td>xG создаёт за матч, 5 игр</td>${pair(xfH, xfA, dec)}</tr>
          <tr><td>xG пропускает за матч, 5 игр</td>${pair(xaH, xaA, dec, true)}</tr>
        </tbody>
      </table>
      ${played ? `<p class="played-note">Матч ${ruDate(played.date)} уже сыгран (${played.hg}:${played.ag}), и модель знает этот результат. Сохранённый прогноз засчитается для <b>следующей</b> встречи ${esc(h)} (дома) и ${esc(a)}.</p>` : ""}
      <div class="result-foot">
        <p class="status">Модель не знает о составах и травмах. Прогноз — вероятность, а не гарантия.</p>
        <button type="button" class="save-pred" id="save-pred">Сохранить в журнал</button>
        <a class="to-overview" href="#overview">Обзор матча <span aria-hidden="true">↓</span></a>
      </div>`;
    result.setAttribute("aria-busy", "false");
    current = { data_through: data.data_through, league: league(), home: h, away: a,
                probs: [r.pH, r.pD, r.pA], xg: [r.lamH, r.lamA], ...(played ? { played_before: played.date } : {}) };
    $("save-pred").addEventListener("click", saveCurrent);
    markSaved();
    renderMatrix(h, a, r);
    renderOverview(h, a, r);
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
        const mix = Math.round(Math.min(1, p / 0.13) * 88);
        // Text colour flips where the cell gets dark enough (light theme) or light enough (dark theme) to keep 4.5:1.
        const cls = [top && "top", mix >= 78 ? "hot" : mix >= 64 ? "warm" : ""].filter(Boolean).join(" ");
        html += `<td class="${cls}" style="background: color-mix(in srgb, var(--home) ${mix}%, var(--surface-2))" aria-label="${i}:${j}, ${pct(p)}">${(p * 100).toFixed(1).replace(".", ",")}</td>`;
      }
      html += "</tr>";
    }
    $("matrix").innerHTML = html + "</tbody>";
    $("matrix-caption").textContent =
      `Строки — голы ${h}, столбцы — голы ${a}, в процентах. Рамкой отмечен самый вероятный счёт, ${best[0]}:${best[1]}: ` +
      `${pct(r.matrix[best[0]][best[1]])}. Ожидаемые голы ${dec(r.lamH)} и ${dec(r.lamA)} — среднее, а не прогноз счёта.`;
  }

  // ------------------------------------------------------------------ match overview
  // Mirrors `web_explain` in src/export_web.py: the effect of a factor group is the gap
  // P(home win) - P(away win) with the real values minus the gap with that group at the training average.
  function explain(h, a) {
    const x = vector(h, a), mean = data.model.home.mean, names = data.features.concat(data.features);
    const gap = (r) => r.pH - r.pA;
    const full = gap(predictX(x));
    const effects = data.factors.map((g) => {
      const xa = x.map((v, i) => (g.features.includes(names[i]) ? mean[i] : v));
      return { key: g.key, label: g.label, effect: full - gap(predictX(xa)) };
    });
    effects.push({ key: "home_advantage", label: "Домашнее поле", effect: gap(predictX(mean.slice())) });
    return effects.sort((u, v) => Math.abs(v.effect) - Math.abs(u.effect));
  }

  const pp = (x) => Math.round(Math.abs(x) * 100);

  function verdictText(h, a, r, effects) {
    const p = (x) => `<b>${pct(x)}</b>`;
    const parts = [];
    if (Math.abs(r.pH - r.pA) < 0.07) {
      parts.push(`Равный матч: ${esc(h)} ${p(r.pH)}, ${esc(a)} ${p(r.pA)}, ничья ${p(r.pD)}.`);
    } else {
      const homeFav = r.pH > r.pA, fav = homeFav ? h : a, favP = homeFav ? r.pH : r.pA, dogP = homeFav ? r.pA : r.pH;
      const level = favP >= 0.6 ? "явный фаворит" : favP >= 0.45 ? "фаворит" : "небольшой фаворит";
      parts.push(`${esc(fav)} — ${level}${homeFav ? "" : ", даже на выезде"}: ${p(favP)} на победу. ` +
        `Ничья — ${p(r.pD)}, победа ${esc(homeFav ? a : h)} — ${p(dogP)}` +
        (dogP < 0.2 ? `, примерно 1 матч из ${Math.round(1 / dogP)}.` : "."));
    }
    let over = 0, h0 = 0, a0 = 0;
    r.matrix.forEach((row, i) => row.forEach((q, j) => { if (i + j >= 3) over += q; if (i === 0) h0 += q; if (j === 0) a0 += q; }));
    const btts = 1 - h0 - a0 + r.matrix[0][0];
    const [ti, tj, tp] = r.top[0];
    parts.push(`Ожидается около ${dec(r.lamH + r.lamA, 1)} гола на двоих: больше 2,5 — ${pct(over)}, обе забьют — ${pct(btts)}. ` +
      `Самый вероятный счёт ${ti}:${tj}, но и у него лишь ${pct(tp)}.`);
    const main = effects.find((e) => e.key !== "home_advantage" && pp(e.effect) >= 3);
    parts.push(main
      ? `Сильнее всего прогноз сдвигает фактор «${main.label.split(":")[0]}»: ${pp(main.effect)} п.п. в пользу ${esc(main.effect > 0 ? h : a)}.`
      : "Команды близки по всем факторам, поэтому главный перевес даёт домашнее поле.");
    return parts.map((s) => `<p>${s}</p>`).join("");
  }

  function renderOverview(h, a, r) {
    const effects = explain(h, a);
    $("overview-title").textContent = `${h} — ${a}`;
    $("ov-verdict").innerHTML = verdictText(h, a, r, effects);
    $("ov-left").textContent = `← в пользу ${h}`;
    $("ov-right").textContent = `в пользу ${a} →`;
    const maxAbs = Math.max(0.05, ...effects.map((e) => Math.abs(e.effect)));
    $("ov-factors").innerHTML = effects.map((e) => {
      const w = (Math.abs(e.effect) / maxAbs) * 50, home = e.effect >= 0;
      const value = pp(e.effect) < 1 ? "почти не влияет" : `${pp(e.effect)} п.п. → ${esc(home ? h : a)}`;
      return `<li class="factor"><div class="factor-head"><span>${esc(e.label)}</span><b>${value}</b></div>` +
        `<div class="factor-bar"><i class="${home ? "" : "away"}" style="${home ? "right" : "left"}:50%;width:${w.toFixed(1)}%"></i></div></li>`;
    }).join("");

    const key = h < a ? `${h}|${a}` : `${a}|${h}`, games = (data.h2h && data.h2h[key]) || [];
    let w = 0, d = 0, l = 0;
    $("ov-h2h").innerHTML = games.map(([date, gh, ga, hg, ag]) => {
      const mine = gh === h ? hg - ag : ag - hg;  // from the point of view of the selected home team
      const res = mine > 0 ? "w" : mine < 0 ? "l" : "d";
      if (res === "w") w++; else if (res === "l") l++; else d++;
      const label = res === "w" ? h : res === "l" ? a : "ничья";
      return `<li><time datetime="${date}">${ruDate(date)}</time><span class="teams-line">${esc(gh)} <b>${hg}:${ag}</b> ${esc(ga)}</span><span class="res ${res}" title="${esc(label)}">${esc(label)}</span></li>`;
    }).join("");
    $("ov-h2h-summary").textContent = games.length
      ? `Последние ${games.length} в лиге: победы ${h} — ${w}, ничьи — ${d}, победы ${a} — ${l}.`
      : "В лиге эти команды не встречались с 2014 года.";
  }

  // ------------------------------------------------------------------ my journal (this browser only)
  // Saved predictions are scored against this season's results in model.json: a prediction counts for
  // the first match of the same home and away team played AFTER the data it was made with.
  const JOURNAL_KEY = "fmp-journal";
  const OUTCOME = { H: 0, D: 1, A: 2 };
  let current = null;

  function loadJournal() { try { return JSON.parse(localStorage.getItem(JOURNAL_KEY) || "[]"); } catch (e) { return []; } }
  function storeJournal(j) { try { localStorage.setItem(JOURNAL_KEY, JSON.stringify(j)); return true; } catch (e) { return false; } }
  const sameFixture = (e, c) => e.home === c.home && e.away === c.away && e.data_through === c.data_through;

  function resultFor(e) {
    for (const [source, provisional] of [[data.results, false], [data.live_results, true]]) {
      const games = (source && source[e.league]) || [];
      const g = games.find(([date, h, a]) => h === e.home && a === e.away && date > e.data_through);
      if (g) {
        const [date, , , hg, ag] = g;
        return { date, hg, ag, provisional, outcome: hg > ag ? "H" : hg === ag ? "D" : "A" };
      }
    }
    return null;
  }

  // The same home-away pairing played in the last 14 days of the data: a prediction made now is for their NEXT meeting.
  function justPlayed(lg, h, a, through = data.data_through) {
    const games = (data.results && data.results[lg]) || [];
    const limit = new Date(new Date(through).getTime() - 14 * 86400000).toISOString().slice(0, 10);
    const g = games.filter(([date, gh, ga]) => gh === h && ga === a && date <= through && date >= limit).pop();
    return g ? { date: g[0], hg: g[3], ag: g[4] } : null;
  }

  function saveCurrent() {
    if (!current) return;
    if (!saveEntries([current])) $("save-pred").textContent = "Не удалось сохранить";
  }

  function markSaved() {
    const btn = $("save-pred");
    if (!btn || !current) return;
    const saved = loadJournal().some((e) => sameFixture(e, current));
    btn.dataset.saved = saved;
    btn.textContent = saved ? "Сохранено в журнал ✓" : "Сохранить в журнал";
  }

  // Exact score "guessed": the actual score was the most likely one, or within TIE_GAP of it. The score matrix
  // is rebuilt from the saved expected goals, so older entries get the mark too.
  function scoreHit(e, r) {
    const n = data.max_goals + 1;
    let top = 0, total = 0;
    const m = [...Array(n)].map((_, i) => [...Array(n)].map((_, j) => { const q = poissonPmf(i, e.xg[0]) * poissonPmf(j, e.xg[1]); total += q; return q; }));
    m.forEach((row) => row.forEach((q) => { if (q > top) top = q; }));
    const actual = r.hg < n && r.ag < n ? m[r.hg][r.ag] : 0;
    return actual > 0 && (top - actual) / total < TIE_GAP;
  }

  function renderJournal() {
    const j = loadJournal().slice().reverse();
    $("my-journal").hidden = false;
    $("mj-count").textContent = j.length ? `(${j.length})` : "";
    if (!j.length) {
      $("mj-table").innerHTML = "";
      $("mj-summary").textContent = "Пока пусто: нажмите «Сохранить в журнал» под прогнозом.";
      return;
    }
    let n = 0, hits = 0, scoreHits = 0;
    const rows = j.map((e) => {
      const r = resultFor(e), best = e.probs.indexOf(Math.max(...e.probs));
      const probs = e.probs.map((p) => Math.round(p * 100)).join(" · ");
      const before = e.played_before || (justPlayed(e.league, e.home, e.away, e.data_through) || {}).date;  // also for older entries
      const wait = before
        ? `ждёт следующей встречи<small>матч ${ruDate(before)} был до прогноза</small>`
        : `ждёт матча<small>прогноз на данных по ${ruDate(e.data_through)}</small>`;
      let res = `<td>${wait}</td><td>—</td>`;
      if (r) {
        n++; const hit = OUTCOME[r.outcome] === best; if (hit) hits++;
        const sh = scoreHit(e, r); if (sh) scoreHits++;
        res = `<td class="${sh ? "hit" : ""}">${r.hg}:${r.ag}${sh ? " ✓" : ""}<small class="${r.provisional ? "prov" : ""}">${sh ? "счёт угадан" : ruDate(r.date)}${r.provisional ? " · предв." : ""}</small></td>` +
              `<td class="${hit ? "hit" : ""}">${hit ? "угадан" : "мимо"}</td>`;
      }
      const cloud = token() ? `<span class="cloud" title="${e.synced ? "на GitHub" : "ещё не на GitHub"}">${e.synced ? "☁ ✓" : "☁ …"}</span>` : "";
      return `<tr><td>${esc(e.home)} — ${esc(e.away)}<small>сохранён ${ruDate(e.logged_at.slice(0, 10))}${cloud}</small></td><td>${probs}</td>${res}</tr>`;
    }).join("");
    $("mj-table").innerHTML = `<thead><tr><th scope="col">Матч</th><th scope="col">П1 · Н · П2, %</th><th scope="col">Счёт</th><th scope="col">Исход</th></tr></thead><tbody>${rows}</tbody>`;
    $("mj-summary").textContent = n
      ? `Сыграно ${n} из ${j.length}: исход угадан в ${hits}, точный счёт — в ${scoreHits}.` + (n < 20 ? " На такой выборке это в основном удача." : "")
      : "Ни один сохранённый матч ещё не сыгран.";
  }

  function downloadJournal() {
    const cols = ["logged_at", "data_through", "league", "home", "away", "p_home", "p_draw", "p_away", "xg_home", "xg_away", "source"];
    const q = (v) => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
    const lines = loadJournal().map((e) => [e.logged_at, e.data_through, e.league, e.home, e.away,
      ...e.probs.map((p) => p.toFixed(4)), e.xg[0].toFixed(3), e.xg[1].toFixed(3), "site"].map(q).join(","));
    const blob = new Blob([[cols.join(","), ...lines].join("\n") + "\n"], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "site_journal.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  // ------------------------------------------------------------------ auto-save to GitHub (optional)
  // With the owner's fine-grained token (this repository only, Contents: write), every saved prediction is
  // appended to reports/site_predictions.csv in the repository, which `python -m src.journal` reads too.
  // The token stays in this browser's localStorage and is sent only to api.github.com.
  const TOKEN_KEY = "fmp-gh-token";
  const SITE_FILE = "reports/site_predictions.csv";
  const CSV_COLS = ["logged_at", "data_through", "league", "home", "away", "p_home", "p_draw", "p_away", "xg_home", "xg_away", "source"];
  const REPO = (() => {
    const owner = location.hostname.endsWith(".github.io") ? location.hostname.split(".")[0] : "nightmrazz";
    const name = location.hostname.endsWith(".github.io") ? location.pathname.split("/")[1] : "football-match-predictor";
    return `${owner}/${name || "football-match-predictor"}`;
  })();
  let syncing = Promise.resolve();

  const token = () => { try { return localStorage.getItem(TOKEN_KEY) || ""; } catch (e) { return ""; } };
  const csvLine = (e) => [e.logged_at, e.data_through, e.league, e.home, e.away, ...e.probs.map((p) => p.toFixed(4)),
    e.xg[0].toFixed(3), e.xg[1].toFixed(3), "site"].map((v) => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v)).join(",");
  const b64encode = (text) => { let s = ""; for (const byte of new TextEncoder().encode(text)) s += String.fromCharCode(byte); return btoa(s); };
  const b64decode = (b64) => new TextDecoder().decode(Uint8Array.from(atob(b64.replace(/\n/g, "")), (c) => c.charCodeAt(0)));

  async function gh(path, options = {}) {
    const r = await fetch(`https://api.github.com/repos/${REPO}${path ? "/" + path : ""}`, {
      ...options, headers: { Accept: "application/vnd.github+json", Authorization: `Bearer ${token()}`, ...(options.headers || {}) } });
    if (r.status === 404 && !options.method) return null;
    if (!r.ok) throw new Error(`GitHub ${r.status}`);
    return r.json();
  }

  // Append the not-yet-synced predictions in one commit; retried once if the file changed meanwhile.
  async function pushPending(attempt = 0) {
    const j = loadJournal(), pending = j.filter((e) => !e.synced);
    if (!token() || !pending.length) return 0;
    const file = await gh(`contents/${SITE_FILE}`);
    const old = file ? b64decode(file.content) : CSV_COLS.join(",") + "\n";
    const text = old + (old.endsWith("\n") ? "" : "\n") + pending.map(csvLine).join("\n") + "\n";
    const label = pending.length === 1 ? `${pending[0].home} - ${pending[0].away}` : `${pending.length} predictions`;
    try {
      await gh(`contents/${SITE_FILE}`, { method: "PUT", body: JSON.stringify({
        message: `Add site prediction: ${label}`, content: b64encode(text), ...(file ? { sha: file.sha } : {}) }) });
    } catch (err) {
      if (attempt === 0 && /409|422/.test(err.message)) return pushPending(1);
      throw err;
    }
    const done = new Set(pending.map((e) => e.logged_at + e.home + e.away));
    storeJournal(loadJournal().map((e) => done.has(e.logged_at + e.home + e.away) ? { ...e, synced: true } : e));
    return pending.length;
  }

  function sync() {
    syncing = syncing.then(async () => {
      if (!token()) return;
      setGhStatus("Сохраняем на GitHub…");
      try {
        const n = await pushPending();
        setGhStatus(n ? `Сохранено на GitHub: ${n}.` : "Все прогнозы уже на GitHub.");
      } catch (err) {
        setGhStatus(err.message.includes("401") || err.message.includes("403")
          ? "GitHub отклонил токен: проверьте права (Contents: Read and write) и срок действия." : `Не удалось сохранить на GitHub (${err.message}). Прогноз остался в браузере, повторим при следующем сохранении.`, true);
      }
      renderJournal();
    });
    return syncing;
  }

  function setGhStatus(text, error = false) {
    const el = $("gh-status");
    el.textContent = `${text} Репозиторий: ${REPO}.`;
    el.classList.toggle("gh-error", error);
  }

  function renderGh() {
    const on = !!token();
    $("gh-off").hidden = on;
    $("gh-on").hidden = !on;
    $("mj-where").textContent = on
      ? "Прогнозы сохраняются в этом браузере и в файле reports/site_predictions.csv на GitHub."
      : "Прогнозы хранятся только в этом браузере. Результаты подставляются после еженедельного обновления сайта.";
  }

  async function connectGh() {
    const value = $("gh-token").value.trim();
    if (!value) return;
    try { localStorage.setItem(TOKEN_KEY, value); } catch (e) { return; }
    $("gh-token").value = "";
    renderGh();
    try {
      if (!(await gh(""))) throw new Error("not found");  // can the token see the repository at all?
      setGhStatus("Подключено.");
      sync();
    } catch (err) {
      setGhStatus("Токен не подошёл: проверьте, что он выдан на этот репозиторий.", true);
    }
  }

  // ------------------------------------------------------------------ upcoming fixtures ("Матчи тура")
  const LEAGUE_SHORT = { E0: "АПЛ", SP1: "Ла Лига", I1: "Серия А" };
  let fxLeague = "";

  function fixturePrediction(lg, h, a) {
    const r = predict(h, a);
    return { r, entry: { data_through: data.data_through, league: lg, home: h, away: a, probs: [r.pH, r.pD, r.pA], xg: [r.lamH, r.lamA] } };
  }

  function upcomingFixtures() {
    const now = new Date().toISOString();
    const out = [];
    for (const [lg, list] of Object.entries(data.fixtures || {}))
      for (const [start, h, a] of list)
        if (start > now && data.teams[h] && data.teams[a] && (!fxLeague || fxLeague === lg)) out.push({ lg, start, h, a });
    return out.sort((x, y) => x.start.localeCompare(y.start));
  }

  function renderFixtures() {
    const all = Object.values(data.fixtures || {}).flat();
    $("fixtures").hidden = all.length === 0;
    if (!all.length) return;
    const list = upcomingFixtures();
    const saved = loadJournal();
    const dayFmt = new Intl.DateTimeFormat("ru-RU", { weekday: "long", day: "numeric", month: "long" });
    const timeFmt = new Intl.DateTimeFormat("ru-RU", { hour: "2-digit", minute: "2-digit" });
    let html = "", day = "";
    for (const f of list) {
      const d = new Date(f.start), key = d.toDateString();
      if (key !== day) { if (day) html += "</div>"; day = key; html += `<div class="fx-day"><h3>${dayFmt.format(d)}</h3>`; }
      const { r, entry } = fixturePrediction(f.lg, f.h, f.a);
      const isSaved = saved.some((e) => sameFixture(e, entry));
      const fav = r.pH >= r.pA ? "h" : "a", [ti, tj] = r.top[0];
      const pct0 = (p) => Math.round(p * 100);
      html += `<div class="fx-row">
          <span class="fx-time">${timeFmt.format(d)}<small>${LEAGUE_SHORT[f.lg]}</small></span>
          <button type="button" class="fx-open" data-lg="${f.lg}" data-h="${esc(f.h)}" data-a="${esc(f.a)}" aria-label="Открыть прогноз ${esc(f.h)} — ${esc(f.a)}">
            <span class="fx-teams"><span class="${fav === "h" ? "fav" : ""}">${esc(f.h)}</span> — <span class="${fav === "a" ? "fav" : ""}">${esc(f.a)}</span></span>
            <span class="fx-mini" aria-hidden="true"><i class="h" style="width:${pct0(r.pH)}%"></i><i class="d" style="width:${pct0(r.pD)}%"></i><i class="a" style="width:${pct0(r.pA)}%"></i></span>
          </button>
          <span class="fx-probs">${pct0(r.pH)} · ${pct0(r.pD)} · ${pct0(r.pA)}<small>счёт ${ti}:${tj}</small></span>
          <button type="button" class="fx-save" data-lg="${f.lg}" data-h="${esc(f.h)}" data-a="${esc(f.a)}" data-saved="${isSaved}"
            aria-label="${isSaved ? "Сохранено" : "Сохранить"}: ${esc(f.h)} — ${esc(f.a)}">${isSaved ? "✓" : "Сохранить"}</button>
        </div>`;
    }
    if (day) html += "</div>";
    $("fx-list").innerHTML = html || `<p class="status">В ближайшие дни матчей этой лиги нет.</p>`;
    const unsaved = list.filter((f) => !saved.some((e) => sameFixture(e, fixturePrediction(f.lg, f.h, f.a).entry))).length;
    $("fx-save-all").disabled = unsaved === 0;
    $("fx-save-all").textContent = unsaved ? `Сохранить весь тур (${unsaved})` : "Весь тур сохранён ✓";
  }

  function saveEntries(entries) {
    const stamp = new Date().toISOString().slice(0, 19);
    let j = loadJournal();
    for (const e of entries) { j = j.filter((x) => !sameFixture(x, e)); j.push({ ...e, logged_at: stamp }); }
    if (!storeJournal(j)) return false;
    renderJournal(); markSaved(); renderFixtures(); sync();
    return true;
  }

  function openFixture(lg, h, a) {
    $(`league-${lg.toLowerCase()}`).checked = true;
    setLeague(lg, [h, a]);
    render();
    $("predict").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function init(json) {
    data = json;
    $("data-date").textContent = `Результаты по ${ruDate(data.data_through)}`;
    $("footer-date").textContent = `Результаты матчей по ${ruDate(data.data_through)}; модель обучена на матчах по ${ruDate(data.trained_through)}.`;
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(STORE_KEY) || "null"); } catch (e) {}
    const code = saved && data.leagues[saved.league] ? saved.league : "E0";
    $(`league-${code.toLowerCase()}`).checked = true;
    setLeague(code, saved && [saved.home, saved.away]);
    for (const el of [home, away, swapBtn]) el.disabled = false;
    document.querySelectorAll('input[name="league"]').forEach((i) => i.addEventListener("change", () => { setLeague(i.value); render(); }));
    home.addEventListener("change", render);
    away.addEventListener("change", render);
    swapBtn.addEventListener("click", () => { const h = home.value; home.value = away.value; away.value = h; render(); });
    $("predict").addEventListener("submit", (e) => e.preventDefault());
    $("mj-download").addEventListener("click", downloadJournal);
    $("gh-connect").addEventListener("click", connectGh);
    $("gh-disconnect").addEventListener("click", () => {
      try { localStorage.removeItem(TOKEN_KEY); } catch (e) {}
      renderGh(); renderJournal();
    });
    renderGh();
    if (token()) { setGhStatus("Подключено."); sync(); }
    $("mj-clear").addEventListener("click", () => {
      if (confirm("Удалить все сохранённые прогнозы из этого браузера?")) { storeJournal([]); renderJournal(); markSaved(); }
    });
    $("fx-list").addEventListener("click", (ev) => {
      const open = ev.target.closest(".fx-open"), save = ev.target.closest(".fx-save");
      if (open) openFixture(open.dataset.lg, open.dataset.h, open.dataset.a);
      if (save && save.dataset.saved !== "true") saveEntries([fixturePrediction(save.dataset.lg, save.dataset.h, save.dataset.a).entry]);
    });
    $("fx-save-all").addEventListener("click", () => {
      const saved = loadJournal();
      const todo = upcomingFixtures().map((f) => fixturePrediction(f.lg, f.h, f.a).entry).filter((e) => !saved.some((x) => sameFixture(x, e)));
      if (todo.length) saveEntries(todo);
    });
    document.querySelectorAll(".fx-filter .chip").forEach((c) => c.addEventListener("click", () => {
      fxLeague = c.dataset.league;
      document.querySelectorAll(".fx-filter .chip").forEach((x) => x.setAttribute("aria-pressed", String(x === c)));
      renderFixtures();
    }));
    render();
    renderJournal();
    renderFixtures();
  }

  function fail(err) {
    result.setAttribute("aria-busy", "false");
    status.className = "status error";
    status.textContent = "Не удалось загрузить модель. Обновите страницу через минуту; если ошибка повторится, прогноз можно сделать в командной строке (см. README на GitHub).";
    $("data-date").textContent = "";
    console.error(err);
  }

  fetch("data/model.json", { cache: "no-cache" })
    .then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
    .then(init)
    .catch(fail);

  // Light/dark toggle. Without a saved choice the page follows the system setting.
  $("theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("fmp-theme", root.dataset.theme); } catch (e) {}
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
