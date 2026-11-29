"use strict";

const $ = (id) => document.getElementById(id);
const US = 0; // "you" are seat 0 - rendered at the bottom

async function api(path, body) {
  const opt = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const res = await fetch(path, opt);
  return res.json();
}

// rank-first ordering (numbers grouped across suits), jokers last
function sortHand(cards) {
  return [...(cards || [])].sort((a, b) => {
    const ra = a.joker ? 99 : a.rank, rb = b.joker ? 99 : b.rank;
    if (ra !== rb) return ra - rb;
    return (a.suit ?? 9) - (b.suit ?? 9);
  });
}

// ---- card rendering ------------------------------------------------------ //
function cardEl(c, small) {
  const d = document.createElement("div");
  d.className = "card" + (small ? " small" : "") + (c.red ? " red" : "") + (c.joker ? " joker" : "");
  d.dataset.index = c.index;
  if (c.joker) {
    d.innerHTML = `<div class="r">JK</div>` + (c.as ? `<div class="as">${c.as}</div>` : "");
    if (c.as) d.title = `joker as ${c.as}`;
  } else {
    d.innerHTML = `<div class="r">${c.rank_label}</div><div class="s">${c.symbol}</div>`;
  }
  return d;
}

function cardBack(small) {
  const d = document.createElement("div");
  d.className = "card back" + (small ? " small" : "");
  return d;
}

function cardsRow(list, small, sort) {
  const wrap = document.createElement("div");
  wrap.className = "cards";
  const cards = sort ? sortHand(list) : (list || []);
  cards.forEach((c) => wrap.appendChild(cardEl(c, small)));
  if (cards.length === 0) wrap.appendChild(emptyDash());
  return wrap;
}

function meldEl(m) {
  const w = document.createElement("div");
  w.className = "meld";
  m.cards.forEach((c) => w.appendChild(cardEl(c, true)));
  const v = document.createElement("span");
  v.className = "mval";
  v.textContent = `${m.value}`;
  w.appendChild(v);
  return w;
}

function pairEl(p) {
  const w = document.createElement("div");
  w.className = "pairwrap";
  p.cards.forEach((c) => w.appendChild(cardEl(c, true)));
  return w;
}

function emptyDash() {
  const e = document.createElement("span");
  e.className = "empty";
  e.textContent = "-";
  return e;
}

// ---- status + zones ------------------------------------------------------ //
function chip(parent, html, cls) {
  const c = document.createElement("span");
  c.className = "chip" + (cls ? " " + cls : "");
  c.innerHTML = html;
  parent.appendChild(c);
}

function renderStatus(s) {
  const bar = $("statusbar");
  bar.innerHTML = "";
  chip(bar, `Players <b>${s.num_players}</b>`);
  chip(bar, `Baraj <b>${s.barrier}</b>`, s.barrier >= 101 ? "warn" : "");
  chip(bar, `Phase <b>${s.phase}</b>`);
  if (!s.over) chip(bar, `To act <b>${s.actor === US ? "YOU (P0)" : "P" + s.actor}</b>`, "good");
  if (s.double_declared) chip(bar, `double declared`, "warn");
  if (s.tur_declared) chip(bar, `TUR by P${s.tur_player}`, "warn");
  if (s.over) {
    const who = s.finisher === null ? "no finisher (stock exhausted)" : `P${s.finisher}`;
    chip(bar, `OVER - ${who} | ${s.finish_type}`, "good");
  }
}

// `act(action)` is called when the stock / discard zone is clicked (mode-specific)
function renderCenter(payload, act) {
  const s = payload.state;
  const swapped = s.gosterge_swapped_by !== null && s.gosterge_swapped_by !== undefined;
  const slot = swapped ? s.gosterge_slot : s.gosterge;
  $("gosterge").replaceChildren(slot ? cardEl(slot) : document.createTextNode("-"));
  $("gosterge").classList.toggle("swapped", swapped);
  $("gostergeSub").textContent = swapped ? `swapped by P${s.gosterge_swapped_by}` +
      (s.gosterge ? ` (took ${s.gosterge.label})` : "")
    : (s.gosterge_available ? "gösterge live" : "gösterge spent");
  $("stock").textContent = s.stock_size;
  $("discardTop").replaceChildren(discardPileEl(s));
  const owner = s.discard_size ? s.discard_by[s.discard_by.length - 1] : null;
  const fromDouble = owner !== null && s.players[owner] && s.players[owner].is_double;
  $("discardSub").textContent = s.discard_size
    ? `${s.discard_size} cards | last by P${owner}` +
      (s.discard_top_locked ? " | LOCKED (tur joker)" : "") +
      (fromDouble ? " | a double's card: only doubles may take it" : "")
    : "empty";

  const legal = payload.legal || [];
  wireZone($("stockZone"), legal.find((a) => a.kind === "draw_stock"), "Draw from stock", act);
  wireZone($("discardZone"), legal.find((a) => a.kind === "take_discard"), "Take top discard", act);
}

// the last few discards as a messy physical pile: each card gets a small rotation and offset
// seeded by its position in the pile (stable across re-renders); the top card lies almost
// straight so it stays readable
const PILE_SHOWN = 6;
function discardPileEl(s) {
  const pile = document.createElement("div");
  pile.className = "discard-pile";
  const all = s.discard || (s.discard_top ? [s.discard_top] : []);
  if (!all.length) {
    pile.classList.add("empty");
    pile.textContent = "-";
    return pile;
  }
  const start = Math.max(0, all.length - PILE_SHOWN);
  all.slice(start).forEach((c, k) => {
    const pos = start + k;                              // position in the whole pile
    const top = pos === all.length - 1;
    const h = (pos * 2654435761 + (c.index || 0) * 40503) >>> 0;   // cheap deterministic hash
    const rot = ((h % 37) - 18) * (top ? 0.25 : 1);     // degrees
    const dx = ((h >>> 6) % 15) - 7, dy = ((h >>> 11) % 11) - 5;
    const el = cardEl(c);
    el.classList.add("in-pile");
    if (!top) el.classList.add("under");
    el.style.transform = `translate(-50%, -50%) translate(${top ? dx / 3 : dx}px, ${top ? dy / 3 : dy}px) rotate(${rot}deg)`;
    el.style.zIndex = String(k + 1);
    if (top && s.discard_top_locked) el.classList.add("locked");
    pile.appendChild(el);
  });
  return pile;
}

function wireZone(zone, action, hint, act) {
  zone.classList.toggle("clickable", !!(action && act));
  let tag = zone.querySelector(".ztag");
  if (action && act) {
    if (!tag) { tag = document.createElement("div"); tag.className = "ztag"; zone.appendChild(tag); }
    tag.textContent = "▶ " + hint;
    zone.onclick = () => act(action);
  } else {
    if (tag) tag.remove();
    zone.onclick = null;
  }
}

// position of a seat relative to "you" (offset 0 = bottom)
function seatPosClass(offset, n) {
  if (n === 2) return offset === 0 ? "pos-bottom" : "pos-top";
  if (n === 3) return ["pos-bottom", "pos-right", "pos-left"][offset];
  return ["pos-bottom", "pos-right", "pos-top", "pos-left"][offset]; // n === 4
}

function playerEl(p, s) {
  const el = document.createElement("div");
  el.className = "player" + (p.seat === s.actor && !s.over ? " active" : "") +
    (p.seat === s.finisher ? " finisher" : "") + (p.seat === US ? " you" : "");

  const rel = p.seat === US ? "YOU" :
    (p.seat === (US + 1) % s.num_players ? "next →" :
     (p.seat === (US - 1 + s.num_players) % s.num_players ? "← prev" : ""));

  const head = document.createElement("div");
  head.className = "phead";
  head.innerHTML = `<span class="name">P${p.seat}</span>` +
    (rel ? `<span class="rel">${rel}</span>` : "") +
    (p.seat === s.starter ? `<span class="badge">starter</span>` : "");
  if (p.opened) head.insertAdjacentHTML("beforeend", `<span class="badge opened">opened</span>`);
  if (p.is_double) head.insertAdjacentHTML("beforeend", `<span class="badge double">double</span>`);
  head.insertAdjacentHTML("beforeend", `<span class="badge score">score ${p.score} | ${p.hand_size} cards${p.hand_penalty != null ? " | " + p.hand_penalty + "p" : ""}</span>`);
  el.appendChild(head);

  if (p.hand) {
    // the card drawn / picked up this turn sits at the right end, apart from the sorted hand
    const rc = s.received_card;
    const i = (rc && p.seat === s.to_act && !s.over) ? p.hand.findIndex((c) => c.index === rc.index) : -1;
    if (i >= 0) {
      const rest = p.hand.slice(0, i).concat(p.hand.slice(i + 1));
      const row = cardsRow(rest, false, true);
      const nc = cardEl(p.hand[i], false);
      nc.classList.add("drawn");
      nc.title = s.took_discard ? "picked up this turn" : "drawn this turn";
      row.appendChild(nc);
      el.appendChild(row);
    } else {
      el.appendChild(cardsRow(p.hand, false, true));   // rank-first sorted
    }
  } else {                                          // concealed: show card backs
    const backs = document.createElement("div");
    backs.className = "cards";
    for (let i = 0; i < p.hand_size; i++) backs.appendChild(cardBack(true));
    el.appendChild(backs);
  }

  if (p.staged && p.staged.length) {           // melds reserved this turn (popped from the hand)
    el.insertAdjacentHTML("beforeend", `<div class="rowlabel">Staging → (not laid yet)</div>`);
    const sg = document.createElement("div");
    p.staged.forEach((m) => { const e = meldEl(m); e.classList.add("staged"); sg.appendChild(e); });
    el.appendChild(sg);
  }

  if (p.melds.length) {
    el.insertAdjacentHTML("beforeend", `<div class="rowlabel">Melds</div>`);
    const melds = document.createElement("div");
    p.melds.forEach((m) => melds.appendChild(meldEl(m)));
    el.appendChild(melds);
  }

  if (p.pairs.length) {
    el.insertAdjacentHTML("beforeend", `<div class="rowlabel">Pairs</div>`);
    const pr = document.createElement("div");
    p.pairs.forEach((x) => pr.appendChild(pairEl(x)));
    el.appendChild(pr);
  }

  if (p.known && p.known.length) {
    el.insertAdjacentHTML("beforeend", `<div class="rowlabel">Known to everyone</div>`);
    el.appendChild(cardsRow(p.known, true, true));
  }
  return el;
}

function renderSeats(s) {
  const grid = $("tablegrid");
  grid.querySelectorAll(".player").forEach((e) => e.remove());   // keep .seat-center
  const n = s.num_players;
  s.players.forEach((p) => {
    const offset = (p.seat - US + n) % n;
    const el = playerEl(p, s);
    el.classList.add(seatPosClass(offset, n));
    grid.appendChild(el);
  });
  grid.dataset.n = n;
}

function renderBanner(s) {
  const banner = $("contestBanner");
  if (s.over || !s.contest_stage) { banner.classList.add("hidden"); return; }
  banner.classList.remove("hidden");
  banner.textContent = s.contest_stage === 1
    ? `Objection window: P${s.contest_discarder} may object to P${s.contest_taker} taking the discard.`
    : `P${s.contest_taker} was objected to - counter with double, or give it up and draw stock.`;
}

function renderLog(s) {
  const ol = $("log");
  ol.innerHTML = "";
  (s.log || []).forEach((line) => {
    const li = document.createElement("li");
    li.textContent = line;
    ol.appendChild(li);
  });
  ol.parentElement.scrollTop = ol.parentElement.scrollHeight;
}

function highlight(indices, on) {
  document.querySelectorAll("#table .card").forEach((el) => {
    if (indices.includes(Number(el.dataset.index))) el.classList.toggle("highlight", on);
  });
}

// ---- generic action widgets ---------------------------------------------- //
function hoverHighlight(el, idx) {
  if (!idx || !idx.length) return;
  el.addEventListener("mouseenter", () => highlight(idx, true));
  el.addEventListener("mouseleave", () => highlight(idx, false));
}

function textButton(label, detail, cls, idx, onClick) {
  const b = document.createElement("button");
  b.className = "actbtn" + (cls ? " " + cls : "");
  b.innerHTML = label + (detail ? `<span class="det">${detail}</span>` : "");
  hoverHighlight(b, idx);
  b.addEventListener("click", () => { highlight(idx || [], false); onClick(); });
  return b;
}

// a button that IS a card (discard / lay-off) or a small run of cards (a meld to stage)
function cardsButton(cards, detail, title, cls, onClick) {
  const b = document.createElement("button");
  b.className = "cardbtn" + (cls ? " " + cls : "");
  b.title = title;
  cards.forEach((c) => b.appendChild(cardEl(c, true)));
  if (detail) b.insertAdjacentHTML("beforeend", `<span class="det">${detail}</span>`);
  const idx = cards.map((c) => c.index);
  hoverHighlight(b, idx);
  b.addEventListener("click", () => { highlight(idx, false); onClick(); });
  return b;
}

function group(root, title, items, layout) {
  if (!items.length) return;
  const g = document.createElement("div");
  g.className = "actgroup";
  g.innerHTML = `<div class="ghead">${title}</div>`;
  const body = document.createElement("div");
  body.className = layout === "chips" ? "btnrow" : "btncol";
  items.forEach((x) => body.appendChild(x));
  g.appendChild(body);
  root.appendChild(g);
}

function lockActions() {
  $("actions").querySelectorAll("button").forEach((x) => (x.disabled = true));
}

function notice(root, text, cls) {
  const n = document.createElement("div");
  n.className = "notice" + (cls ? " " + cls : "");
  n.innerHTML = text;
  root.appendChild(n);
}

// ---- table render (shared by every mode) --------------------------------- //
// opts.act(action): what clicking the stock / discard does in this mode
// opts.actions():   fills the sidebar's action panel for this mode
function render(payload, opts = {}) {
  const s = payload.state;
  $("emptyState").classList.add("hidden");
  $("tablegrid").classList.remove("hidden");
  $("obsPanel").classList.add("hidden");   // watch mode re-shows it
  renderStatus(s);
  renderCenter(payload, opts.act);
  renderSeats(s);
  renderBanner(s);
  if (opts.actions) opts.actions();
  renderLog(s);
}

function emptyState(html, title) {
  $("statusbar").innerHTML = "";
  $("tablegrid").classList.add("hidden");
  const e = $("emptyState");
  e.innerHTML = html;
  e.classList.remove("hidden");
  $("panelTitle").textContent = title || "Actions";
  $("actions").innerHTML = "";
  $("log").innerHTML = "";
  $("contestBanner").classList.add("hidden");
  $("obsPanel").classList.add("hidden");
  $("replayBar").classList.add("hidden");
}

// =========================================================================== //
// mode: RULES SANDBOX (Python reference engine, all hands visible)
// =========================================================================== //
const SANDBOX = { payload: null };
const SANDBOX_GROUPS = [
  ["Objection", ["allow", "block_with_double", "counter_declare_double", "decline_and_draw_stock"]],
  ["Draw", ["draw_stock", "take_discard"]],
  ["Declare", ["declare_double", "declare_tur", "reveal_gosterge", "gosterge_swap"]],
  ["Open (one shot)", ["open_with", "open_pairs_with", "tur_finish"]],
  ["Lay down", ["lay_meld", "lay_pair"]],
  ["Lay off", ["lay_off"]],
];

async function sandboxAct(a) {
  showSandbox(await api("/api/action", a));
}

function showSandbox(payload) {
  SANDBOX.payload = payload;
  if (payload.config) {
    $("seed").value = payload.config.seed;
    $("numPlayers").value = payload.config.num_players;
  }
  if (MODE === "sandbox") renderSandbox();
}

function renderSandbox() {
  const payload = SANDBOX.payload;
  render(payload, { act: sandboxAct, actions: () => renderSandboxActions(payload) });
}

function renderSandboxActions(payload) {
  const s = payload.state, root = $("actions");
  $("replayBar").classList.add("hidden");
  $("panelTitle").innerHTML = s.over ? "Hand over" : `Legal actions <span class="accent">| P${s.actor}</span>`;
  root.innerHTML = "";
  if (s.over) { notice(root, "Start a new hand to continue.", "good"); return; }

  const byKind = {};
  payload.legal.forEach((a) => { (byKind[a.kind] = byKind[a.kind] || []).push(a); });
  SANDBOX_GROUPS.forEach(([title, kinds]) => {
    const items = [];
    kinds.forEach((k) => (byKind[k] || []).forEach((a) => {
      const cls = a.kind.startsWith("open") ? "open" : "";
      items.push(textButton(a.label, a.detail || (a.value !== undefined ? `${a.value}p` : ""),
                            cls, a.cards, () => sandboxAct(a)));
    }));
    group(root, title, items, "col");
  });
  const discards = (byKind.discard || []).map((a) =>
    cardsButton([KINDS[a.card]], "", a.label, "term", () => sandboxAct(a)));
  group(root, "Discard - ends the turn", discards, "chips");
}

// ---- hand editor (sandbox, P0) ------------------------------------------- //
let KINDS = [];        // all 53 card dicts (index === position)
let editHand = [];     // card indices being edited

async function loadKinds() {
  if (!KINDS.length) KINDS = await api("/api/kinds");
}

function renderPalette() {
  const root = $("palette");
  root.innerHTML = "";
  KINDS.forEach((c) => {
    const el = cardEl(c, true);
    el.classList.add("pick");
    el.title = "add " + c.label;
    el.addEventListener("click", () => { editHand.push(c.index); renderEditHand(); });
    root.appendChild(el);
  });
}

function renderEditHand() {
  const root = $("editHand");
  root.innerHTML = "";
  $("editCount").textContent = editHand.length;
  sortHand(editHand.map((i) => KINDS[i])).forEach((c) => {
    const el = cardEl(c, false);
    el.classList.add("rm");
    el.title = "remove " + c.label;
    el.addEventListener("click", () => {
      const idx = editHand.indexOf(c.index);
      if (idx >= 0) { editHand.splice(idx, 1); renderEditHand(); }
    });
    root.appendChild(el);
  });
  if (!editHand.length) root.innerHTML = `<span class="empty">(empty hand)</span>`;
}

async function openEditor() {
  await loadKinds();
  if (!$("palette").children.length) renderPalette();
  const cur = await api("/api/state");
  editHand = (cur.state.players[US].hand || []).map((c) => c.index);
  renderEditHand();
  $("editOverlay").classList.remove("hidden");
}

// =========================================================================== //
// mode: WATCH AGENTS (JAX engine self-play, all hands visible, step-through)
// =========================================================================== //
const AGENT = { frames: [], i: 0, timer: null, run: "", seed: 0 };

// table size for the agent modes (play / match / watch); every Players select shows the same value
let AGENT_P = 3;
try { AGENT_P = Number(localStorage.getItem("ellibir.players")) === 4 ? 4 : 3; } catch (e) { /* default */ }

function setAgentPlayers(n) {
  AGENT_P = Number(n) === 4 ? 4 : 3;
  document.querySelectorAll(".agentPlayers").forEach((s) => { s.value = String(AGENT_P); });
  try { localStorage.setItem("ellibir.players", String(AGENT_P)); } catch (e) { /* ignore */ }
}

async function agentLoadRuns() {
  const data = await api(`/api/agent/runs?players=${AGENT_P}`);
  ["agentRun", "playRun", "matchRun"].forEach((id) => {
    const sel = $(id);
    sel.innerHTML = "";
    (data.runs || []).forEach((r) => {
      const o = document.createElement("option");
      o.value = r; o.textContent = r.replace(/^heuristic: /, "");   // label it short
      sel.appendChild(o);
    });
    if (!data.runs || !data.runs.length) {
      const o = document.createElement("option");
      o.value = ""; o.textContent = data.error ? "(jax not available)" : "(no policies)";
      sel.appendChild(o);
    }
  });
}

function agentStop() {
  if (AGENT.timer) { clearInterval(AGENT.timer); AGENT.timer = null; }
  $("btnAgentAuto").textContent = "Auto ▶";
}

// final-result line: per-seat hand penalty (lower = better), winner, finish type
function agentResult(st) {
  const ps = st.players;
  const min = Math.min(...ps.map((p) => p.score));
  const winners = ps.filter((p) => p.score === min).map((p) => p.seat);
  const fin = st.finisher === null
    ? "stock exhausted - no finisher"
    : `P${st.finisher} finished | ${st.finish_type}`;
  const seats = ps.map((p) =>
    `<span class="${p.score === min ? "ws" : ""}">P${p.seat} <b>${p.score}p</b>` +
    `${p.is_double ? ' <span class="dbl">◆dbl</span>' : ""}</span>`).join(" | ");
  const win = winners.length === ps.length ? "everyone ties"
    : `winner ${winners.map((w) => "P" + w).join(" & ")}`;
  return `<div>🏁 ${fin}</div><div>${seats}</div>` +
    `<div><b class="win">${win}</b> <span class="muted">(lower penalty wins)</span></div>`;
}

function agentShow(i) {
  if (!AGENT.frames.length) return;
  AGENT.i = Math.max(0, Math.min(AGENT.frames.length - 1, i));
  const f = AGENT.frames[AGENT.i];
  if (MODE !== "watch") return;
  render({ state: f.state, legal: [] }, { actions: renderWatchPanel });
  renderObs(f.obs);     // the observation the seat-to-act sees in this frame
}

function renderWatchPanel() {
  const root = $("actions"), n = AGENT.frames.length - 1;
  const f = AGENT.frames[AGENT.i];
  $("panelTitle").innerHTML = `Replay <span class="accent">| ${AGENT.run.replace(/^heuristic: /, "")}</span>`;
  $("replayBar").classList.remove("hidden");
  $("agentFrame").textContent = `${AGENT.i} / ${n}`;
  root.innerHTML = "";
  // objection-contest moves also say what the seat passed on (so a decline doesn't look forced)
  notice(root, `<span class="muted">Move ${AGENT.i}:</span> ${f.move || ""}` +
    (f.alt ? `<div class="alt">↳ ${f.alt}</div>` : ""), f.alt ? "warn" : "");
  if (AGENT.i === n) {
    notice(root, f.state.over ? agentResult(f.state)
      : `<span class="muted">The game did not finish within the step cap.</span>`, "good");
  }
}

async function agentNew() {
  agentStop();
  const btn = $("btnAgentNew");
  btn.disabled = true; btn.textContent = "Playing…";
  try {
    const data = await api("/api/agent/new", {
      run_name: $("agentRun").value || undefined,
      seed: Number($("agentSeed").value) || 0, num_players: AGENT_P,
    });
    if (data.error) { emptyState(data.error, "Replay"); return; }
    AGENT.frames = data.frames || [];
    AGENT.run = data.run_name; AGENT.seed = data.seed;
    agentShow(0);
  } finally {
    btn.disabled = false; btn.textContent = "Play a game";
  }
}

function agentAuto() {
  if (AGENT.timer) { agentStop(); return; }
  if (AGENT.i >= AGENT.frames.length - 1) AGENT.i = -1;   // restart from the top if at the end
  $("btnAgentAuto").textContent = "⏸ Pause";
  AGENT.timer = setInterval(() => {
    if (AGENT.i >= AGENT.frames.length - 1) { agentStop(); return; }
    agentShow(AGENT.i + 1);
  }, 700);
}

// ---- agent observation panel (decoded policy input vector) --------------- //
function renderObs(obs) {
  const panel = $("obsPanel"), body = $("obsBody");
  if (!obs) { panel.classList.add("hidden"); return; }
  panel.classList.remove("hidden");
  $("obsSeat").textContent = `- P${obs.seat} to act | ${obs.dim} floats`;
  body.innerHTML = "";
  obs.blocks.forEach((b) => {
    const blk = document.createElement("div");
    blk.className = "obsblock";
    const h = document.createElement("div");
    h.className = "obshead";
    h.innerHTML = `${b.name} <span class="span">[${b.span[0]}:${b.span[1]}]</span>`;
    blk.appendChild(h);
    if (b.kind === "cards") {
      blk.appendChild(cardsRow(b.cards, true, true));
    } else if (b.kind === "card") {
      blk.appendChild(b.card ? cardEl(b.card, true) : emptyDash());
    } else if (b.kind === "seats") {
      b.rows.forEach((r) => {
        const row = document.createElement("div");
        row.className = "obsrow";
        row.innerHTML = `<b>${r.label}</b>` +
          (r.opened ? ' <span class="tag">opened</span>' : "") +
          (r.is_double ? ' <span class="tag dbl">double</span>' : "") +
          ` <span class="muted">${r.hand_size} cards | pairs ${r.pair_count} | melds ${r.meld_count}</span>`;
        blk.appendChild(row);
      });
    } else if (b.kind === "scalars") {
      const w = document.createElement("div");
      w.className = "obsscalars";
      b.items.forEach((it) => {
        const s = document.createElement("span");
        s.className = "obsscalar";
        s.innerHTML = `${it.label}: <b>${it.value}</b>`;
        w.appendChild(s);
      });
      blk.appendChild(w);
    }
    body.appendChild(blk);
  });
}

// =========================================================================== //
// mode: PLAY VS AGENT (you drive seat 0, the agent plays the rest, concealed)
// =========================================================================== //
const PLAY = { view: null };
const PLAY_LABELS = {
  draw_stock: "Draw from stock", take_discard: "Take the top discard",
  declare_double: "Declare double", declare_tur: "Declare tur (discard a joker)",
  reveal_gosterge: "Show the gösterge",
  gosterge_swap: "Swap the gösterge (then pick the card for its slot)",
  allow: "Allow the pickup", block_with_double: "Object - declare double",
  counter_declare_double: "Counter - declare double & take it",
  decline_and_draw_stock: "Give it up, draw from stock",
};
const PLAY_TEXT_GROUPS = [
  ["Objection", ["allow", "block_with_double", "counter_declare_double", "decline_and_draw_stock"]],
  ["Draw", ["draw_stock", "take_discard"]],
  ["Declare", ["declare_double", "declare_tur", "reveal_gosterge", "gosterge_swap"]],
];

// ---- opponent-move replay: the server returns one frame per agent move (when asked) and the
// page shows them one by one, `ANIM.delay` seconds apart, before the final position
const ANIM = { on: false, delay: 1.0, gen: 0 };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function loadAnim() {
  try {
    ANIM.on = localStorage.getItem("ellibir.anim") === "1";
    const d = parseFloat(localStorage.getItem("ellibir.animDelay"));
    if (d > 0) ANIM.delay = d;
  } catch (e) { /* storage unavailable */ }
  syncAnimControls();
}
function syncAnimControls() {
  document.querySelectorAll(".animToggle").forEach((x) => (x.checked = ANIM.on));
  document.querySelectorAll(".animDelay").forEach((x) => (x.value = ANIM.delay));
}
function wireAnimControls() {
  document.querySelectorAll(".animToggle").forEach((x) => x.addEventListener("change", () => {
    ANIM.on = x.checked;
    try { localStorage.setItem("ellibir.anim", ANIM.on ? "1" : "0"); } catch (e) { /* */ }
    syncAnimControls();
  }));
  document.querySelectorAll(".animDelay").forEach((x) => x.addEventListener("change", () => {
    const d = parseFloat(x.value);
    if (d > 0) ANIM.delay = Math.min(5, d);
    try { localStorage.setItem("ellibir.animDelay", String(ANIM.delay)); } catch (e) { /* */ }
    syncAnimControls();
  }));
}
// show each opponent move; returns false if a newer replay / game took over meanwhile
async function replayFrames(view, mode) {
  const frames = (view && view.frames) || [];
  const g = ++ANIM.gen;
  for (let i = 0; i < frames.length; i++) {
    if (g !== ANIM.gen || MODE !== mode) return false;
    const f = frames[i];
    render({ state: f.state, legal: [] }, { act: null, actions: () => {
      $("replayBar").classList.add("hidden");
      const root = $("actions");
      root.innerHTML = "";
      $("panelTitle").innerHTML = `Opponents moving <span class="accent">| ${i + 1} / ${frames.length}</span>`;
      notice(root, `<b>${f.move}</b>`);
    } });
    await sleep(ANIM.delay * 1000);
  }
  return g === ANIM.gen;
}

async function playAct(a) {
  lockActions();                                   // lock during the agent's reply
  const view = await api("/api/play/action", { index: a.index, animate: ANIM.on });
  if (await replayFrames(view, "play")) showPlay(view);
}

function showPlay(view) {
  PLAY.view = view;
  if (MODE === "play") renderPlay();
}

function renderPlay() {
  const view = PLAY.view;
  render({ state: view.state, legal: view.legal },
         { act: view.your_turn ? playAct : null, actions: () => renderPlayActions(view) });
}

function renderPlayActions(view) {
  const s = view.state, root = $("actions");
  $("replayBar").classList.add("hidden");
  root.innerHTML = "";
  if (s.over) {
    $("panelTitle").textContent = "Game over";
    notice(root, agentResult(s) + `<div class="muted">Press New game to play again.</div>`, "good");
    return;
  }
  if (!view.your_turn) {
    $("panelTitle").textContent = "Waiting";
    notice(root, `<span class="muted">P${s.actor} is thinking…</span>`);
    return;
  }
  $("panelTitle").innerHTML = `Your move <span class="accent">| ${s.phase} phase</span>`;
  if (view.notice) notice(root, "⚠ " + view.notice, "warn");

  legalGroups(root, view.legal, playAct);
}

// the legal actions of the seat on the clock, grouped (shared by play + demo)
function legalGroups(root, legal, onAct) {
  const byKind = {};
  legal.forEach((a) => { (byKind[a.kind] = byKind[a.kind] || []).push(a); });
  PLAY_TEXT_GROUPS.forEach(([title, kinds]) => {
    const items = [];
    kinds.forEach((k) => (byKind[k] || []).forEach((a) => {
      items.push(textButton(PLAY_LABELS[a.kind] || a.label, "", "", [], () => onAct(a)));
    }));
    group(root, title, items, "col");
  });
  // one-shot laydowns: each option is a complete opening / extra melds / go-out
  group(root, "Lay down (one shot)", (byKind.play || []).map((a) =>
    textButton(a.label, a.detail, "open", (a.cards || []).map((c) => c.index), () => onAct(a))), "col");
  group(root, "Lay off onto a meld", (byKind.lay_off || []).map((a) =>
    cardsButton(a.cards, "", a.label, "", () => onAct(a))), "chips");
  group(root, "Pick the card for the gösterge slot - your turn goes on", (byKind.gosterge_give || []).map((a) =>
    cardsButton(a.cards, "", a.label, "", () => onAct(a))), "chips");
  group(root, "Discard - ends the turn", (byKind.discard || []).map((a) =>
    cardsButton(a.cards, "", a.label, "term", () => onAct(a))), "chips");
}

// =========================================================================== //
// mode: PLAY MATCH (11 hands vs the agent, dealer rotates, running score sheet)
// =========================================================================== //
const MATCH = { view: null };

async function matchNew() {
  const btn = $("btnMatchNew");
  btn.disabled = true; btn.textContent = "Dealing…";
  try {
    agentStop();
    const view = await api("/api/match/new", {
      run_name: $("matchRun").value || undefined, seed: Number($("matchSeed").value) || 0,
      animate: ANIM.on, num_players: AGENT_P,
    });
    if (view.error) { emptyState(view.error, "Match"); return; }
    if (await replayFrames(view, "match")) showMatch(view);
  } finally { btn.disabled = false; btn.textContent = "New match"; }
}
async function matchAct(a) {
  lockActions();
  const view = await api("/api/match/action", { index: a.index, animate: ANIM.on });
  if (await replayFrames(view, "match")) showMatch(view);
}
async function matchNext() {
  lockActions();
  const view = await api("/api/match/next", { animate: ANIM.on });
  if (await replayFrames(view, "match")) showMatch(view);
}

function showMatch(view) {
  MATCH.view = view;
  if (MODE === "match") renderMatch();
}

function renderMatch() {
  const v = MATCH.view;
  render({ state: v.state, legal: v.legal }, { act: v.your_turn ? matchAct : null, actions: () => renderMatchActions(v) });
  renderScoreSheet(v.match, v.state.num_players);
}

function renderScoreSheet(m, P) {
  $("matchPanel").classList.remove("hidden");
  $("matchHand").textContent = `| hand ${m.hand} of ${m.hands} | lowest total wins`;
  const seats = [...Array(P).keys()];
  const head = `<thead><tr><th>#</th><th>Result</th>${seats.map((p) =>
    `<th class="${p === 0 ? "you" : ""}">P${p}${p === 0 ? " (you)" : ""}</th>`).join("")}</tr></thead>`;
  const rows = m.rows.map((r) => `<tr><td>${r.hand}</td><td>${r.result}</td>${seats.map((p) =>
    `<td>${r.points[p]}${r.doubles[p] ? '<span class="dbl">D</span>' : ""}<span class="tot">${r.totals[p]}</span></td>`).join("")}</tr>`);
  if (!m.hand_over) rows.push(`<tr class="current"><td>${m.hand}</td><td>in play | dealer P${m.dealer}</td>${seats.map(() => "<td>…</td>").join("")}</tr>`);
  const foot = `<tfoot><tr><td></td><td>Total</td>${seats.map((p) =>
    `<td class="${m.leaders.includes(p) ? "lead" : ""}">${m.totals[p]}</td>`).join("")}</tr></tfoot>`;
  $("matchTable").innerHTML = head + `<tbody>${rows.join("")}</tbody>` + foot;
}

function renderMatchActions(v) {
  const s = v.state, m = v.match, root = $("actions");
  $("replayBar").classList.add("hidden");
  root.innerHTML = "";
  if (m.hand_over) {
    const last = m.rows[m.rows.length - 1];
    const res = `Hand ${last.hand}: ${last.result}. Points this hand: ` +
      last.points.map((x, p) => `P${p} ${x}`).join(", ") + ".";
    if (m.match_over) {
      const order = [...m.totals.keys()].sort((a, b) => m.totals[a] - m.totals[b]);
      $("panelTitle").textContent = "Match over";
      notice(root, `<div>${res}</div><div class="win">Final: ` +
        order.map((p, i) => `${i + 1}. P${p}${p === 0 ? " (you)" : ""} - ${m.totals[p]}`).join(" | ") +
        `</div><div class="muted">Press New match to play again.</div>`, "good");
      return;
    }
    $("panelTitle").textContent = `Hand ${m.hand} of ${m.hands} over`;
    notice(root, `<div>${res}</div><div class="muted">Totals: ` +
      m.totals.map((x, p) => `P${p} ${x}`).join(", ") + "</div>", "good");
    group(root, "Next", [textButton(`Deal hand ${m.hand + 1}`, `dealer P${(m.dealer + 1) % s.num_players}`, "open", [], matchNext)], "col");
    return;
  }
  if (!v.your_turn) {
    $("panelTitle").textContent = "Waiting";
    notice(root, `<span class="muted">P${s.actor} is thinking…</span>`);
    return;
  }
  $("panelTitle").innerHTML = `Your move <span class="accent">| hand ${m.hand}/${m.hands} | ${s.phase} phase</span>`;
  if (v.notice) notice(root, "⚠ " + v.notice, "warn");
  legalGroups(root, v.legal, matchAct);
}

// =========================================================================== //
// mode: FEATURE DEMO (JAX engine, hand-built positions, all hands visible)
// =========================================================================== //
const DEMO = { view: null, list: [] };

async function demoLoadList() {
  const r = await api("/api/demo/list");
  DEMO.list = r.scenarios || [];
  const groups = {};
  DEMO.list.forEach((s) => { (groups[s.group] = groups[s.group] || []).push(s); });
  $("demoPick").innerHTML = Object.entries(groups).map(([g, items]) =>
    `<optgroup label="${g}">${items.map((s) => `<option value="${s.id}">${s.title}</option>`).join("")}</optgroup>`).join("");
}

async function demoLoad() {
  const btn = $("btnDemoLoad");
  btn.disabled = true;
  try { showDemo(await api("/api/demo/load", { id: $("demoPick").value })); }
  finally { btn.disabled = false; }
}
async function demoAct(a) { lockActions(); showDemo(await api("/api/demo/action", { index: a.index })); }
async function demoBot() { lockActions(); showDemo(await api("/api/demo/bot", {})); }

function showDemo(view) {
  DEMO.view = view;
  if (MODE === "demo") renderDemo();
}

function renderDemo() {
  const v = DEMO.view;
  render({ state: v.state, legal: v.legal }, { act: v.over ? null : demoAct, actions: () => renderDemoActions(v) });
}

function renderDemoActions(v) {
  const s = v.state, root = $("actions");
  $("replayBar").classList.add("hidden");
  root.innerHTML = "";
  notice(root, `<b>${v.scenario.title}</b><div class="muted" style="margin-top:4px">${v.scenario.explain}</div>`, "good");
  if (v.over) {
    $("panelTitle").textContent = "Hand over";
    notice(root, agentResult(s) + `<div class="muted">Load the scenario again to retry.</div>`, "good");
    return;
  }
  $("panelTitle").innerHTML = `P${v.actor} to act <span class="accent">| ${s.phase} phase</span>`;
  legalGroups(root, v.legal, demoAct);
}

async function playNew() {
  const btn = $("btnPlayNew");
  btn.disabled = true; btn.textContent = "Dealing…";
  try {
    agentStop();
    const view = await api("/api/play/new", {
      run_name: $("playRun").value || undefined, seed: Number($("playSeed").value) || 0,
      animate: ANIM.on, num_players: AGENT_P,
    });
    if (view.error) { emptyState(view.error, "Play"); return; }
    if (await replayFrames(view, "play")) showPlay(view);
  } finally { btn.disabled = false; btn.textContent = "New game"; }
}

// =========================================================================== //
// mode switching
// =========================================================================== //
let MODE = "play";

async function setMode(m) {
  MODE = m;
  try { localStorage.setItem("ellibir.mode", m); } catch (e) { /* storage unavailable */ }
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.mode === m));
  document.querySelectorAll(".modebar").forEach((b) => b.classList.toggle("hidden", b.dataset.mode !== m));
  agentStop();
  $("matchPanel").classList.toggle("hidden", m !== "match" || !MATCH.view);
  if (m === "match") {
    if (!MATCH.view) {                                  // resume a match the server still holds
      try { const cur = await api("/api/match/state"); if (cur && cur.match) MATCH.view = cur; } catch (e) { /* none */ }
    }
    $("matchPanel").classList.toggle("hidden", !MATCH.view);
    if (MATCH.view) renderMatch();
    else emptyState("Pick an opponent and press <b>New match</b>.<br>" +
      "<span class='muted'>11 hands vs the agent; the dealer rotates each hand; penalties add up on the score sheet " +
      "and the lowest total wins. You are P0 (bottom).</span>", "Match");
    return;
  }
  if (m === "play") {
    if (PLAY.view) renderPlay();
    else emptyState("Pick an opponent and press <b>New game</b>.<br>" +
      "<span class='muted'>You are P0 (bottom); the agent plays the other seats with hidden hands.</span>",
      "Play");
  } else if (m === "watch") {
    if (AGENT.frames.length) agentShow(AGENT.i);
    else emptyState("Pick a policy and press <b>Play a game</b>.<br>" +
      "<span class='muted'>It plays itself with every hand visible; step through with ◀ ▶ or the arrow keys.</span>",
      "Replay");
  } else if (m === "demo") {
    if (DEMO.view) renderDemo();
    else emptyState("Pick a feature and press <b>Load</b>.<br>" +
      "<span class='muted'>Each position is built to show one rule or engine feature. Every hand is visible; " +
      "you play whichever seat is on the clock, or press <b>Bot move</b>.</span>", "Feature demo");
  } else {
    if (!SANDBOX.payload) SANDBOX.payload = await api("/api/state");
    showSandbox(SANDBOX.payload);
  }
}

// =========================================================================== //
// boot
// =========================================================================== //
async function boot() {
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setMode(t.dataset.mode)));
  loadAnim();
  wireAnimControls();

  // sandbox
  $("btnNew").addEventListener("click", async () => {
    showSandbox(await api("/api/new", { num_players: Number($("numPlayers").value), seed: Number($("seed").value) }));
  });
  $("btnGosterge").addEventListener("click", async () => {
    showSandbox(await api("/api/new", { num_players: Number($("numPlayers").value), seed: Number($("seed").value), gosterge: true }));
  });
  $("btnRandom").addEventListener("click", async () => showSandbox(await api("/api/random_step", {})));
  $("btnAuto").addEventListener("click", async () => showSandbox(await api("/api/auto_finish", {})));
  $("btnEdit").addEventListener("click", openEditor);
  $("editClose").addEventListener("click", () => $("editOverlay").classList.add("hidden"));
  $("editOverlay").addEventListener("click", (e) => { if (e.target.id === "editOverlay") $("editOverlay").classList.add("hidden"); });
  $("editClear").addEventListener("click", () => { editHand = []; renderEditHand(); });
  $("editLoad").addEventListener("click", async () => {
    const cur = await api("/api/state");
    editHand = (cur.state.players[US].hand || []).map((c) => c.index);
    renderEditHand();
  });
  $("editApply").addEventListener("click", async () => {
    showSandbox(await api("/api/set_hand", { seat: US, cards: editHand }));
    $("editOverlay").classList.add("hidden");
  });

  // watch
  $("btnAgentNew").addEventListener("click", agentNew);
  $("btnAgentPrev").addEventListener("click", () => { agentStop(); agentShow(AGENT.i - 1); });
  $("btnAgentNext").addEventListener("click", () => { agentStop(); agentShow(AGENT.i + 1); });
  $("btnAgentAuto").addEventListener("click", agentAuto);
  document.addEventListener("keydown", (e) => {
    if (MODE !== "watch" || !AGENT.frames.length || /INPUT|SELECT/.test(e.target.tagName)) return;
    if (e.key === "ArrowLeft") { agentStop(); agentShow(AGENT.i - 1); }
    if (e.key === "ArrowRight") { agentStop(); agentShow(AGENT.i + 1); }
  });

  // play
  $("btnPlayNew").addEventListener("click", playNew);
  $("btnMatchNew").addEventListener("click", matchNew);

  // feature demo
  $("btnDemoLoad").addEventListener("click", demoLoad);
  $("btnDemoBot").addEventListener("click", demoBot);
  demoLoadList().catch((e) => console.error("demo list load failed", e));

  setAgentPlayers(AGENT_P);
  document.querySelectorAll(".agentPlayers").forEach((sel) => sel.addEventListener("change", () => {
    setAgentPlayers(sel.value);
    agentLoadRuns().catch((e) => console.error("agent runs load failed", e));
  }));
  agentLoadRuns().catch((e) => console.error("agent runs load failed", e));
  await loadKinds();                                // card dicts for the sandbox's discard chips
  renderPalette();
  let start = "play";
  try { start = localStorage.getItem("ellibir.mode") || "play"; } catch (e) { /* default */ }
  await setMode(["play", "match", "watch", "demo", "sandbox"].includes(start) ? start : "play");
}

boot();
