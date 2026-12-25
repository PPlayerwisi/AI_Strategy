let currentUser = "";
let currentLang = "en";
let state = null;
let cellSize = 34.0;
let minCellSize = 24.0;
let camX = 34.0, camY = 34.0;
let isPanning = false, panMoved = false, panStartX = 0, panStartY = 0;
let touchMode = null;
let touchMoved = false;
let touchStartX = 0, touchStartY = 0;
let pinchLastDist = 0;
let chartInstance = false;
const IS_DESKTOP_APP = new URLSearchParams(window.location.search).get("desktop") === "1";
let boardInitializedForMatch = false;
let pendingBuildType = null;
let towerFireArmed = false;
let simDelaySec = 0.50;
let simStepInFlight = false;
let simLoopTimeout = null;

const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");

const DOCK_ICONS = {
  heal: `<svg viewBox="0 0 24 24"><path d="M10 3h4v7h7v4h-7v7h-4v-7H3v-4h7V3z"/></svg>`,
  harvest: `<svg viewBox="0 0 24 24"><path d="M12 2L4 9l8 13 8-13-8-7zm0 3.2L16.6 9 12 16.8 7.4 9 12 5.2z"/></svg>`,
  tower: `<svg viewBox="0 0 24 24"><path d="M5 3h3v3h2V3h4v3h2V3h3v6l-2 2v10H7V11L5 9V3zm5 10v5h4v-5h-4z"/></svg>`,
  barracks: `<svg viewBox="0 0 24 24"><path d="M12 3L2 11h3v9h5v-6h4v6h5v-9h3L12 3zm0 4.5l3 2.5H9l3-2.5z"/></svg>`,
  castle: `<svg viewBox="0 0 24 24"><path d="M3 3h3v3h2V3h3v3h2V3h3v3h2V3h3v7l-2 2v9H5v-9L3 10V3zm7 11v7h4v-7h-4z"/></svg>`,
  demolish: `<svg viewBox="0 0 24 24"><path d="M13 2l-2 6-6-2 4 5-5 4 6 1-1 6 4-5 5 4-1-6 6-2-5-4 2-5-6 2-1-4z"/></svg>`,
  disband: `<svg viewBox="0 0 24 24"><path d="M12 2C7.5 2 4 5.5 4 10c0 2.8 1.5 5.2 3.8 6.6L8 21h8l.2-4.4C18.5 15.2 20 12.8 20 10c0-4.5-3.5-8-8-8zm-3 8a1.5 1.5 0 110-3 1.5 1.5 0 010 3zm6 0a1.5 1.5 0 110-3 1.5 1.5 0 010 3zm-5 5h4v2h-4v-2z"/></svg>`,
  worker: `<svg viewBox="0 0 24 24"><path d="M15.5 4l4.5 4.5-2.8 2.8-1.7-1.7-8.5 8.5-2.1-2.1 8.5-8.5-1.7-1.7L15.5 4z"/></svg>`,
  warrior: `<svg viewBox="0 0 24 24"><path d="M19 3l2 2-10 10 2 2-1.5 1.5-2.5-2.5-4 4L3 18l4-4-2.5-2.5L6 10l2 2L18 2l1 1z"/></svg>`,
  archer: `<svg viewBox="0 0 24 24"><path d="M4 4c7 1 14 8 15 15h-2c-1-6-7-12-13-13V4zm15 1L7 17l-2-2L17 3l2 2z"/></svg>`,
  fire: `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8" fill="none" stroke="#fff" stroke-width="2.2"/><circle cx="12" cy="12" r="2.5"/><path d="M12 1v4M12 19v4M1 12h4M19 12h4" stroke="#fff" stroke-width="2.2"/></svg>`,
  land: `<svg viewBox="0 0 24 24"><path d="M12 3L2 9l10 6 10-6-10-6zm0 10.5l-7.5-4.5L2 10.5l10 6 10-6-2.5-1.5L12 13.5zm0 4.5l-7.5-4.5L2 15l10 6 10-6-2.5-1.5L12 18z"/></svg>`,
  mountain: `<svg viewBox="0 0 24 24"><path d="M14 6l-3.8 5 2.9 3.8-1.6 1.2L7 10 1 18h22L14 6z"/></svg>`
};

function getCanvasCoords(e) {
  const rect = canvas.getBoundingClientRect();
  return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}

function getTouchCanvasCoords(touch) {
  const rect = canvas.getBoundingClientRect();
  return { x: touch.clientX - rect.left, y: touch.clientY - rect.top };
}

function isTileInList(r, c, list) {
  if (!list) return false;
  for (let i = 0; i < list.length; i++) {
    if (list[i][0] === r && list[i][1] === c) return true;
  }
  return false;
}

function getActiveBuildTiles() {
  if (!state || !state.inspector || !pendingBuildType) return [];
  if (pendingBuildType === "tower") return state.inspector.valid_tower_tiles || [];
  if (pendingBuildType === "barracks") return state.inspector.valid_barracks_tiles || [];
  return [];
}

function isSelectedDefenseTowerOnly() {
  if (!state || !state.selected_pos) return false;
  const [sr, sc] = state.selected_pos;
  const u = state.units ? state.units.find(unit => unit.r === sr && unit.c === sc) : null;
  if (u) return false;
  const st = state.structs ? state.structs.find(s => s.r === sr && s.c === sc) : null;
  return Boolean(st && st.type === 1);
}

function getVisibleAttackTiles() {
  if (!state || !state.valid_attacks) return [];
  if (isSelectedDefenseTowerOnly() && !towerFireArmed) {
    return [];
  }
  return state.valid_attacks;
}

function clampCamera() {
  const boardPx = 18.0 * cellSize;
  const margin = 1.0 * cellSize;
  const minX = canvas.width - boardPx - margin;
  const maxX = margin;
  camX = minX > maxX ? (canvas.width - boardPx) / 2.0 : Math.max(minX, Math.min(maxX, camX));

  const minY = canvas.height - boardPx - margin;
  const maxY = margin;
  camY = minY > maxY ? (canvas.height - boardPx) / 2.0 : Math.max(minY, Math.min(maxY, camY));
}

function resizeCanvas() {
  const pane = document.getElementById("left-pane");
  const appCont = document.getElementById("app-container");
  if (!pane || !appCont || !appCont.classList.contains("mode-game")) return;

  let side = 320;
  if (window.innerWidth > 900) {
    const rightPane = document.getElementById("right-pane");
    const rightW = rightPane ? rightPane.offsetWidth : 440;
    const minInspW = Math.max(240, Math.floor(window.innerWidth * 0.18));
    const availW = Math.max(280, window.innerWidth - rightW - minInspW);
    const availH = Math.max(280, window.innerHeight);
    side = Math.floor(Math.min(availW, availH));
    pane.style.width = `${side}px`;
    pane.style.height = `${window.innerHeight}px`;
  } else {
    pane.style.width = "100%";
    pane.style.height = "";
    const rect = pane.getBoundingClientRect();
    side = Math.max(240, Math.floor(Math.min(rect.width - 2, rect.height - 2)));
  }

  const prevMin = minCellSize;
  canvas.width = side;
  canvas.height = side;

  minCellSize = side / 20.0;
  if (!boardInitializedForMatch || cellSize < minCellSize || Math.abs(cellSize - prevMin) < 0.5) {
    cellSize = minCellSize;
    camX = cellSize;
    camY = cellSize;
    boardInitializedForMatch = true;
  }
  clampCamera();
  drawBoard();
}

window.addEventListener("resize", resizeCanvas);

canvas.addEventListener("contextmenu", e => e.preventDefault());

canvas.addEventListener("mousedown", e => {
  const pos = getCanvasCoords(e);
  if (e.button === 0) {
    const c = Math.floor((pos.x - camX) / cellSize);
    const r = Math.floor((pos.y - camY) / cellSize);
    if (r >= 0 && r < 18 && c >= 0 && c < 18) {
      if (state && state.is_simulation) {
        if (state.selected_pos && state.selected_pos[0] === r && state.selected_pos[1] === c) {
          state.selected_pos = null;
          updateUI();
        } else {
          simAction("select_tile", r, c);
        }
        return;
      }

      if (pendingBuildType) {
        const bTiles = getActiveBuildTiles();
        if (isTileInList(r, c, bTiles)) {
          const bMode = pendingBuildType;
          pendingBuildType = null;
          sendAct("build", r, c, bMode);
          return;
        }
        pendingBuildType = null;
      }

      if (state && state.selected_pos && state.selected_pos[0] === r && state.selected_pos[1] === c) {
        state.selected_pos = null;
        state.valid_moves = [];
        state.valid_attacks = [];
        pendingBuildType = null;
        towerFireArmed = false;
        updateUI();
        return;
      }
      pendingBuildType = null;
      towerFireArmed = false;
      sendAct("select_tile", r, c);
    } else if (state) {
      state.selected_pos = null;
      state.valid_moves = [];
      state.valid_attacks = [];
      pendingBuildType = null;
      towerFireArmed = false;
      updateUI();
    }
  } else if (e.button === 1 || e.button === 2) {
    isPanning = true;
    panMoved = false;
    panStartX = pos.x;
    panStartY = pos.y;
  }
});

window.addEventListener("mouseup", e => {
  if (isPanning && e.button === 2 && !panMoved) {
    if (state && state.is_simulation) {
      isPanning = false;
      return;
    }
    const pos = getCanvasCoords(e);
    const c = Math.floor((pos.x - camX) / cellSize);
    const r = Math.floor((pos.y - camY) / cellSize);
    if (r >= 0 && r < 18 && c >= 0 && c < 18) {
      if (pendingBuildType) {
        const bTiles = getActiveBuildTiles();
        if (isTileInList(r, c, bTiles)) {
          const bMode = pendingBuildType;
          pendingBuildType = null;
          sendAct("build", r, c, bMode);
        } else {
          pendingBuildType = null;
          updateUI();
        }
      } else if (isSelectedDefenseTowerOnly()) {
        if (towerFireArmed && isTileInList(r, c, state.valid_attacks)) {
          towerFireArmed = false;
          sendAct("order_tile", r, c);
        }
      } else {
        sendAct("order_tile", r, c);
      }
    }
  }
  isPanning = false;
});

canvas.addEventListener("mousemove", e => {
  if (!isPanning) return;
  const pos = getCanvasCoords(e);
  const dx = pos.x - panStartX;
  const dy = pos.y - panStartY;
  if (Math.hypot(dx, dy) > 5) {
    panMoved = true;
  }
  if (panMoved) {
    camX += dx;
    camY += dy;
    panStartX = pos.x;
    panStartY = pos.y;
    clampCamera();
    drawBoard();
  }
});

canvas.addEventListener("wheel", e => {
  e.preventDefault();
  const pos = getCanvasCoords(e);
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  const oldSize = cellSize;
  const maxSize = Math.max(96.0, minCellSize * 3.0);
  cellSize = Math.max(minCellSize, Math.min(maxSize, cellSize * factor));
  const ratio = cellSize / oldSize;
  camX = pos.x - (pos.x - camX) * ratio;
  camY = pos.y - (pos.y - camY) * ratio;
  clampCamera();
  drawBoard();
}, { passive: false });

canvas.addEventListener("touchstart", e => {
  e.preventDefault();
  if (e.touches.length === 1) {
    const pos = getTouchCanvasCoords(e.touches[0]);
    touchMode = "single";
    touchMoved = false;
    touchStartX = pos.x;
    touchStartY = pos.y;
  } else if (e.touches.length === 2) {
    touchMode = "pinch";
    touchMoved = true;
    const p1 = getTouchCanvasCoords(e.touches[0]);
    const p2 = getTouchCanvasCoords(e.touches[1]);
    pinchLastDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
  }
}, { passive: false });

canvas.addEventListener("touchmove", e => {
  e.preventDefault();
  if (touchMode === "single" && e.touches.length === 1) {
    const pos = getTouchCanvasCoords(e.touches[0]);
    const dx = pos.x - touchStartX;
    const dy = pos.y - touchStartY;
    if (Math.hypot(dx, dy) > 6) {
      touchMoved = true;
    }
    if (touchMoved) {
      camX += dx;
      camY += dy;
      touchStartX = pos.x;
      touchStartY = pos.y;
      clampCamera();
      drawBoard();
    }
  } else if (touchMode === "pinch" && e.touches.length === 2) {
    const p1 = getTouchCanvasCoords(e.touches[0]);
    const p2 = getTouchCanvasCoords(e.touches[1]);
    const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    if (pinchLastDist > 10 && dist > 10) {
      const midX = (p1.x + p2.x) / 2.0;
      const midY = (p1.y + p2.y) / 2.0;
      const factor = dist / pinchLastDist;
      const oldSize = cellSize;
      const maxSize = Math.max(96.0, minCellSize * 3.0);
      cellSize = Math.max(minCellSize, Math.min(maxSize, cellSize * factor));
      const ratio = cellSize / oldSize;
      camX = midX - (midX - camX) * ratio;
      camY = midY - (midY - camY) * ratio;
      clampCamera();
      drawBoard();
    }
    pinchLastDist = dist;
  }
}, { passive: false });

canvas.addEventListener("touchend", e => {
  e.preventDefault();
  if (touchMode === "single" && !touchMoved && e.changedTouches.length > 0) {
    const pos = getTouchCanvasCoords(e.changedTouches[0]);
    const c = Math.floor((pos.x - camX) / cellSize);
    const r = Math.floor((pos.y - camY) / cellSize);
    if (r >= 0 && r < 18 && c >= 0 && c < 18) {
      if (state && state.is_simulation) {
        if (state.selected_pos && state.selected_pos[0] === r && state.selected_pos[1] === c) {
          state.selected_pos = null;
          updateUI();
        } else {
          simAction("select_tile", r, c);
        }
        touchMode = null;
        return;
      }

      if (pendingBuildType) {
        const bTiles = getActiveBuildTiles();
        if (isTileInList(r, c, bTiles)) {
          const bMode = pendingBuildType;
          pendingBuildType = null;
          sendAct("build", r, c, bMode);
          return;
        }
        pendingBuildType = null;
      }

      const visAtks = getVisibleAttackTiles();
      if (state && (isTileInList(r, c, state.valid_moves) || isTileInList(r, c, visAtks))) {
        towerFireArmed = false;
        sendAct("order_tile", r, c);
      } else if (state && state.selected_pos && state.selected_pos[0] === r && state.selected_pos[1] === c) {
        state.selected_pos = null;
        state.valid_moves = [];
        state.valid_attacks = [];
        pendingBuildType = null;
        towerFireArmed = false;
        updateUI();
      } else {
        pendingBuildType = null;
        towerFireArmed = false;
        sendAct("select_tile", r, c);
      }
    } else if (state) {
      state.selected_pos = null;
      state.valid_moves = [];
      state.valid_attacks = [];
      pendingBuildType = null;
      towerFireArmed = false;
      updateUI();
    }
  }
  if (e.touches.length === 0) {
    touchMode = null;
  }
}, { passive: false });

window.addEventListener("beforeunload", () => {
  if (currentUser) {
    const blob = new Blob([JSON.stringify({ username: currentUser })], { type: "application/json" });
    navigator.sendBeacon("/api/leave_beacon", blob);
  }
});

function applyStaticLabels(t) {
  if (!t) return;
  document.title = t.pageTitle || "Faction Warfare RTS";
  document.getElementById("lbl-auth-title").textContent = t.authTitle;
  document.getElementById("lbl-auth-subtitle").textContent = t.authSubtitle;
  document.getElementById("auth-user").placeholder = t.usernameLabel;
  document.getElementById("auth-pass").placeholder = t.passwordLabel;
  document.getElementById("lbl-btn-login").textContent = t.btnLogin;
  document.getElementById("lbl-btn-reg").textContent = t.btnRegister;
  document.getElementById("lbl-btn-guest").textContent = t.btnGuest;

  document.getElementById("lbl-box-profile").textContent = t.boxProfile;
  const setBtn = document.getElementById("btn-settings");
  if (setBtn) setBtn.textContent = t.btnSettings || (currentLang === "uk" ? "Налаштування" : "Settings");
  document.getElementById("btn-guide").textContent = t.btnGuide || "Guide";
  document.getElementById("btn-logout").textContent = t.btnLogout || "Logout";
  document.getElementById("btn-lang").textContent = currentLang === "en" ? "UK" : "EN";

  document.getElementById("lbl-box-createroom").textContent = t.createRoomTitle;
  document.getElementById("room-name-inp").placeholder = t.roomNamePlaceholder;
  document.getElementById("room-pass-inp").placeholder = t.roomPasswordPlaceholder;
  document.getElementById("lbl-mode-2p").textContent = t.mode2P;
  document.getElementById("lbl-mode-4p").textContent = t.mode4P;
  const neuroLbl = document.getElementById("lbl-ai-neuro");
  if (neuroLbl) neuroLbl.textContent = t.aiModeNeuro || "Neuroplayers (PPO)";
  const botLbl = document.getElementById("lbl-ai-bot");
  if (botLbl) botLbl.textContent = t.aiModeBot || "Heuristic Bot";
  document.getElementById("lbl-fill-ai").textContent = t.fillAiCheck;
  document.getElementById("lbl-btn-createroom").textContent = t.btnCreateRoom;
  document.getElementById("lbl-btn-quickai").textContent = t.btnQuickAi || "AI Simulation";
  document.getElementById("lbl-box-roomslist").textContent = t.roomsListTitle;
  document.getElementById("btn-leave-room").textContent = t.btnLeaveRoom;

  document.getElementById("lbl-box-telemetry").textContent = t.boxTelemetry;
  document.getElementById("lbl-box-inspector").textContent = t.boxInspector;
  document.getElementById("b-stats").textContent = t.btnStats;
  document.getElementById("b-sim-stats").textContent = t.btnStats;
  document.getElementById("b-end").textContent = t.btnEnd;
  document.getElementById("b-surrender").textContent = t.btnSurrender || "Surrender";
  document.getElementById("b-backlobby").textContent = t.btnBackLobby || "Leave";

  document.getElementById("lbl-sim-box-title").textContent = t.simBoxTitle || "AI vs AI SIMULATION CONTROL";
  document.getElementById("btn-sim-prev").textContent = t.simStepPrev || "⏮ Prev Step";
  document.getElementById("btn-sim-next").textContent = t.simStepNext || "⏭ Next Step";
  document.getElementById("lbl-sim-delay").textContent = t.simDelayLabel || "Step Delay (sec, 0 = instant):";
  document.getElementById("lbl-sim-skip-evo").textContent = t.simSkipEvoWait || "Start next match immediately";
  document.getElementById("b-sim-stop").textContent = t.simStopBtn || "⏹ Stop Simulation";

  document.getElementById("lbl-modal-title").textContent = t.modalTitle;
  document.getElementById("btn-modal-close").textContent = t.btnClose;
  document.getElementById("lbl-guide-title").textContent = t.guideModalTitle || "Guide";
  document.getElementById("btn-guide-close").textContent = t.btnClose;
  if (t.guideHtml) {
    document.getElementById("guide-content").innerHTML = t.guideHtml;
  }
}

function renderFactionsGrid() {
  if (!state || !state.ui_text) return;
  const t = state.ui_text;
  const factions = state.factions || {};
  const isSim = Boolean(state.is_simulation);
  const isSim2P = isSim && (Number(state.sim_num_players || 2) !== 4);
  const gridEl = document.getElementById("factions-telemetry-grid");
  if (gridEl) {
    gridEl.className = isSim2P ? "factions-grid-4 sim-grid-2" : "factions-grid-4";
  }

  const barColors = {
    1: "linear-gradient(90deg, #eb3b5a, #ff6b81)",
    2: "linear-gradient(90deg, #0fbcf9, #4bcffa)",
    3: "linear-gradient(90deg, #2ecc71, #1dd1a1)",
    4: "linear-gradient(90deg, #f39c12, #feca57)"
  };

  for (let f = 1; f <= 4; f++) {
    const card = document.getElementById(`f-card-${f}`);
    if (!card) continue;

    if (isSim2P && f > 2) {
      card.style.display = "none";
      continue;
    }
    card.style.display = "flex";

    const fd = factions[String(f)];
    if (!fd) {
      card.className = `faction-square f-theme-${f} empty-slot`;
      card.innerHTML = "";
      continue;
    }

    const isMe = (!isSim && f === state.my_faction);
    const isTurn = (f === state.current_turn_faction && !state.match_finished && fd.alive);
    let classes = `faction-square f-theme-${f}`;
    if (isTurn) classes += " active-turn";
    if (!fd.alive) classes += " dead-faction";
    card.className = classes;

    let badgesHtml = "";
    if (isMe) {
      badgesHtml += `<span class="f-badge-you">${t.youTag || "YOU"}</span>`;
    }
    if (!fd.alive) {
      badgesHtml += `<span class="f-badge-dead">${t.deadTag || "DEAD"}</span>`;
    } else if (isTurn) {
      badgesHtml += `<span class="f-badge-turn">★ ${t.turnLabel || "TURN"}</span>`;
    }

    const hpPct = Math.max(0.0, Math.min(100.0, (fd.castle_hp / 25.0) * 100.0));
    const netClass = fd.net >= 0 ? "val-pos" : "val-neg";
    const netSign = fd.net >= 0 ? "+" : "";

    card.innerHTML = `
      <div class="f-sq-header">
        <div class="f-sq-title" title="F${f}: ${fd.controller}">F${f}: ${fd.controller}</div>
        <div class="f-sq-badges">${badgesHtml}</div>
      </div>
      <div class="f-hq-bar-wrap">
        <div class="f-hq-bar-fill" style="width: ${hpPct.toFixed(2)}%; background: ${barColors[f]};"></div>
        <div class="f-hq-bar-text">HQ: ${fd.castle_hp.toFixed(2)} / 25.00 HP</div>
      </div>
      <div class="f-metrics-grid">
        <div class="f-metric-pill">
          <span class="f-metric-lbl">${t.goldLabel || "Gold"}</span>
          <span class="f-metric-val val-gold">${fd.gold.toFixed(2)}$</span>
        </div>
        <div class="f-metric-pill">
          <span class="f-metric-lbl">${t.netLabel || "Net"}</span>
          <span class="f-metric-val ${netClass}">${netSign}${fd.net.toFixed(2)}$${t.perTurn || "/r"}</span>
        </div>
        <div class="f-metric-pill">
          <span class="f-metric-lbl">${t.landLabel || "Land"}</span>
          <span class="f-metric-val">${fd.tiles} <span class="val-pos">(+${fd.inc.toFixed(2)}$)</span></span>
        </div>
        <div class="f-metric-pill">
          <span class="f-metric-lbl">${t.armyLabel || "Army"}</span>
          <span class="f-metric-val">${fd.army} <span class="val-neg">(-${fd.upk.toFixed(2)}$)</span></span>
        </div>
      </div>
    `;
  }
}

function renderInspectorPanel() {
  const cont = document.getElementById("inspector-rich-content");
  if (!cont || !state || state.screen !== "game") return;

  const isUk = (currentLang === "uk");
  const factionColors = { 1: "#eb3b5a", 2: "#0fbcf9", 3: "#2ecc71", 4: "#feca57" };

  if (!state.selected_pos) {
    const emptyTitle = isUk ? "Об'єкт не обрано" : "No Object Selected";
    const emptySub = isUk
      ? "Натисніть ЛКМ (або тапніть) по будь-якій клітинці, юніту, вежі, казармі чи замку, щоб переглянути детальні характеристики."
      : "Left-click (or tap) any tile, unit, tower, barracks, or castle to inspect detailed statistics.";
    cont.innerHTML = `
      <div class="insp-empty-state">
        <div class="insp-empty-icon">${DOCK_ICONS.land}</div>
        <div class="insp-empty-title">${emptyTitle}</div>
        <div class="insp-empty-sub">${emptySub}</div>
      </div>
    `;
    return;
  }

  const [sr, sc] = state.selected_pos;
  const tType = state.terrain[sr][sc];
  const owner = state.territory[sr][sc];
  const effVal = state.eff_yields[sr][sc];
  const baseValues = { 0: 0.0, 1: 0.05, 2: 0.15, 3: 0.35 };
  const baseVal = baseValues[tType] !== undefined ? baseValues[tType] : 0.0;

  const terrainNamesUk = { 0: "Скелі (Непрохідні)", 1: "Рівнина", 2: "Родючі землі", 3: "Золота жила" };
  const terrainNamesEn = { 0: "Mountains (Impassable)", 1: "Plains", 2: "Fertile Land", 3: "Gold Vein" };
  const terrainName = isUk ? terrainNamesUk[tType] : terrainNamesEn[tType];

  let ownerLabel = isUk ? "Нейтральна територія" : "Neutral Territory";
  let ownerColor = "#8395a7";
  if (owner > 0 && state.factions && state.factions[String(owner)]) {
    const fd = state.factions[String(owner)];
    ownerLabel = `F${owner}: ${fd.controller}`;
    ownerColor = factionColors[owner] || "#0abde3";
  }

  const selectedUnit = state.units ? state.units.find(u => u.r === sr && u.c === sc) : null;
  const selectedStruct = state.structs ? state.structs.find(s => s.r === sr && s.c === sc) : null;

  let castleFaction = null;
  let castleHp = 0.0;
  if (state.factions) {
    for (const fk of Object.keys(state.factions)) {
      const fd = state.factions[fk];
      if (fd.alive && fd.castle_pos && fd.castle_pos[0] === sr && fd.castle_pos[1] === sc) {
        castleFaction = parseInt(fk);
        castleHp = fd.castle_hp;
        break;
      }
    }
  }

  let cardsHtml = "";

  if (selectedUnit) {
    const u = selectedUnit;
    const uStats = (state.config && state.config.unit_stats && state.config.unit_stats[u.type])
      ? state.config.unit_stats[u.type]
      : { cost: 3.0, upkeep: 0.4, max_hp: 4.0, move_range: 2, atk_range: 1, dmg: 1.0 };
    const disRatio = (state.config && state.config.disband_ratio) ? state.config.disband_ratio : 0.4;
    const refundVal = uStats.cost * disRatio;
    const refundPct = disRatio * 100.0;

    const unitNamesUk = { worker: "Робітник", warrior: "Піхотинець", archer: "Стрілець" };
    const unitNamesEn = { worker: "Worker", warrior: "Warrior", archer: "Archer" };
    const uTitle = isUk ? unitNamesUk[u.type] : unitNamesEn[u.type];
    const uIcon = DOCK_ICONS[u.type] || DOCK_ICONS.warrior;
    const uCol = factionColors[u.faction] || "#0fbcf9";
    const fCtrl = (state.factions && state.factions[String(u.faction)]) ? state.factions[String(u.faction)].controller : `F${u.faction}`;

    let statusText = isUk ? "ЗАВЕРШИВ ХІД" : "FINISHED TURN";
    let statusClass = "status-badge-done";
    if (u.ready) {
      if (!u.moved && !u.attacked) {
        statusText = isUk ? "ГОТОВИЙ (РУХ + АТАКА)" : "READY (MOVE + ATTACK)";
        statusClass = "status-badge-ready";
      } else if (u.moved && !u.attacked) {
        statusText = isUk ? "МОЖЕ АТАКУВАТИ" : "CAN ATTACK";
        statusClass = "status-badge-atk";
      } else {
        statusText = isUk ? "ГОТОВИЙ" : "READY";
        statusClass = "status-badge-ready";
      }
    }

    const hpPct = Math.max(0.0, Math.min(100.0, (u.hp / u.max_hp) * 100.0));
    const tilesWord = isUk ? "кліт." : "tiles";

    cardsHtml += `
      <div class="insp-section-card">
        <div class="insp-header-row">
          <div class="insp-entity-head">
            <div class="insp-avatar" style="background: ${uCol};">${uIcon}</div>
            <div class="insp-title-block">
              <span class="insp-entity-name">${uTitle}</span>
              <span class="insp-entity-sub">F${u.faction}: ${fCtrl}</span>
            </div>
          </div>
          <span class="insp-coord-pill">(${sr}, ${sc})</span>
        </div>

        <div class="insp-status-badge ${statusClass}">${statusText}</div>

        <div class="insp-hp-wrap">
          <div class="insp-hp-fill" style="width: ${hpPct.toFixed(2)}%;"></div>
          <div class="insp-hp-text">HP: ${u.hp.toFixed(2)} / ${u.max_hp.toFixed(2)} (${hpPct.toFixed(2)}%)</div>
        </div>

        <div class="insp-stats-grid">
          <div class="insp-stat-box">
            <span class="insp-stat-label">${isUk ? "Шкода атаки" : "Attack Damage"}</span>
            <span class="insp-stat-value">${uStats.dmg.toFixed(2)} HP</span>
          </div>
          <div class="insp-stat-box">
            <span class="insp-stat-label">${isUk ? "Ефективність" : "Efficiency"}</span>
            <span class="insp-stat-value val-gold">${u.efficiency.toFixed(2)}</span>
          </div>
          <div class="insp-stat-box">
            <span class="insp-stat-label">${isUk ? "Дальність руху" : "Move Range"}</span>
            <span class="insp-stat-value">${uStats.move_range} ${tilesWord}</span>
          </div>
          <div class="insp-stat-box">
            <span class="insp-stat-label">${isUk ? "Дальність атаки" : "Attack Range"}</span>
            <span class="insp-stat-value">${uStats.atk_range} ${tilesWord}</span>
          </div>
          <div class="insp-stat-box">
            <span class="insp-stat-label">${isUk ? "Утримання" : "Upkeep"}</span>
            <span class="insp-stat-value val-neg">-${uStats.upkeep.toFixed(2)}$${isUk ? "/р" : "/r"}</span>
          </div>
          <div class="insp-stat-box">
            <span class="insp-stat-label">${isUk ? "Вартість найму" : "Recruit Cost"}</span>
            <span class="insp-stat-value val-gold">${uStats.cost.toFixed(2)}$</span>
          </div>
          <div class="insp-stat-box full-row">
            <span class="insp-stat-label">${isUk ? "Повернення при розпуску" : "Disband Refund"}</span>
            <span class="insp-stat-value val-pos">+${refundVal.toFixed(2)}$ (${refundPct.toFixed(2)}% / ${uStats.cost.toFixed(2)}$)</span>
          </div>
        </div>
      </div>
    `;
  }

  if (castleFaction !== null) {
    const cCol = factionColors[castleFaction] || "#feca57";
    const fCtrl = (state.factions && state.factions[String(castleFaction)]) ? state.factions[String(castleFaction)].controller : `F${castleFaction}`;
    const hpPct = Math.max(0.0, Math.min(100.0, (castleHp / 25.0) * 100.0));
    const cTitle = isUk ? "Цитадель Фракції (Штаб)" : "Faction Castle (HQ)";
    const occupiedNote = selectedUnit
      ? (isUk ? "Зайнято юнітом (найм заблоковано)" : "Occupied by unit (recruitment blocked)")
      : (isUk ? "Вільний для найму підрозділів" : "Ready to recruit units");

    cardsHtml += `
      <div class="insp-section-card">
        <div class="insp-header-row">
          <div class="insp-entity-head">
            <div class="insp-avatar" style="background: ${cCol};">${DOCK_ICONS.castle}</div>
            <div class="insp-title-block">
              <span class="insp-entity-name">${cTitle}</span>
              <span class="insp-entity-sub">F${castleFaction}: ${fCtrl}</span>
            </div>
          </div>
          <span class="insp-coord-pill">(${sr}, ${sc})</span>
        </div>

        <div class="insp-hp-wrap">
          <div class="insp-hp-fill" style="width: ${hpPct.toFixed(2)}%;"></div>
          <div class="insp-hp-text">HQ: ${castleHp.toFixed(2)} / 25.00 HP (${hpPct.toFixed(2)}%)</div>
        </div>

        <div class="insp-stats-grid">
          <div class="insp-stat-box full-row">
            <span class="insp-stat-label">${isUk ? "Статус гарнізону" : "Garrison Status"}</span>
            <span class="insp-stat-value">${occupiedNote}</span>
          </div>
        </div>
      </div>
    `;
  } else if (selectedStruct) {
    const st = selectedStruct;
    const sConfig = (state.config && state.config.struct_stats && state.config.struct_stats[String(st.type)])
      ? state.config.struct_stats[String(st.type)]
      : (st.type === 1 ? { cost: 4.0, max_hp: 8.0, atk_range: 2, dmg: 2.0 } : { cost: 5.0, max_hp: 10.0, atk_range: 0, dmg: 0.0 });
    const demRatio = (state.config && state.config.demolish_ratio) ? state.config.demolish_ratio : 0.5;
    const sRefund = sConfig.cost * demRatio;
    const sRefundPct = demRatio * 100.0;

    const sTitle = st.type === 1
      ? (isUk ? "Оборонна Вежа" : "Defense Tower")
      : (isUk ? "Передова Казарма" : "Forward Barracks");
    const sIcon = st.type === 1 ? DOCK_ICONS.tower : DOCK_ICONS.barracks;
    const sCol = factionColors[st.owner] || "#0fbcf9";
    const fCtrl = (state.factions && state.factions[String(st.owner)]) ? state.factions[String(st.owner)].controller : `F${st.owner}`;
    const hpPct = Math.max(0.0, Math.min(100.0, (st.hp / sConfig.max_hp) * 100.0));
    const tilesWord = isUk ? "кліт." : "tiles";

    cardsHtml += `
      <div class="insp-section-card">
        <div class="insp-header-row">
          <div class="insp-entity-head">
            <div class="insp-avatar" style="background: ${sCol};">${sIcon}</div>
            <div class="insp-title-block">
              <span class="insp-entity-name">${sTitle}</span>
              <span class="insp-entity-sub">F${st.owner}: ${fCtrl}</span>
            </div>
          </div>
          <span class="insp-coord-pill">(${sr}, ${sc})</span>
        </div>

        <div class="insp-hp-wrap">
          <div class="insp-hp-fill" style="width: ${hpPct.toFixed(2)}%;"></div>
          <div class="insp-hp-text">HP: ${st.hp.toFixed(2)} / ${sConfig.max_hp.toFixed(2)} (${hpPct.toFixed(2)}%)</div>
        </div>

        <div class="insp-stats-grid">
          <div class="insp-stat-box">
            <span class="insp-stat-label">${isUk ? "Вартість" : "Build Cost"}</span>
            <span class="insp-stat-value val-gold">${sConfig.cost.toFixed(2)}$</span>
          </div>
          <div class="insp-stat-box">
            <span class="insp-stat-label">${st.type === 1 ? (isUk ? "Шкода пострілу" : "Fire Damage") : (isUk ? "Призначення" : "Function")}</span>
            <span class="insp-stat-value">${st.type === 1 ? `${sConfig.dmg.toFixed(2)} HP` : (isUk ? "Найм військ" : "Unit Spawn")}</span>
          </div>
          ${st.type === 1 ? `
          <div class="insp-stat-box full-row">
            <span class="insp-stat-label">${isUk ? "Дальність обстрілу" : "Attack Range"}</span>
            <span class="insp-stat-value">${sConfig.atk_range} ${tilesWord}</span>
          </div>` : ""}
          <div class="insp-stat-box full-row">
            <span class="insp-stat-label">${isUk ? "Повернення при знесенні" : "Demolish Refund"}</span>
            <span class="insp-stat-value val-pos">+${sRefund.toFixed(2)}$ (${sRefundPct.toFixed(2)}% / ${sConfig.cost.toFixed(2)}$)</span>
          </div>
        </div>
      </div>
    `;
  }

  const isBuiltUp = (castleFaction !== null || selectedStruct !== null);
  const landIcon = tType === 0 ? DOCK_ICONS.mountain : DOCK_ICONS.land;
  const yieldText = tType === 0
    ? "0.00$"
    : (isBuiltUp ? `+0.00$ (${isUk ? "база" : "base"} +${baseVal.toFixed(2)}$)` : `+${effVal.toFixed(2)}$${isUk ? "/раунд" : "/round"}`);

  cardsHtml += `
    <div class="insp-section-card">
      <div class="insp-header-row">
        <div class="insp-entity-head">
          <div class="insp-avatar" style="background: #222f3e; border-color: ${ownerColor};">${landIcon}</div>
          <div class="insp-title-block">
            <span class="insp-entity-name">${terrainName}</span>
            <span class="insp-entity-sub" style="color: ${ownerColor};">${ownerLabel}</span>
          </div>
        </div>
        ${(!selectedUnit && castleFaction === null && !selectedStruct) ? `<span class="insp-coord-pill">(${sr}, ${sc})</span>` : ""}
      </div>

      <div class="insp-stats-grid">
        <div class="insp-stat-box">
          <span class="insp-stat-label">${isUk ? "Дохід клітинки" : "Tile Yield"}</span>
          <span class="insp-stat-value val-pos">${yieldText}</span>
        </div>
        <div class="insp-stat-box">
          <span class="insp-stat-label">${isUk ? "Стан ділянки" : "Tile Status"}</span>
          <span class="insp-stat-value">${tType === 0 ? (isUk ? "Перешкода" : "Obstacle") : (isBuiltUp ? (isUk ? "Забудовано" : "Built-up") : (isUk ? "Вільна" : "Open"))}</span>
        </div>
      </div>
    </div>
  `;

  cont.innerHTML = cardsHtml;
}

function renderActionDock() {
  const dockEl = document.getElementById("unit-action-dock");
  if (!dockEl) return;

  if (!state || state.screen !== "game" || state.is_simulation || !state.selected_pos || !state.inspector || !state.ui_text) {
    dockEl.classList.add("hidden");
    dockEl.innerHTML = "";
    return;
  }

  const t = state.ui_text;
  const insp = state.inspector;
  const [sr, sc] = state.selected_pos;
  const turnActive = Boolean(state.is_my_turn && !state.match_finished && state.my_alive !== false);

  const selectedUnit = state.units ? state.units.find(u => u.r === sr && u.c === sc) : null;
  const selectedStruct = state.structs ? state.structs.find(s => s.r === sr && s.c === sc) : null;

  let isCastle = false;
  let castleOwner = null;
  if (state.factions) {
    for (const fk of Object.keys(state.factions)) {
      const fd = state.factions[fk];
      if (fd.alive && fd.castle_pos && fd.castle_pos[0] === sr && fd.castle_pos[1] === sc) {
        isCastle = true;
        castleOwner = parseInt(fk);
        break;
      }
    }
  }

  let items = [];

  if (selectedUnit) {
    const isMyUnit = (selectedUnit.faction === state.my_faction);
    const disRefund = insp.disband_refund_val > 0 ? `+${insp.disband_refund_val.toFixed(2)}$` : "";
    const demRefund = insp.demolish_refund_val > 0 ? `+${insp.demolish_refund_val.toFixed(2)}$` : "";
    const rawHeal = selectedUnit.max_hp * 0.25;
    const effHeal = selectedUnit.hp < selectedUnit.max_hp
      ? Math.min(selectedUnit.max_hp - selectedUnit.hp, rawHeal)
      : rawHeal;
    const healTitle = (t.dockHeal || "Heal").split("+")[0].trim();

    items.push({
      icon: DOCK_ICONS.heal,
      label: `${healTitle} +${effHeal.toFixed(2)} HP`,
      available: Boolean(turnActive && isMyUnit && insp.can_heal),
      activeMode: false,
      onClick: () => {
        pendingBuildType = null;
        sendAct("heal");
      }
    });

    if (selectedUnit.type === "worker") {
      items.push({
        icon: DOCK_ICONS.harvest,
        label: t.dockHarv || "Harvest",
        available: Boolean(turnActive && isMyUnit && insp.can_harvest),
        activeMode: false,
        onClick: () => {
          pendingBuildType = null;
          sendAct("harvest");
        }
      });
      items.push({
        icon: DOCK_ICONS.tower,
        label: t.dockTow || "Tower (4$)",
        available: Boolean(turnActive && isMyUnit && insp.can_build_tower),
        activeMode: (pendingBuildType === "tower"),
        onClick: () => {
          pendingBuildType = (pendingBuildType === "tower" ? null : "tower");
          updateUI();
        }
      });
      items.push({
        icon: DOCK_ICONS.barracks,
        label: t.dockBar || "Barracks (5$)",
        available: Boolean(turnActive && isMyUnit && insp.can_build_barracks),
        activeMode: (pendingBuildType === "barracks"),
        onClick: () => {
          pendingBuildType = (pendingBuildType === "barracks" ? null : "barracks");
          updateUI();
        }
      });
      items.push({
        icon: DOCK_ICONS.demolish,
        label: `${t.dockDem || "Demolish"} ${demRefund}`.trim(),
        available: Boolean(turnActive && isMyUnit && insp.can_demolish),
        activeMode: false,
        onClick: () => {
          pendingBuildType = null;
          sendAct("demolish");
        }
      });
    }

    items.push({
      icon: DOCK_ICONS.disband,
      label: `${t.dockDis || "Disband"} ${disRefund}`.trim(),
      available: Boolean(turnActive && isMyUnit && insp.can_disband),
      activeMode: false,
      onClick: () => {
        pendingBuildType = null;
        sendAct("disband");
      }
    });
  } else if (isCastle || (selectedStruct && selectedStruct.type === 2)) {
    const isMySpawner = isCastle ? (castleOwner === state.my_faction) : (selectedStruct.owner === state.my_faction);
    items.push({
      icon: DOCK_ICONS.worker,
      label: t.dockSwk || "Worker (3$)",
      available: Boolean(turnActive && isMySpawner && insp.can_spawn_worker),
      activeMode: false,
      onClick: () => sendAct("spawn", null, null, "worker")
    });
    items.push({
      icon: DOCK_ICONS.warrior,
      label: t.dockSwr || "Warrior (6$)",
      available: Boolean(turnActive && isMySpawner && insp.can_spawn_warrior),
      activeMode: false,
      onClick: () => sendAct("spawn", null, null, "warrior")
    });
    items.push({
      icon: DOCK_ICONS.archer,
      label: t.dockSar || "Archer (8.5$)",
      available: Boolean(turnActive && isMySpawner && insp.can_spawn_archer),
      activeMode: false,
      onClick: () => sendAct("spawn", null, null, "archer")
    });
  } else if (selectedStruct && selectedStruct.type === 1) {
    const canFire = Boolean(
      turnActive &&
      selectedStruct.owner === state.my_faction &&
      selectedStruct.ready &&
      state.valid_attacks &&
      state.valid_attacks.length > 0
    );
    if (!canFire) {
      towerFireArmed = false;
    }
    const cleanFireLabel = (t.dockTowerFire || "Fire").replace("(RMB)", "").replace("(ПКМ)", "").trim();
    items.push({
      icon: DOCK_ICONS.fire,
      label: cleanFireLabel,
      available: canFire,
      activeMode: Boolean(canFire && towerFireArmed),
      onClick: () => {
        if (canFire) {
          towerFireArmed = !towerFireArmed;
          updateUI();
        }
      }
    });
  }

  if (items.length === 0) {
    dockEl.classList.add("hidden");
    dockEl.innerHTML = "";
    return;
  }

  dockEl.innerHTML = "";
  for (const item of items) {
    const wrap = document.createElement("div");
    wrap.className = "dock-item";
    const circleClass = item.available
      ? (item.activeMode ? "dock-circle available active-mode" : "dock-circle available")
      : "dock-circle unavailable";
    wrap.innerHTML = `
      <div class="${circleClass}">${item.icon}</div>
      <div class="dock-label">${item.label}</div>
    `;
    wrap.addEventListener("click", e => {
      e.stopPropagation();
      if (item.available) {
        item.onClick();
      }
    });
    dockEl.appendChild(wrap);
  }
  dockEl.classList.remove("hidden");
}

function clearSimLoop() {
  if (simLoopTimeout) {
    clearTimeout(simLoopTimeout);
    simLoopTimeout = null;
  }
}

function scheduleNextSimStep() {
  clearSimLoop();
  if (!state || !state.is_simulation || state.sim_paused) return;
  const waitMs = state.sim_waiting_for_evo
    ? 750
    : Math.max(40, Math.round(simDelaySec * 1000.0));
  simLoopTimeout = setTimeout(async () => {
    if (!state || !state.is_simulation || state.sim_paused || simStepInFlight) return;
    await simAction("auto_step");
  }, waitMs);
}

function getSelectedRoomPlayers() {
  const modeControl = document.querySelector('input[name="room-mode"]:checked');
  return modeControl && parseInt(modeControl.value, 10) === 4 ? 4 : 2;
}

function getSelectedAiMode() {
  const aiControl = document.querySelector('input[name="ai-mode"]:checked');
  return aiControl && aiControl.value === "bot" ? "bot" : "neuroplayer";
}

async function startAiSimulation() {
  boardInitializedForMatch = false;
  pendingBuildType = null;
  towerFireArmed = false;
  const players = getSelectedRoomPlayers();
  const aiMode = getSelectedAiMode();
  await simAction("start", null, null, `${players}:${aiMode}`, players, aiMode);
}

async function simAction(action_type, r = null, c = null, param = null, num_players = null, ai_mode = null) {
  if (!currentUser) return;
  if (action_type === "auto_step" && simStepInFlight) return;
  simStepInFlight = true;
  try {
    const body = { username: currentUser, action_type, r, c, param };
    if (num_players !== null) body.num_players = num_players;
    if (ai_mode !== null) body.ai_mode = ai_mode;
    const res = await fetch("/api/simulation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
    state = await res.json();
    if (state.lang) currentLang = state.lang;
    updateUI();
  } catch (err) {
    console.error("Simulation action error:", err);
  } finally {
    simStepInFlight = false;
    if (state && state.is_simulation && !state.sim_paused) {
      scheduleNextSimStep();
    } else {
      clearSimLoop();
    }
  }
}

function updateSimDelay(val) {
  let num = parseFloat(val);
  if (isNaN(num) || num < 0.0) num = 0.0;
  if (num > 10.0) num = 10.0;
  simDelaySec = num;
  if (state && state.is_simulation && !state.sim_paused) {
    scheduleNextSimStep();
  }
}

function toggleSimSkipEvo(checked) {
  simAction("set_skip_evo_wait", null, null, checked ? "1" : "0");
}

async function initApp() {
  try {
    const res = await fetch("/api/init_user");
    const data = await res.json();
    if (data.suggested_guest) {
      document.getElementById("auth-user").value = data.suggested_guest;
    }
    if (data.lang) {
      currentLang = data.lang;
    }
    if (data.ui_text) {
      applyStaticLabels(data.ui_text);
    }
    if (IS_DESKTOP_APP) {
      await submitAuth("guest");
    }
  } catch (err) {
    console.error("Init error:", err);
  }
}

async function submitAuth(mode) {
  const user = document.getElementById("auth-user").value.trim();
  const pass = document.getElementById("auth-pass").value.trim();
  const errEl = document.getElementById("auth-error");
  errEl.textContent = "";

  try {
    const res = await fetch("/api/auth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, username: user, password: pass, lang: currentLang })
    });
    const data = await res.json();
    if (!data.ok) {
      errEl.textContent = data.error || "Authentication failed";
      return;
    }
    currentUser = data.state.username;
    currentLang = data.state.lang || currentLang;
    document.getElementById("auth-screen").style.display = "none";
    document.getElementById("app-container").style.display = "flex";
    state = data.state;
    updateUI();
  } catch (err) {
    errEl.textContent = "Network error";
  }
}

async function logoutUser() {
  clearSimLoop();
  if (currentUser) {
    if (state && state.is_simulation) {
      await simAction("stop");
    }
    await roomAction("leave");
  }
  currentUser = "";
  document.getElementById("app-container").style.display = "none";
  document.getElementById("auth-screen").style.display = "flex";
  document.getElementById("auth-pass").value = "";
}

async function toggleLanguage() {
  currentLang = currentLang === "en" ? "uk" : "en";
  await sendAct("set_lang", null, null, currentLang);
}

async function fetchState() {
  if (!currentUser) return;
  if (state && state.is_simulation && !state.sim_paused) return;
  try {
    const res = await fetch("/api/state", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: currentUser, action_type: "get", param: currentLang })
    });
    const newState = await res.json();
    if (state && state.selected_pos === null && newState.screen === "game") {
      newState.selected_pos = null;
      newState.valid_moves = [];
      newState.valid_attacks = [];
    }
    state = newState;
    if (state.lang) currentLang = state.lang;
    updateUI();
  } catch (err) {
    console.error("Fetch state error:", err);
  }
}

async function roomAction(action, extra = {}) {
  try {
    const res = await fetch("/api/rooms", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: currentUser, action, ...extra })
    });
    const data = await res.json();
    if (!data.ok) {
      alert(data.error || "Room action error");
      return;
    }
    if (action === "start" || action === "rematch") {
      boardInitializedForMatch = false;
      pendingBuildType = null;
      towerFireArmed = false;
    }
    state = data.state;
    updateUI();
  } catch (err) {
    console.error("Room action error:", err);
  }
}

function startQuickMatch() {
  const players = getSelectedRoomPlayers();
  const aiMode = getSelectedAiMode();
  boardInitializedForMatch = false;
  pendingBuildType = null;
  towerFireArmed = false;
  roomAction("quick_bot_match", { max_players: players, ai_mode: aiMode });
}

function applyDesktopLayout() {
  if (!IS_DESKTOP_APP) return;
  const hideIds = [
    "room-name-inp", "room-pass-inp", "lbl-btn-createroom",
    "room-fill-ai", "lbl-fill-ai",
    "rooms-list-container", "lbl-box-roomslist", "btn-logout"
  ];
  for (const id of hideIds) {
    const node = document.getElementById(id);
    if (node) {
      const wrapper = node.closest("label, .lobby-rooms-box, input") || node;
      wrapper.style.display = "none";
    }
  }
  const play = document.getElementById("btn-play-vs-ai");
  if (play) play.textContent = currentLang === "uk" ? "Грати проти ШІ" : "Play vs AI";
  const createTitle = document.getElementById("lbl-box-createroom");
  if (createTitle) createTitle.textContent = currentLang === "uk" ? "Нова гра" : "New Game";
  const lobby = document.getElementById("lobby-panel");
  if (lobby) lobby.classList.add("desktop-lobby");
}

function createRoom() {
  const name = document.getElementById("room-name-inp").value.trim();
  const pass = document.getElementById("room-pass-inp").value.trim();
  const modeVal = document.querySelector('input[name="room-mode"]:checked').value;
  const fillAi = document.getElementById("room-fill-ai").checked;

  roomAction("create", {
    room_name: name,
    max_players: parseInt(modeVal),
    is_private: pass.length > 0,
    password: pass,
    fill_ai: fillAi,
    ai_mode: getSelectedAiMode()
  });
}

async function joinRoom(rid, isPriv) {
  let pass = "";
  if (isPriv) {
    pass = prompt("Enter room password:") || "";
  }
  boardInitializedForMatch = false;
  pendingBuildType = null;
  towerFireArmed = false;
  await roomAction("join", { room_id: rid, password: pass });
}

async function confirmSurrender() {
  const msg = (state && state.ui_text && state.ui_text.surrenderConfirm)
    ? state.ui_text.surrenderConfirm
    : "Are you sure you want to surrender?";
  if (confirm(msg)) {
    await sendAct("surrender");
  }
}

async function sendAct(action_type, r = null, c = null, param = null) {
  if (!currentUser) return;
  try {
    const res = await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: currentUser, action_type, r, c, param })
    });
    state = await res.json();
    if (state.lang) currentLang = state.lang;
    updateUI();
  } catch (err) {
    console.error("Action error:", err);
  }
}

function updateUI() {
  if (!state || !state.ui_text) return;
  const t = state.ui_text;
  applyStaticLabels(t);

  applyDesktopLayout();
  const ratingText = state.base_rating_applicable === false
    ? (currentLang === "uk" ? " · рейтинг 1v1 не змінюється в режимі 4 гравців" : " · 1v1 rating unchanged in 4-player mode")
    : ` (${t.baseLabel}: ${Number(state.base_rating || 0).toFixed(2)})`;
  document.getElementById("current-user-display").textContent = `${state.username}${ratingText}`;

  const screen = state.screen || "lobby";
  const appCont = document.getElementById("app-container");
  const lobbyPanel = document.getElementById("lobby-panel");
  const roomLobbyPanel = document.getElementById("room-lobby-panel");
  const gamePanel = document.getElementById("game-control-panel");
  const simBox = document.getElementById("sim-control-box");
  const humanFooter = document.getElementById("human-footer-buttons");

  if (screen === "lobby") {
    clearSimLoop();
    appCont.className = "mode-menu";
    lobbyPanel.style.display = "grid";
    roomLobbyPanel.style.display = "none";
    gamePanel.style.display = "none";
    pendingBuildType = null;
    towerFireArmed = false;
    renderActionDock();

    const listCont = document.getElementById("rooms-list-container");
    listCont.innerHTML = "";
    if (!state.rooms || state.rooms.length === 0) {
      listCont.innerHTML = `<div style="color: #8395a7; font-size: 13px; text-align:center; padding: 30px 10px;">${t.emptyRooms}</div>`;
    } else {
      for (const rm of state.rooms) {
        const card = document.createElement("div");
        card.className = "room-card";
        const stText = rm.status === "waiting" ? t.statusWaiting : (rm.status === "playing" ? t.statusPlaying : t.statusFinished);
        card.innerHTML = `
          <div class="room-info">
            <h4>${rm.name} (${rm.max_players}P) ${rm.is_private ? '🔒' : ''}</h4>
            <p>${t.playersCount}: ${rm.filled_slots}/${rm.max_players} | ${t.hostLabel}: ${rm.host} | ${stText}</p>
          </div>
          <button class="auth-btn" style="padding: 7px 16px; flex: none;" onclick="joinRoom('${rm.room_id}', ${rm.is_private})">${t.btnJoin}</button>
        `;
        listCont.appendChild(card);
      }
    }
  } else if (screen === "room_lobby") {
    clearSimLoop();
    appCont.className = "mode-menu";
    lobbyPanel.style.display = "none";
    roomLobbyPanel.style.display = "flex";
    gamePanel.style.display = "none";
    pendingBuildType = null;
    towerFireArmed = false;
    renderActionDock();

    const rm = state.room;
    document.getElementById("room-lobby-title").textContent = `${t.roomLobbyTitle} ${rm.name} (${rm.max_players}P)`;
    const slotsCont = document.getElementById("room-slots-container");
    slotsCont.innerHTML = "";

    for (const slot of rm.slots) {
      const row = document.createElement("div");
      row.className = "slot-row";
      let statusDesc = t.slotEmpty;
      if (slot.kind === "human") {
        statusDesc = `👤 ${slot.username}`;
      } else if (slot.kind === "ai") {
        statusDesc = `🤖 ${slot.username} (R: ${slot.ai_rating.toFixed(2)})`;
      }

      let btnHtml = "";
      if (slot.kind === "empty") {
        btnHtml = `<button class="auth-btn" style="font-size:11px; padding:5px 10px;" onclick="roomAction('switch_slot', {slot_faction: ${slot.faction}})">${t.btnTakeSlot}</button>`;
        if (state.is_host) {
          btnHtml += ` <button class="auth-btn" style="font-size:11px; padding:5px 10px; background:#f39c12;" onclick="roomAction('add_ai', {slot_faction: ${slot.faction}})">${t.btnAddAi}</button>`;
        }
      } else if (state.is_host && slot.username !== state.username) {
        btnHtml = `<button class="auth-btn" style="font-size:11px; padding:5px 10px; background:#eb3b5a; color:#fff;" onclick="roomAction('kick_slot', {slot_faction: ${slot.faction}})">${t.btnKick}</button>`;
      }

      row.innerHTML = `<span>Faction #${slot.faction}: <b>${statusDesc}</b></span> <span>${btnHtml}</span>`;
      slotsCont.appendChild(row);
    }

    const startBtn = document.getElementById("btn-start-game");
    if (state.is_host) {
      startBtn.style.display = "block";
      startBtn.disabled = !state.can_start;
      startBtn.textContent = rm.status === "finished" ? "Rematch" : t.btnStartGame;
    } else {
      startBtn.style.display = "none";
    }
  } else if (screen === "game") {
    const switchedToGame = (appCont.className !== "mode-game");
    appCont.className = "mode-game";
    lobbyPanel.style.display = "none";
    roomLobbyPanel.style.display = "none";
    gamePanel.style.display = "flex";

    if (switchedToGame) {
      resizeCanvas();
    }

    if (pendingBuildType && getActiveBuildTiles().length === 0) {
      pendingBuildType = null;
    }

    const isSim = Boolean(state.is_simulation);
    const bannerEl = document.getElementById("turn-status-banner");

    if (isSim) {
      simBox.style.display = "flex";
      humanFooter.style.display = "none";

      if (state.sim_waiting_for_evo) {
        bannerEl.className = "turn-banner turn-finished";
        bannerEl.textContent = t.simWaitingEvoBanner || "🧬 ANALYZING MATCH & EVOLVING NEW MODEL...";
      } else if (state.sim_paused) {
        bannerEl.className = "turn-banner turn-wait";
        bannerEl.textContent = `${t.simPausedBanner || "⏸ SIMULATION PAUSED"} (${state.sim_cursor + 1}/${state.sim_history_len})`;
      } else if (state.match_finished) {
        bannerEl.className = "turn-banner turn-finished";
        bannerEl.textContent = `${t.matchFinishedBanner}${state.winner_name || ("F" + state.winner_faction)}`;
      } else {
        bannerEl.className = "turn-banner turn-my";
        bannerEl.textContent = `${t.simActiveBanner || "🤖 AI SIMULATION — TURN: "}F${state.current_turn_faction} (${state.current_turn_user})`;
      }

      const isUk = (currentLang === "uk");
      const simPlayers = Number(state.sim_num_players || 2);
      const isResearch1v1 = Boolean(state.research_eligible !== false && simPlayers === 2);
      const simTitleEl = document.getElementById("lbl-sim-box-title");
      if (simTitleEl) {
        simTitleEl.textContent = isResearch1v1
          ? (t.simBoxTitle || "AI vs AI SIMULATION CONTROL (TARGET WR: 40%–60%)")
          : (t.simBoxTitle4P || (isUk ? "ПУЛЬТ ШІ СИМУЛЯЦІЇ (4 ГРАВЦІ — БЕЗ DDA)" : "AI vs AI SIMULATION (4 PLAYERS — NO DDA)"));
      }
      if (isResearch1v1) {
        const wr1 = state.sim_f1_winrate !== undefined && state.sim_f1_winrate !== null ? state.sim_f1_winrate : 50.0;
        const wr2 = state.sim_f2_winrate !== undefined && state.sim_f2_winrate !== null ? state.sim_f2_winrate : 50.0;
        const wrBalanced = (wr1 >= 40.0 && wr1 <= 60.0);
        const wrCol = wrBalanced ? "val-pos" : "val-gold";
        document.getElementById("sim-balance-summary").innerHTML =
          `<div><b>${isUk ? "Партій" : "Matches"}:</b> ${state.sim_matches || 0} &nbsp;|&nbsp; <b>${isUk ? "Крок" : "Step"}:</b> ${(state.sim_cursor || 0) + 1} / ${state.sim_history_len || 1}</div>` +
          `<div><b>F1:</b> ${state.sim_f1_wins || 0} W (<span class="${wrCol}">${wr1.toFixed(2)}%</span>) &nbsp;|&nbsp; <b>F2:</b> ${state.sim_f2_wins || 0} W (<span class="${wrCol}">${wr2.toFixed(2)}%</span>)</div>`;
        document.getElementById("telemetry-text").textContent =
          `${t.turnLabel}: ${state.turn}/${state.max_turns} | F1 WR: ${wr1.toFixed(2)}%`;
      } else {
        const fw = state.sim_faction_wins || {};
        document.getElementById("sim-balance-summary").innerHTML =
          `<div><b>${isUk ? "Партій (4P)" : "Matches (4P)"}:</b> ${state.sim_matches || 0} &nbsp;|&nbsp; <b>${isUk ? "Крок" : "Step"}:</b> ${(state.sim_cursor || 0) + 1} / ${state.sim_history_len || 1}</div>` +
          `<div><b>F1:</b> ${fw["1"] || 0}W &nbsp;|&nbsp; <b>F2:</b> ${fw["2"] || 0}W &nbsp;|&nbsp; <b>F3:</b> ${fw["3"] || 0}W &nbsp;|&nbsp; <b>F4:</b> ${fw["4"] || 0}W</div>`;
        document.getElementById("telemetry-text").textContent =
          `${t.turnLabel}: ${state.turn}/${state.max_turns} | 4P (${isUk ? "без DDA" : "no DDA"})`;
      }

      document.getElementById("btn-sim-prev").disabled = (state.sim_cursor <= 0);
      document.getElementById("btn-sim-pause").textContent = state.sim_paused
        ? (t.simStepResume || "▶ Resume")
        : (t.simStepPause || "⏸ Pause");

      const skipChk = document.getElementById("sim-skip-evo-chk");
      if (skipChk && state.sim_skip_evo_wait !== undefined) {
        skipChk.checked = Boolean(state.sim_skip_evo_wait);
      }



      if (!state.sim_paused && !simStepInFlight) {
        scheduleNextSimStep();
      }
    } else {
      clearSimLoop();
      simBox.style.display = "none";
      humanFooter.style.display = "flex";

      if (state.match_finished) {
        bannerEl.className = "turn-banner turn-finished";
        bannerEl.textContent = `${t.matchFinishedBanner}${state.winner_name || ("F" + state.winner_faction)}`;
      } else if (state.my_alive === false) {
        bannerEl.className = "turn-banner turn-dead";
        bannerEl.textContent = t.eliminatedBanner;
      } else if (state.is_my_turn) {
        bannerEl.className = "turn-banner turn-my";
        bannerEl.textContent = t.yourTurnBanner;
      } else {
        bannerEl.className = "turn-banner turn-wait";
        bannerEl.textContent = `${t.waitingTurnBanner}${state.current_turn_user} (F${state.current_turn_faction})`;
      }

      document.getElementById("telemetry-text").textContent =
        `${t.turnLabel}: ${state.turn}/${state.max_turns} | ${t.winrateLabel}: ${state.winrate.toFixed(2)}%`;

      const turnActive = state.is_my_turn && !state.match_finished && state.my_alive !== false;
      document.getElementById("b-end").disabled = !turnActive;
      document.getElementById("b-surrender").disabled = state.match_finished || state.my_alive === false;
    }

    document.getElementById("gen-live-badge").textContent =
      `${t.activeGenPrefix}: ${state.active_gen_label} | ${t.ratingLabel}: ${state.active_rating.toFixed(2)}`;

    const evoEl = document.getElementById("evo-banner");
    let logLines = state.event_log ? state.event_log.slice(-3) : [];
    if (state.last_evolution_report) {
      const rep = state.last_evolution_report;
      if (rep.status === "training") {
        logLines.push(`${t.evoTraining} (${rep.samples} ${t.evoSamples})...`);
      } else if (rep.status === "completed") {
        logLines.push(`${t.evoAdded} ${rep.new_gen_label} | ${t.ratingLabel}: ${rep.new_gen_rating.toFixed(2)}`);
      }
    }
    evoEl.textContent = logLines.join("\n");

    renderFactionsGrid();
    renderInspectorPanel();
    renderActionDock();
  }

  drawBoard();
  if (document.getElementById("modal-overlay").style.display === "flex") {
    openStatsModal();
  }
}

function drawUnitIcon(cx, cy, rad, uType, faction) {
  ctx.save();
  ctx.strokeStyle = faction === 1 ? "#ffffff" : "#141b24";
  ctx.fillStyle = faction === 1 ? "#feca57" : "#ffffff";
  ctx.lineWidth = Math.max(2, rad * 0.16);

  if (uType === "worker") {
    ctx.beginPath();
    ctx.moveTo(cx - rad * 0.44, cy + rad * 0.44);
    ctx.lineTo(cx + rad * 0.18, cy - rad * 0.18);
    ctx.stroke();

    ctx.save();
    ctx.translate(cx + rad * 0.18, cy - rad * 0.18);
    ctx.rotate(-Math.PI / 4);
    const hw = rad * 0.34;
    const hh = rad * 0.72;
    ctx.fillRect(-hw / 2, -hh / 2, hw, hh);
    ctx.lineWidth = 1.5;
    ctx.strokeRect(-hw / 2, -hh / 2, hw, hh);
    ctx.restore();
  } else if (uType === "warrior") {
    ctx.beginPath();
    ctx.moveTo(cx - rad * 0.42, cy + rad * 0.42);
    ctx.lineTo(cx + rad * 0.48, cy - rad * 0.48);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(cx - rad * 0.38, cy);
    ctx.lineTo(cx, cy + rad * 0.38);
    ctx.stroke();
  } else {
    ctx.beginPath();
    ctx.arc(cx - rad * 0.1, cy, rad * 0.48, -Math.PI * 0.4, Math.PI * 0.4);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(cx - rad * 0.45, cy);
    ctx.lineTo(cx + rad * 0.5, cy);
    ctx.stroke();
  }
  ctx.restore();
}

function drawStructurePreviewIcon(x, y, cs, bMode) {
  ctx.save();
  ctx.globalAlpha = 0.58;
  ctx.fillStyle = "#2ecc71";
  ctx.fillRect(x + cs * 0.14, y + cs * 0.18, cs * 0.72, cs * 0.68);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.strokeRect(x + cs * 0.14, y + cs * 0.18, cs * 0.72, cs * 0.68);

  ctx.globalAlpha = 0.92;
  ctx.fillStyle = "#ffffff";
  if (bMode === "tower") {
    const bw = cs * 0.12;
    ctx.fillRect(x + cs * 0.22, y + cs * 0.22, bw, cs * 0.12);
    ctx.fillRect(x + cs * 0.44, y + cs * 0.22, bw, cs * 0.12);
    ctx.fillRect(x + cs * 0.66, y + cs * 0.22, bw, cs * 0.12);
    ctx.fillRect(x + cs * 0.28, y + cs * 0.34, cs * 0.44, cs * 0.42);
  } else {
    ctx.beginPath();
    ctx.moveTo(x + cs * 0.5, y + cs * 0.24);
    ctx.lineTo(x + cs * 0.22, y + cs * 0.48);
    ctx.lineTo(x + cs * 0.78, y + cs * 0.48);
    ctx.closePath();
    ctx.fill();
    ctx.fillRect(x + cs * 0.28, y + cs * 0.48, cs * 0.44, cs * 0.30);
  }
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = "#00ffaa";
  ctx.lineWidth = 2.5;
  ctx.setLineDash([4, 3]);
  ctx.strokeRect(x + 2, y + 2, cs - 4, cs - 4);
  ctx.restore();
}

function drawBoard() {
  if (!state || !state.terrain || !state.ui_text || state.screen !== "game") return;
  const t = state.ui_text;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const cs = cellSize, ox = camX, oy = camY, boardPx = 18 * cs;

  ctx.fillStyle = "#0a0e13";
  ctx.fillRect(ox - cs, oy - cs, boardPx + 2 * cs, boardPx + 2 * cs);
  ctx.strokeStyle = "#2c3e50";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(ox - cs + 1, oy - cs + 1, boardPx + 2 * cs - 2, boardPx + 2 * cs - 2);

  ctx.strokeStyle = (state.is_my_turn && !state.match_finished) ? "#2ecc71" : "#feca57";
  ctx.lineWidth = (state.is_my_turn && !state.match_finished) ? 3.5 : 2;
  ctx.strokeRect(ox - 2, oy - 2, boardPx + 4, boardPx + 4);

  const factionColors = { 1: "#eb3b5a", 2: "#0fbcf9", 3: "#2ecc71", 4: "#feca57" };
  const terrColors = { 1: "#632227", 2: "#1b3b6f", 3: "#1e5128", 4: "#6c5ce7" };

  for (let r = 0; r < 18; r++) {
    for (let c = 0; c < 18; c++) {
      const x = ox + c * cs, y = oy + r * cs;
      const tType = state.terrain[r][c], owner = state.territory[r][c];
      ctx.fillStyle = tType === 0 ? "#3d3d3d" : (terrColors[owner] || "#2b343b");
      ctx.fillRect(x, y, cs, cs);
      ctx.strokeStyle = "#4b6584";
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, cs, cs);

      if (tType === 0) {
        ctx.fillStyle = "#718093";
        ctx.beginPath();
        ctx.moveTo(x + cs * 0.18, y + cs * 0.84);
        ctx.lineTo(x + cs * 0.5, y + cs * 0.18);
        ctx.lineTo(x + cs * 0.82, y + cs * 0.84);
        ctx.closePath();
        ctx.fill();
      } else {
        const val = state.eff_yields[r][c];
        if (val > 0 && cs >= 22) {
          ctx.fillStyle = val >= 0.30 ? "#feca57" : (val >= 0.12 ? "#1dd1a1" : "#8395a7");
          ctx.font = `bold ${Math.max(8, Math.floor(cs * 0.20))}px Arial`;
          ctx.fillText(val.toFixed(2), x + 3, y + cs * 0.26);
        }
      }
    }
  }

  for (const st of state.structs) {
    const x = ox + st.c * cs, y = oy + st.r * cs;
    ctx.fillStyle = factionColors[st.owner] || "#0097e6";
    ctx.fillRect(x + cs * 0.14, y + cs * 0.22, cs * 0.72, cs * 0.66);
    ctx.strokeStyle = "#feca57";
    ctx.strokeRect(x + cs * 0.14, y + cs * 0.22, cs * 0.72, cs * 0.66);
    ctx.fillStyle = "#fff";
    ctx.font = `bold ${Math.max(7, Math.floor(cs * 0.19))}px Arial`;
    ctx.fillText((st.type === 1 ? t.towerShort : t.barracksShort) + st.hp.toFixed(0), x + cs * 0.18, y + cs * 0.60);
  }

  const castles = [
    { r: 17, c: 0, hp: state.factions?.["1"]?.castle_hp || 0, col: "#83142c", lbl: "F1" },
    { r: 0, c: 17, hp: state.factions?.["2"]?.castle_hp || 0, col: "#0a3d62", lbl: "F2" },
    { r: 0, c: 0, hp: state.factions?.["3"]?.castle_hp || 0, col: "#1e5128", lbl: "F3" },
    { r: 17, c: 17, hp: state.factions?.["4"]?.castle_hp || 0, col: "#4a3b8c", lbl: "F4" }
  ];
  for (const csObj of castles) {
    if (csObj.hp <= 0) continue;
    const x = ox + csObj.c * cs, y = oy + csObj.r * cs;
    ctx.fillStyle = csObj.col;
    ctx.fillRect(x + 2, y + 4, cs - 4, cs - 6);
    ctx.strokeStyle = "#feca57";
    ctx.lineWidth = 2;
    ctx.strokeRect(x + 2, y + 4, cs - 4, cs - 6);
    ctx.fillStyle = "#feca57";
    ctx.font = `bold ${Math.max(7, Math.floor(cs * 0.16))}px Arial`;
    ctx.fillText(`${csObj.lbl} ${csObj.hp.toFixed(0)}`, x + 3, y + cs * 0.75);
  }

  if (state.ai_traces) {
    for (const tr of state.ai_traces) {
      const x1 = ox + tr.from[1] * cs + cs * 0.5;
      const y1 = oy + tr.from[0] * cs + cs * 0.5;
      const x2 = ox + tr.to[1] * cs + cs * 0.5;
      const y2 = oy + tr.to[0] * cs + cs * 0.5;
      ctx.save();
      ctx.strokeStyle = tr.kind === "attack" ? "#ff4757" : "#ff9f43";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.arc(x1, y1, 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  if (!pendingBuildType && !state.is_simulation) {
    for (const [mr, mc] of state.valid_moves) {
      const x = ox + mc * cs, y = oy + mr * cs;
      ctx.strokeStyle = "#f1c40f";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x + 2, y + 2, cs - 4, cs - 4);
      ctx.fillStyle = "#f1c40f";
      ctx.beginPath();
      ctx.arc(x + cs * 0.5, y + cs * 0.5, Math.max(3, cs * 0.1), 0, Math.PI * 2);
      ctx.fill();
    }

    const visAtks = getVisibleAttackTiles();
    for (const [tr, tc] of visAtks) {
      const x = ox + tc * cs, y = oy + tr * cs;
      ctx.strokeStyle = "#e056fd";
      ctx.lineWidth = 3;
      ctx.strokeRect(x + 2, y + 2, cs - 4, cs - 4);
    }
  }

  if (pendingBuildType && !state.is_simulation) {
    const bTiles = getActiveBuildTiles();
    for (const [br, bc] of bTiles) {
      drawStructurePreviewIcon(ox + bc * cs, oy + br * cs, cs, pendingBuildType);
    }
  }

  const minEff = (state.config && state.config.min_training_eff) ? state.config.min_training_eff : 100.0;
  for (const u of state.units) {
    const cx = ox + u.c * cs + cs * 0.5, cy = oy + u.r * cs + cs * 0.48, rad = cs * 0.34;
    ctx.fillStyle = factionColors[u.faction] || "#0fbcf9";
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fill();

    let ringCol = "#dcdde1";
    if (u.faction === state.my_faction && u.ready) {
      ringCol = (u.moved && !u.attacked) ? "#e056fd" : "#2ecc71";
    } else if (u.efficiency >= minEff) {
      ringCol = "#feca57";
    }
    ctx.strokeStyle = ringCol;
    ctx.lineWidth = 2.2;
    ctx.stroke();
    drawUnitIcon(cx, cy, rad, u.type, u.faction);

    const bw = cs * 0.72, bh = Math.max(3, cs * 0.09);
    ctx.fillStyle = "#1e272e";
    ctx.fillRect(cx - bw / 2, cy + rad + 1, bw, bh);
    ctx.fillStyle = "#2ecc71";
    ctx.fillRect(cx - bw / 2, cy + rad + 1, bw * (u.hp / u.max_hp), bh);
  }

  if (state.selected_pos) {
    const [sr, sc] = state.selected_pos;
    ctx.strokeStyle = "#00d2d3";
    ctx.lineWidth = 3;
    ctx.strokeRect(ox + sc * cs + 2, oy + sr * cs + 2, cs - 4, cs - 4);
  }
}

function openStatsModal() {
  if (!state || !state.stats || !state.ui_text) return;
  const t = state.ui_text;
  document.getElementById("modal-overlay").style.display = "flex";
  const st = state.stats;

  const factionColors = { "1": "#eb3b5a", "2": "#0fbcf9", "3": "#2ecc71", "4": "#feca57" };
  const fKeys = st.factions_eff ? Object.keys(st.factions_eff).sort((a, b) => parseInt(a) - parseInt(b)) : ["1", "2"];

  let summaryParts = [];
  let datasets = [];

  for (const fk of fKeys) {
    const arr = st.factions_eff ? st.factions_eff[fk] : (fk === "2" ? st.player_eff : st.ai_eff);
    const med = st.factions_median ? st.factions_median[fk] : (fk === "2" ? st.player_median : st.ai_median);
    const curr = (arr && arr.length > 0) ? arr[arr.length - 1] : 0.0;
    const fInfo = state.factions && state.factions[fk] ? state.factions[fk] : null;
    const fLabel = fInfo ? `F${fk} (${fInfo.controller})` : `Faction ${fk}`;
    const col = factionColors[fk] || "#ffffff";

    summaryParts.push(`<b>${fLabel}:</b> ${curr.toFixed(2)} (${t.medianWord}: ${med.toFixed(2)})`);

    datasets.push({
      label: fLabel,
      data: arr,
      borderColor: col,
      borderWidth: 2.4,
      tension: 0.2
    });
    datasets.push({
      label: `${fLabel} ${t.medianWord} (${med.toFixed(2)})`,
      data: st.turns.map(() => med),
      borderColor: col,
      borderDash: [6, 4],
      borderWidth: 1.3,
      pointRadius: 0
    });
  }

  document.getElementById("stats-summary").innerHTML = summaryParts.join(" &nbsp;|&nbsp; ");
  const labels = st.turns.map(turnNum => `${t.chartTurn} ${turnNum}`);

  const canvas = document.getElementById("effChart");
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  canvas.width = Math.max(600, Math.floor((rect.width || 700) * dpr));
  canvas.height = Math.floor(230 * dpr);
  const cctx = canvas.getContext("2d");
  cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const width = canvas.width / dpr, height = canvas.height / dpr;
  cctx.clearRect(0, 0, width, height);
  const allValues = datasets.flatMap(ds => ds.data || []).filter(v => Number.isFinite(Number(v)));
  const maxValue = Math.max(1, ...allValues) * 1.08;
  const left = 54, right = 16, top = 16, bottom = 35;
  const plotW = width - left - right, plotH = height - top - bottom;
  cctx.font = "11px Segoe UI, sans-serif";
  cctx.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick++) {
    const y = top + (plotH * tick / 4);
    const value = maxValue * (1 - tick / 4);
    cctx.strokeStyle = "rgba(200,214,229,.16)";
    cctx.beginPath(); cctx.moveTo(left, y); cctx.lineTo(width - right, y); cctx.stroke();
    cctx.fillStyle = "#c8d6e5"; cctx.textAlign = "right";
    cctx.fillText(value.toFixed(0), left - 8, y + 4);
  }
  const count = Math.max(1, labels.length - 1);
  const visibleLabelStep = Math.max(1, Math.ceil(labels.length / 8));
  labels.forEach((label, index) => {
    if (index % visibleLabelStep !== 0 && index !== labels.length - 1) return;
    const x = left + plotW * index / count;
    cctx.fillStyle = "#c8d6e5"; cctx.textAlign = "center";
    cctx.fillText(String(label).replace(/^.*? (\d+)$/, "$1"), x, height - 12);
  });
  datasets.forEach(ds => {
    const values = ds.data || [];
    cctx.beginPath();
    cctx.strokeStyle = ds.borderColor || "#ffffff";
    cctx.lineWidth = ds.borderWidth || 2;
    cctx.setLineDash(ds.borderDash || []);
    values.forEach((raw, index) => {
      const val = Number(raw || 0);
      const x = left + plotW * index / count;
      const y = top + plotH * (1 - val / maxValue);
      if (index === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
    });
    cctx.stroke();
  });
  cctx.setLineDash([]);
  chartInstance = true;
}

function closeStatsModal() {
  document.getElementById("modal-overlay").style.display = "none";
  chartInstance = false;
}

function openGuideModal() {
  document.getElementById("guide-overlay").style.display = "flex";
}

function closeGuideModal() {
  document.getElementById("guide-overlay").style.display = "none";
}

initApp();

setInterval(() => {
  if (state && (state.is_training_new_gen || state.screen === "game" || state.screen === "room_lobby" || state.screen === "lobby")) {
    fetchState();
  }
}, 2000);

let settingsPollTimer = null;
let cachedVolunteerConsent = false;

function applySettingsLabels() {
  const isUk = (currentLang === "uk");
  const setTxt = (id, uk, en) => {
    const el = document.getElementById(id);
    if (el) el.textContent = isUk ? uk : en;
  };
  setTxt("lbl-settings-title", "Налаштування", "Settings");
  setTxt("btn-settings-close", "Закрити", "Close");
  setTxt("lbl-vt-title", "Допомагати розвивати нейрогравців", "Help develop neuroplayers");
  setTxt("lbl-vt-subtitle", "Участь у добровільному навчанні", "Participate in voluntary training");
  setTxt("lbl-vt-badge", "За згодою", "With consent");
  setTxt("lbl-vt-enable", "Дозволити використання ресурсів мого ПК", "Allow using my PC resources");
  setTxt("lbl-vt-when", "Коли виконувати обчислення", "When to run computations");
  setTxt("lbl-vt-sched-idle", "Лише коли я не граю", "Only when I am not playing");
  setTxt("lbl-vt-sched-bg", "У фоновому режимі з обмеженням", "In background mode with limits");
  setTxt("lbl-vt-sched-always", "Дозволити й під час гри", "Allow during gameplay too");
  setTxt("lbl-vt-cpu-title", "Максимальне використання процесора", "Maximum processor usage");
  setTxt("btn-vt-setup", "Підготувати модуль навчання (тихо у фоні)", "Prepare local training module (silently)");

  setTxt("lbl-hub-title", "Сховище нейрогравців (оновлення наживо)", "Neuroplayer Hub (Live Updates)");
  setTxt("lbl-hub-subtitle", "Моделі оновлюються без перевстановлення застосунку", "Models update without reinstalling the app");
  setTxt("lbl-hub-autosync", "Автоматично підтягувати нові моделі при запуску", "Automatically fetch latest models on launch");
  setTxt("btn-hub-save", "Зберегти адресу", "Save Hub");
  setTxt("btn-hub-sync", "Оновити моделі зараз", "Update Models Now");

  setTxt("lbl-consent-title", "Згода на добровільне навчання нейрогравців", "Consent for Voluntary Neuroplayer Training");
  setTxt("btn-consent-decline", "Відмовитись", "Decline");
  setTxt("btn-consent-accept", "Погоджуюсь та увімкнути", "Agree & Enable");

  const consentBody = document.getElementById("consent-body-text");
  if (consentBody) {
    consentBody.innerHTML = isUk
      ? `<p>Якщо ви погодитесь, застосунок зможе використовувати вказану вами частку процесора вашого ПК для локального навчання нейрогравців (PPO self-play) у тихому фоновому режимі без вікон консолі.</p>
         <ul>
           <li><b>Повний контроль:</b> ви самі задаєте ліміт процесора (10%–90%) і режим роботи (наприклад, «Лише коли я не граю»).</li>
           <li><b>Безпека моделей:</b> нова версія нейрогравця оновлюється лише після контрольної перевірки, що вона сильніша за попередню.</li>
           <li><b>Приватність:</b> особисті файли не збираються; ви можете вимкнути участь у будь-яку мить одним кліком.</li>
           <li><b>Одноразова підготовка:</b> якщо модуль навчання ще не встановлено, його можна тихо підготувати у фоні в папці даних гри.</li>
         </ul>`
      : `<p>If you agree, the app can use your chosen share of PC processor capacity for local neuroplayer PPO self-play training silently in the background with no console windows.</p>
         <ul>
           <li><b>Full control:</b> you set the CPU limit (10%–90%) and schedule (e.g. "Only when I am not playing").</li>
           <li><b>Model safety:</b> a newly trained candidate only replaces an existing neuroplayer after beating it in validation.</li>
           <li><b>Privacy:</b> no personal files are collected; you can turn this off anytime in one click.</li>
           <li><b>One-time setup:</b> if the local training module is not installed yet, it can be prepared silently in the app data folder.</li>
         </ul>`;
  }
}

function renderSettingsPayload(data) {
  if (!data) return;
  const isUk = (currentLang === "uk");
  const vt = data.volunteer || {};
  const vs = vt.settings || {};
  cachedVolunteerConsent = Boolean(vs.consent_accepted);

  const chk = document.getElementById("vt-enabled-chk");
  if (chk) chk.checked = Boolean(vs.enabled);

  const controlsWrap = document.getElementById("vt-controls-wrap");
  if (controlsWrap) {
    controlsWrap.classList.toggle("disabled", !vs.enabled);
  }

  const schedVal = vs.schedule || "idle_only";
  const radio = document.querySelector(`input[name="vt-schedule"][value="${schedVal}"]`);
  if (radio) radio.checked = true;

  const cpuVal = Number(vs.cpu_percent || 25);
  const slider = document.getElementById("vt-cpu-slider");
  if (slider) slider.value = String(cpuVal);
  const cpuTxt = document.getElementById("vt-cpu-value");
  if (cpuTxt) cpuTxt.textContent = `${cpuVal}%`;

  const rtBox = document.getElementById("vt-runtime-box");
  const rtMsg = document.getElementById("vt-runtime-msg");
  const rtBtn = document.getElementById("btn-vt-setup");
  if (rtBox && rtMsg && rtBtn) {
    const setupSt = vt.setup_status || {};
    if (vs.enabled && !vt.runtime_ready) {
      rtBox.style.display = "block";
      if (setupSt.state === "installing") {
        rtMsg.textContent = setupSt.message || (isUk ? "Триває тиха підготовка модуля навчання…" : "Preparing training module silently…");
        rtBtn.disabled = true;
      } else {
        rtMsg.textContent = setupSt.message || (isUk
          ? "Для запуску навчання на цьому ПК потрібно один раз підготувати ізольований модуль навчання."
          : "To run training on this PC, prepare the isolated local training module once.");
        rtBtn.disabled = false;
      }
    } else {
      rtBox.style.display = "none";
    }
  }

  const statusBar = document.getElementById("vt-status-bar");
  if (statusBar) {
    const phaseLabelsUk = {
      disabled: "Вимкнено",
      runtime_missing: "Потрібна підготовка модуля навчання",
      paused_in_match: "Призупинено на час вашої партії",
      running: "Працює у фоні",
      rollout: "Збір партій навчання",
      ppo_update: "Оновлення ваг нейромережі",
      validation: "Контрольна перевірка кандидата",
      cooldown: "Цикл завершено",
      idle: "Готово до роботи",
    };
    const phaseLabel = isUk ? (phaseLabelsUk[vt.phase] || vt.phase || "Готово") : (vt.phase || "Ready");
    const extraMsg = vt.message ? ` — ${vt.message}` : "";
    const threadsInfo = vs.enabled
      ? ` (${isUk ? "потоків" : "threads"}: ${vt.threads_allocated || 1}/${vt.cpu_cores_total || 2}, ${isUk ? "циклів" : "cycles"}: ${vt.cycles_completed || 0}, ${isUk ? "покращень" : "promoted"}: ${vt.promoted_total || 0})`
      : "";
    statusBar.textContent = `${isUk ? "Статус" : "Status"}: ${phaseLabel}${threadsInfo}${extraMsg}`;
  }

  const hub = data.hub || {};
  const np = data.neuroplayers || {};
  const pill = document.getElementById("hub-models-pill");
  if (pill) {
    pill.textContent = `1v1: ${np.count_1v1 || 0} | 4P: ${np.count_4p || 0}`;
  }
  const repoInp = document.getElementById("hub-repo-inp");
  if (repoInp && document.activeElement !== repoInp) {
    repoInp.value = hub.github_repo || hub.manifest_url || "";
  }
  const autoChk = document.getElementById("hub-autosync-chk");
  if (autoChk) autoChk.checked = Boolean(hub.auto_sync !== false);

  const hubStatus = document.getElementById("hub-status-bar");
  if (hubStatus) {
    if (!hub.configured) {
      hubStatus.textContent = isUk
        ? "Централізоване сховище ще не вказано — використовуються локальні/вшиті нейрогравці."
        : "Centralized hub is not configured yet — using local/bundled neuroplayers.";
    } else if (hub.state === "offline") {
      hubStatus.textContent = isUk
        ? `Офлайн-режим (використовуються локальні моделі): ${hub.last_error || ""}`
        : `Offline mode (using cached local models): ${hub.last_error || ""}`;
    } else {
      hubStatus.textContent = isUk
        ? `Стан сховища: ${hub.state} | Кешовано моделей: ${hub.cached_models || 0}`
        : `Hub state: ${hub.state} | Cached models: ${hub.cached_models || 0}`;
    }
  }
}

async function refreshSettingsModal() {
  try {
    const res = await fetch("/api/settings", { cache: "no-store" });
    const data = await res.json();
    renderSettingsPayload(data);
  } catch (err) {
    console.error("Settings load error:", err);
  }
}

async function openSettingsModal() {
  applySettingsLabels();
  document.getElementById("settings-overlay").style.display = "flex";
  await refreshSettingsModal();
  if (settingsPollTimer) clearInterval(settingsPollTimer);
  settingsPollTimer = setInterval(refreshSettingsModal, 2500);
}

function closeSettingsModal() {
  document.getElementById("settings-overlay").style.display = "none";
  if (settingsPollTimer) {
    clearInterval(settingsPollTimer);
    settingsPollTimer = null;
  }
}

function onVolunteerCpuInput(val) {
  const el = document.getElementById("vt-cpu-value");
  if (el) el.textContent = `${val}%`;
}

async function onVolunteerToggleChange(checkbox) {
  if (checkbox.checked && !cachedVolunteerConsent) {
    checkbox.checked = false;
    applySettingsLabels();
    document.getElementById("consent-overlay").style.display = "flex";
    return;
  }
  await saveVolunteerSettings();
}

function declineVolunteerConsent() {
  document.getElementById("consent-overlay").style.display = "none";
  const chk = document.getElementById("vt-enabled-chk");
  if (chk) chk.checked = false;
}

async function confirmVolunteerConsent() {
  document.getElementById("consent-overlay").style.display = "none";
  cachedVolunteerConsent = true;
  const chk = document.getElementById("vt-enabled-chk");
  if (chk) chk.checked = true;
  await saveVolunteerSettings(true);
}

async function saveVolunteerSettings(explicitConsent = null) {
  const chk = document.getElementById("vt-enabled-chk");
  const schedEl = document.querySelector('input[name="vt-schedule"]:checked');
  const slider = document.getElementById("vt-cpu-slider");
  const payload = {
    enabled: chk ? Boolean(chk.checked) : false,
    schedule: schedEl ? schedEl.value : "idle_only",
    cpu_percent: slider ? parseInt(slider.value, 10) : 25
  };
  if (explicitConsent !== null) {
    payload.consent_accepted = Boolean(explicitConsent);
  }
  try {
    const res = await fetch("/api/settings/volunteer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data.needs_consent) {
      document.getElementById("consent-overlay").style.display = "flex";
      return;
    }
    await refreshSettingsModal();
  } catch (err) {
    console.error("Save volunteer settings error:", err);
  }
}

async function setupVolunteerRuntime() {
  const btn = document.getElementById("btn-vt-setup");
  if (btn) btn.disabled = true;
  try {
    await fetch("/api/settings/volunteer/setup", { method: "POST" });
    await refreshSettingsModal();
  } catch (err) {
    console.error("Setup training runtime error:", err);
  }
}

async function saveHubSettings() {
  const rawVal = (document.getElementById("hub-repo-inp").value || "").trim();
  const autoSync = document.getElementById("hub-autosync-chk").checked;
  const payload = { auto_sync: autoSync };
  if (rawVal.startsWith("http://") || rawVal.startsWith("https://")) {
    payload.manifest_url = rawVal;
    payload.github_repo = "";
  } else {
    payload.github_repo = rawVal;
    payload.manifest_url = "";
  }
  try {
    await fetch("/api/settings/hub", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    await refreshSettingsModal();
  } catch (err) {
    console.error("Save hub settings error:", err);
  }
}

async function syncHubModelsNow() {
  const btn = document.getElementById("btn-hub-sync");
  if (btn) btn.disabled = true;
  try {
    await fetch("/api/hub/sync", { method: "POST" });
    await refreshSettingsModal();
  } catch (err) {
    console.error("Hub sync error:", err);
  } finally {
    if (btn) btn.disabled = false;
  }
}
