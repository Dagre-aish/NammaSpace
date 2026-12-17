import { attachSplatWave } from './nammaSplatWave';
import "./style.css";
import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import QRCode from "qrcode";
import type { POI, VenueConfig, VenueManifestItem } from "./types";
import { CollisionWorld } from "./physics/CollisionWorld";
import { NavEngine, RouteAutoWalker } from "./navigation/NavEngine";
import { PoiManager, drawMinimap } from "./tools/PoiAndMinimap";
import { ArNavigator } from "./ar/ArNavigator";
import { HonestMetricCalibrator, exportGeoJSON, exportIMDF, exportIndoorGML } from "./tools/CalibrationAndExports";
import { isSupabaseConfigured } from "./cloud/SupabasePoiSync";
import {
  SPLAT_ORIENTATIONS,
  addTeleportPortal,
  computeSuppressedOnSpawn,
  createEntryHistory,
  detectSplatFormat,
  findTriggeredPortal,
  getActiveReturnEntry,
  getPortalsForSplat,
  getSelectableTargetRooms,
  loadAllPortals,
  makeUploadedSplatId,
  normalizeYaw,
  pickDefaultTargetSplatId,
  recordEntryPose,
  removeTeleportPortal,
  resolvePortalSpawn,
  resolveRayPickFallback,
  stripSplatExtension,
  updateSuppressedPortals,
  type PortalSpawnMode,
  type ResolvedSpawnPose,
  type SplatRoomEntry,
  type TeleportPortal,
} from "./portals/PortalStore";
import { PortalWorld } from "./portals/PortalWorld";

(window as any).__NAMMA_SPA_NAV = true;

// __NAMMA_POI_ISOLATION: Clear legacy un-scoped POI caches once & enforce strict per-venue pois.json
try {
  if (localStorage.getItem('namma_poi_v12') !== '1') {
    Object.keys(localStorage).forEach((k) => { if (/poi/i.test(k)) localStorage.removeItem(k); });
    localStorage.setItem('namma_poi_v12', '1');
  }
  if (!(window as any).__NAMMA_POI_FETCH_HOOK) {
    (window as any).__NAMMA_POI_FETCH_HOOK = true;
    const __of = window.fetch.bind(window);
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      try {
        const v = (new URLSearchParams(window.location.search).get('venue') || 'iitb_auditorium').toLowerCase();
        if (typeof input === 'string' && /\/venues\/[^/]+\/(pois|navgrid|ar_navgrid)\.json/i.test(input)) {
          input = input.replace(/\/venues\/[^/]+\//i, `/venues/${v}/`);
        }
      } catch (_) {}
      return __of(input, init);
    };
  }
} catch (_) {}


const ASSET_BASE = String((import.meta as any).env?.VITE_ASSET_BASE_URL || "").replace(/\/$/, "");
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $<HTMLCanvasElement>("viewport");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: "high-performance" });
renderer.toneMapping = THREE.NoToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.xr.enabled = true;
renderer.toneMapping = THREE.NoToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;
const isMobileGpu = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || window.innerWidth < 820;
renderer.setPixelRatio(window.innerWidth <= 900 ? 1 : Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07090f);
scene.add(new THREE.AmbientLight(0xffffff, 1.0));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
dirLight.position.set(4, 10, 4);
scene.add(dirLight);

const camera = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 0.05, 160);
(window as any).__NAMMA_CAM = camera;
const spark = new SparkRenderer({
  renderer,
  focalAdjustment: 2.0,
  preBlurAmount: 0.3,
  blurAmount: window.innerWidth <= 900 ? 0.3 : (new URLSearchParams(window.location.search).get('venue') === 'iitb_floor' ? 0.06 : 0.12),
  ...(isMobileGpu ? { lodSplatCount: 650_000 } : { lodSplatCount: 8_000_000 }),
} as any);
scene.add(spark);

const collision = new CollisionWorld(scene);
const navEngine = new NavEngine(scene);
const autoWalker = new RouteAutoWalker();
const arNav = new ArNavigator(scene, renderer);
const calibrator = new HonestMetricCalibrator();

let splatMesh: SplatMesh | null = null;
let currentVenue: VenueConfig = {
  id: "iitb_auditorium",
  name: "IITB AUDITORIUM",
  scale: 1,
  floor_height: 0,
  seed_position: [0, 1.5, 0],
  start_pose: { position: [0, 1.55, 0], yaw: 0 },
};
let activeAssetFormat: "rad" | "sog" | "sandbox" = "sandbox";

let walkMode = true, editMode = false, taggingMode = false, meshVis = false;
let activeCategory = "All", activeDestName = "", activeDestId = "";
let activeGoalPt: THREE.Vector3 | null = null;
let selectedPoi: POI | null = null;
let yaw = 0, pitch = 0;
const eyeHeight = 1.55;
const feetPos = new THREE.Vector3(0, 0, 0);
const keys = new Set<string>();
let isDragging = false, lastX = 0, lastY = 0, downX = 0, downY = 0;
let brushVal: 0 | 1 = 0, isPaintingGrid = false;

const builtinRooms: SplatRoomEntry[] = [];
const uploadedRooms: SplatRoomEntry[] = [];
const getAllRooms = (): SplatRoomEntry[] => [...builtinRooms, ...uploadedRooms];
const getRoomName = (id: string): string => getAllRooms().find((r) => r.id === id)?.name ?? id;

let activePortals: TeleportPortal[] = [];
let entryHistory = createEntryHistory();
let suppressedPortalIds = new Set<string>();
let activeSpawnOverride: ResolvedSpawnPose | null = null;
let teleportCooldownUntilMs = 0;
let pendingPortalPos: [number, number, number] | null = null;
let isTransitioningSplat = false;
const portalRaycaster = new THREE.Raycaster();
const portalWorld = new PortalWorld(
  scene,
  $("portal-labels-layer"),
  (portal) => { void activateTeleportPortal(portal); },
  getRoomName,
);

let toastTimer: number | null = null;
function showToast(msg: string, ms = 2800): void {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  if (toastTimer) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => el.classList.add("hidden"), ms);
}

function setLoaderProgress(pct: number, text: string, venueTitle?: string): void {
  $("loader-bar-fill").style.width = `${Math.max(4, Math.min(100, pct))}%`;
  $("loader-pct").textContent = `${Math.round(pct)}%`;
  $("loader-text").textContent = text;
  if (venueTitle) $("loader-venue").textContent = venueTitle;
}

function openPoiActionCard(poi: POI): void {
  selectedPoi = poi;
  const d = Math.hypot(poi.position[0] - feetPos.x, poi.position[2] - feetPos.z);
  $("poi-action-cat").textContent = poi.category.toUpperCase();
  $("poi-action-name").textContent = poi.name;
  $("poi-action-dist").textContent = `${d.toFixed(1)} m away`;
  $("poi-action-card").classList.remove("hidden");
}

const poiManager = new PoiManager($("poi-labels-layer"), (poi) => openPoiActionCard(poi));

function applyCategoryFilterTo3DPins(): void {
  const layer = $("poi-labels-layer");
  const allowed = new Set(
    poiManager.pois
      .filter((p) => activeCategory === "All" || p.category.toLowerCase() === activeCategory.toLowerCase())
      .map((p) => p.id),
  );
  layer.querySelectorAll<HTMLElement>("[data-poi-id]").forEach((el) => {
    const ok = allowed.has(el.dataset.poiId || "");
    el.style.visibility = ok ? "visible" : "hidden";
  });
}

function routeToPoint(goal: THREE.Vector3, label: string, destId = ""): void {
  autoWalker.stop();
  $("btn-autowalk").textContent = "Auto-Walk";
  $("poi-action-card").classList.add("hidden");
  const start = new THREE.Vector3(feetPos.x, currentVenue.floor_height, feetPos.z);
  const res = navEngine.computePath(start, goal);
  if (!res || !res.valid) { showToast("No walkable path found to that location."); return; }
  activeDestName = label;
  activeDestId = destId;
  activeGoalPt = goal.clone();
  $("route-dest").textContent = label;
  $("route-backend").textContent = res.backend === "recast3d" ? "3D NAVMESH" : "CENTERLINE A*";
  $("route-dist").textContent = `${res.totalDistanceM.toFixed(1)} m`;
  $("route-eta").textContent = `${res.etaSeconds}s`;
  $("route-turn").textContent = res.instructions[0]?.text ?? "Follow the cyan corridor";
  $("route-card").classList.remove("hidden");
  $("btn-clear-obs").classList.toggle("hidden", navEngine.dynamicObstacles.length === 0);
  if (arNav.isActive()) arNav.updatePath(navEngine.currentPath, currentVenue.floor_height);
  showToast(`Route locked → ${label} (${res.totalDistanceM.toFixed(1)} m)`);
}

function routeToPoi(poi: POI): void {
  const target = poi.approach_point ?? poi.position;
  routeToPoint(new THREE.Vector3(target[0], currentVenue.floor_height, target[2]), poi.name, poi.id);
  $("search-results").classList.add("hidden");
}

function teleportToPoi(poi: POI): void {
  autoWalker.stop();
  $("poi-action-card").classList.add("hidden");
  const ap = poi.approach_point ?? poi.position;
  feetPos.set(ap[0], currentVenue.floor_height, ap[2]);
  const dx = poi.position[0] - ap[0], dz = poi.position[2] - ap[2];
  if (dx * dx + dz * dz > 1e-4) yaw = Math.atan2(-dx, -dz);
  pitch = 0;
  showToast(`Flew to ${poi.name}`);
}

function populateArSelects(): void {
  const fromSel = $<HTMLSelectElement>("ar-from");
  const toSel = $<HTMLSelectElement>("ar-to");
  fromSel.innerHTML = `<option value="__current__">Current Position</option>`;
  toSel.innerHTML = "";
  for (const p of poiManager.pois) {
    fromSel.innerHTML += `<option value="${p.id}">${p.name}</option>`;
    toSel.innerHTML += `<option value="${p.id}">${p.name}</option>`;
  }
  if (activeDestId) toSel.value = activeDestId;
}

function renderCategoriesAndPlaces(): void {
  const chips = $("category-chips");
  chips.innerHTML = "";
  if (poiManager.pois.length > 0) {
    const cats = ["All", ...Array.from(new Set(poiManager.pois.map((p) => p.category)))];
    for (const c of cats) {
      const b = document.createElement("button");
      b.className = `chip${c === activeCategory ? " active" : ""}`;
      b.textContent = c;
      b.onclick = () => {
        activeCategory = c;
        renderCategoriesAndPlaces();
        applyCategoryFilterTo3DPins();
      };
      chips.appendChild(b);
    }
  }

  const list = $("places-list");
  list.innerHTML = "";
  const filtered = poiManager.search($<HTMLInputElement>("poi-search").value, activeCategory, feetPos);
  for (const poi of filtered) {
    const d = Math.hypot(poi.position[0] - feetPos.x, poi.position[2] - feetPos.z);
    const row = document.createElement("div");
    row.className = "place-row";
    row.innerHTML = `<div><div class="place-name">${poi.name}</div><div class="place-sub">${poi.category} &middot; ${d.toFixed(1)} m</div></div>`;
    const acts = document.createElement("div");
    acts.className = "place-acts";

    const flyBtn = document.createElement("button");
    flyBtn.className = "mini-btn"; flyBtn.textContent = "Fly"; flyBtn.title = "Fly to landmark";
    flyBtn.onclick = (e) => { e.stopPropagation(); teleportToPoi(poi); };

    const navBtn = document.createElement("button");
    navBtn.className = "mini-btn"; navBtn.textContent = "Go"; navBtn.title = "Navigate here";
    navBtn.onclick = (e) => { e.stopPropagation(); routeToPoi(poi); };
    acts.append(flyBtn, navBtn);

    if (editMode) {
      const ren = document.createElement("button");
      ren.className = "icon-btn"; ren.textContent = "✎"; ren.title = "Rename POI";
      ren.onclick = (e) => {
        e.stopPropagation();
        const nn = window.prompt("Rename POI:", poi.name);
        if (nn && nn.trim()) { poiManager.renamePoi(poi.id, nn.trim()); renderCategoriesAndPlaces(); }
      };
      const del = document.createElement("button");
      del.className = "icon-btn"; del.textContent = "×"; del.title = "Delete POI";
      del.onclick = (e) => { e.stopPropagation(); poiManager.deletePoi(poi.id); renderCategoriesAndPlaces(); };
      acts.append(ren, del);
    }
    row.appendChild(acts);
    row.onclick = () => routeToPoi(poi);
    list.appendChild(row);
  }
  applyCategoryFilterTo3DPins();
  populateArSelects();
}

async function openQrModal(fromId = "", toId = "", arFlag = true): Promise<void> {
  const p = new URLSearchParams({ venue: currentVenue.id });
  if (fromId && fromId !== "__current__") p.set("from", fromId);
  if (toId) p.set("to", toId);
  if (arFlag) p.set("ar", "1");
  const url = `${window.location.origin}/?${p.toString()}`;
  $("qr-url").textContent = url;
  $<HTMLImageElement>("qr-img").src = await QRCode.toDataURL(url, { width: 240, margin: 1 });
  $("qr-modal").classList.remove("hidden");
}

function syncRoomSelectors(): void {
  const select = $<HTMLSelectElement>("venue-select");
  const rooms = getAllRooms();
  select.innerHTML = "";
  for (const r of rooms) {
    const opt = document.createElement("option");
    opt.value = r.id;
    opt.textContent = r.isUploaded ? `${r.name} (Local)` : r.name;
    if (r.isUploaded) opt.dataset.uploaded = "1";
    select.appendChild(opt);
  }
  if (rooms.some((r) => r.id === currentVenue.id)) {
    select.value = currentVenue.id;
  }

  const countEl = document.getElementById("splat-count");
  if (countEl) countEl.textContent = String(rooms.length);

  const splatsList = document.getElementById("splats-list");
  if (splatsList) {
    splatsList.innerHTML = "";
    for (const r of rooms) {
      const row = document.createElement("div");
      const isActive = r.id === currentVenue.id;
      row.className = `place-row${isActive ? " splat-row-active" : ""}`;
      const extLabel = r.isUploaded ? (r.fileExt || "SPLAT").toUpperCase() : "VENUE";
      const info = document.createElement("div");
      info.innerHTML = `<div class="place-name"></div><div class="place-sub"></div>`;
      (info.querySelector(".place-name") as HTMLElement).textContent = r.name;
      (info.querySelector(".place-sub") as HTMLElement).textContent = `${extLabel}${isActive ? " · ACTIVE" : ""}`;

      const acts = document.createElement("div");
      acts.className = "place-acts";

      if (r.isUploaded) {
        const flipBtn = document.createElement("button");
        flipBtn.type = "button";
        flipBtn.className = "mini-btn";
        flipBtn.textContent = r.orientation === "yup" ? "0°" : "180°";
        flipBtn.title = "Toggle upright orientation (COLMAP 180° vs Y-Up 0°)";
        flipBtn.onclick = (e) => {
          e.stopPropagation();
          r.orientation = r.orientation === "yup" ? "colmap" : "yup";
          if (r.id === currentVenue.id && splatMesh) {
            const eu = SPLAT_ORIENTATIONS[r.orientation].euler;
            splatMesh.rotation.set(eu[0], eu[1], eu[2]);
            showToast(`Orientation: ${SPLAT_ORIENTATIONS[r.orientation].label}`);
          }
          syncRoomSelectors();
        };

        const rmBtn = document.createElement("button");
        rmBtn.type = "button";
        rmBtn.className = "icon-btn";
        rmBtn.textContent = "×";
        rmBtn.title = `Remove ${r.name}`;
        rmBtn.setAttribute("aria-label", `Remove ${r.name}`);
        rmBtn.onclick = (e) => {
          e.stopPropagation();
          const idx = uploadedRooms.findIndex((x) => x.id === r.id);
          if (idx >= 0) {
            if (r.objectUrl) URL.revokeObjectURL(r.objectUrl);
            uploadedRooms.splice(idx, 1);
            if (r.id === currentVenue.id) {
              const fallback = getAllRooms()[0];
              if (fallback) void loadVenue(fallback.id);
            } else {
              syncRoomSelectors();
            }
          }
        };
        acts.append(flipBtn, rmBtn);
      }

      row.append(info, acts);
      row.onclick = () => {
        if (r.id !== currentVenue.id) void loadVenue(r.id);
      };
      splatsList.appendChild(row);
    }
  }

  const retBtn = document.getElementById("btn-return-entry") as HTMLButtonElement | null;
  if (retBtn) {
    const activeReturn = getActiveReturnEntry(entryHistory, currentVenue.id);
    if (activeReturn && getAllRooms().some((r) => r.id === activeReturn.fromSplatId)) {
      retBtn.textContent = `↩ Exit to ${getRoomName(activeReturn.fromSplatId)} (Entry Point)`;
      retBtn.classList.remove("hidden");
      retBtn.onclick = () => {
        if (isTransitioningSplat) return;
        isTransitioningSplat = true;
        teleportCooldownUntilMs = performance.now() + 2500;
        const backSpawn: ResolvedSpawnPose = {
          position: [...activeReturn.position],
          yaw: normalizeYaw(activeReturn.yaw + Math.PI),
          reason: "entry-return",
        };
        void loadVenue(activeReturn.fromSplatId, backSpawn)
          .then(() => {
            try { (window as any).__NAMMA_BRIDGE?.triggerFppWave?.(); } catch { /* ignore */ }
            showToast(`Returned to entry point in ${getRoomName(activeReturn.fromSplatId)}`);
          })
          .finally(() => {
            isTransitioningSplat = false;
          });
      };
    } else {
      retBtn.classList.add("hidden");
      retBtn.onclick = null;
    }
  }

  const pCountEl = document.getElementById("splat-portal-count");
  if (pCountEl) pCountEl.textContent = String(activePortals.length);
  const pList = document.getElementById("splat-portals-list");
  if (pList) {
    pList.innerHTML = "";
    if (activePortals.length === 0) {
      const empty = document.createElement("div");
      empty.className = "hint";
      empty.textContent = "No portals here yet.";
      pList.appendChild(empty);
    } else {
      for (const p of activePortals) {
        const row = document.createElement("div");
        row.className = "place-row";
        const info = document.createElement("div");
        info.innerHTML = `<div class="place-name"></div><div class="place-sub"></div>`;
        (info.querySelector(".place-name") as HTMLElement).textContent = p.name;
        const modeTag = p.spawnMode === "custom" ? " · Custom" : p.spawnMode === "default" ? " · Default" : "";
        (info.querySelector(".place-sub") as HTMLElement).textContent = `→ ${getRoomName(p.targetSplatId)}${modeTag}`;

        const acts = document.createElement("div");
        acts.className = "place-acts";

        const goBtn = document.createElement("button");
        goBtn.type = "button";
        goBtn.className = "mini-btn";
        goBtn.textContent = "Go";
        goBtn.setAttribute("aria-label", `Teleport via ${p.name}`);
        goBtn.onclick = (e) => {
          e.stopPropagation();
          void activateTeleportPortal(p);
        };

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "icon-btn";
        delBtn.textContent = "×";
        delBtn.setAttribute("aria-label", `Delete portal ${p.name}`);
        delBtn.onclick = (e) => {
          e.stopPropagation();
          removeTeleportPortal(localStorage, p.id);
          refreshActivePortals();
          showToast(`Removed portal "${p.name}"`);
        };
        acts.append(goBtn, delBtn);
        row.append(info, acts);
        row.onclick = () => void activateTeleportPortal(p);
        pList.appendChild(row);
      }
    }
  }
}

function refreshActivePortals(): void {
  const all = loadAllPortals(localStorage);
  activePortals = getPortalsForSplat(all, currentVenue.id);
  portalWorld.setPortals(activePortals);
  syncRoomSelectors();
}

function closeTeleportPopover(): void {
  $("teleport-popover").classList.add("hidden");
  $("teleport-error").classList.add("hidden");
  pendingPortalPos = null;
  portalWorld.hidePreview();
}

function openTeleportPopover(clientX: number, clientY: number, pos: [number, number, number]): void {
  pendingPortalPos = pos;
  portalWorld.showPreview(pos);

  const pop = $("teleport-popover");
  $("teleport-coords").textContent = `${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}, ${pos[2].toFixed(1)}`;
  $("teleport-error").classList.add("hidden");

  const targetSel = $<HTMLSelectElement>("teleport-target-select");
  const selectableRooms = getSelectableTargetRooms(currentVenue.id, getAllRooms());
  targetSel.innerHTML = "";
  for (const r of selectableRooms) {
    const opt = document.createElement("option");
    opt.value = r.id;
    const tags: string[] = [];
    if (r.isUploaded) tags.push("Local");
    if (r.isCurrent) tags.push("Current");
    opt.textContent = tags.length > 0 ? `${r.name} (${tags.join(" · ")})` : r.name;
    targetSel.appendChild(opt);
  }
  const defId = pickDefaultTargetSplatId(currentVenue.id, getAllRooms());
  if (defId) targetSel.value = defId;

  const spawnModeSel = $<HTMLSelectElement>("teleport-spawn-mode");
  spawnModeSel.value = "auto";
  $("teleport-custom-spawn").classList.add("hidden");
  $<HTMLInputElement>("teleport-spawn-x").value = String(+feetPos.x.toFixed(2));
  $<HTMLInputElement>("teleport-spawn-y").value = String(+feetPos.y.toFixed(2));
  $<HTMLInputElement>("teleport-spawn-z").value = String(+feetPos.z.toFixed(2));

  const input = $<HTMLInputElement>("teleport-name-input");
  input.value = "";

  const left = Math.max(12, Math.min(window.innerWidth - 324, clientX + 12));
  const top = Math.max(64, Math.min(window.innerHeight - 330, clientY + 12));
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
  pop.classList.remove("hidden");

  window.requestAnimationFrame(() => {
    input.focus();
  });
}

function pickTeleportWorldPos(ndc: THREE.Vector2): [number, number, number] {
  if (collision.hasCollider()) {
    const colMesh = collision.getColliderMesh();
    if (colMesh) {
      portalRaycaster.setFromCamera(ndc, camera);
      const colHits = portalRaycaster.intersectObject(colMesh, false);
      if (colHits.length > 0) {
        const pt = colHits[0].point;
        return [+pt.x.toFixed(3), +pt.y.toFixed(3), +pt.z.toFixed(3)];
      }
    }
  }
  if (splatMesh && splatMesh.isInitialized) {
    try {
      portalRaycaster.setFromCamera(ndc, camera);
      const splatHits = portalRaycaster.intersectObject(splatMesh, false);
      if (splatHits.length > 0 && splatHits[0].point) {
        const pt = splatHits[0].point;
        if (Number.isFinite(pt.x) && Number.isFinite(pt.y) && Number.isFinite(pt.z)) {
          return [+pt.x.toFixed(3), +pt.y.toFixed(3), +pt.z.toFixed(3)];
        }
      }
    } catch { /* fallback below */ }
  }
  portalRaycaster.setFromCamera(ndc, camera);
  return resolveRayPickFallback(
    portalRaycaster.ray.origin,
    portalRaycaster.ray.direction,
    currentVenue.floor_height,
  );
}

async function activateTeleportPortal(portal: TeleportPortal): Promise<void> {
  if (isTransitioningSplat) return;
  const targetRoom = getAllRooms().find((r) => r.id === portal.targetSplatId);
  if (!targetRoom) {
    showToast(`Upload "${portal.targetSplatId}" in Splats to teleport there.`, 3800);
    $("splats-drawer").classList.remove("hidden");
    return;
  }

  const allPortals = loadAllPortals(localStorage);
  const resolvedSpawn = resolvePortalSpawn({
    portal,
    allPortals,
    entryHistory,
    targetDefaultFloorY: targetRoom.floorY,
  });

  isTransitioningSplat = true;
  teleportCooldownUntilMs = performance.now() + 2500;
  closeTeleportPopover();

  try {
    // Intra-room jump when linking within the same splat
    if (targetRoom.id === currentVenue.id) {
      const dest = resolvedSpawn?.position ?? portal.position;
      feetPos.set(dest[0], dest[1], dest[2]);
      currentVenue.floor_height = dest[1];
      if (typeof resolvedSpawn?.yaw === "number") yaw = resolvedSpawn.yaw;
      pitch = 0;
      camera.position.set(feetPos.x, feetPos.y + eyeHeight, feetPos.z);
      euler.set(pitch, yaw, 0, "YXZ");
      camera.quaternion.setFromEuler(euler);
      suppressedPortalIds = computeSuppressedOnSpawn(activePortals, feetPos);
      try { (window as any).__NAMMA_BRIDGE?.triggerFppWave?.(); } catch { /* ignore */ }
      showToast(`Teleported within ${targetRoom.name} via "${portal.name}"`);
      return;
    }

    // Record exact standing entry pose in the source room before entering targetRoom
    entryHistory = recordEntryPose(entryHistory, {
      fromSplatId: currentVenue.id,
      toSplatId: targetRoom.id,
      entryPortalId: portal.id,
      position: [feetPos.x, feetPos.y, feetPos.z],
      yaw,
      recordedAt: Date.now(),
    });

    await loadVenue(targetRoom.id, resolvedSpawn);
    try { (window as any).__NAMMA_BRIDGE?.triggerFppWave?.(); } catch { /* ignore */ }

    if (resolvedSpawn?.reason === "entry-return" || resolvedSpawn?.reason === "last-room-pose") {
      showToast(`Returned to entry point in ${targetRoom.name}`);
    } else if (resolvedSpawn?.reason === "reciprocal-portal") {
      showToast(`Returned to ${targetRoom.name} entrance`);
    } else if (resolvedSpawn?.reason === "custom") {
      showToast(`Teleported to ${targetRoom.name} via "${portal.name}"`);
    } else {
      showToast(`Teleported to ${targetRoom.name} via "${portal.name}"`);
    }
  } finally {
    isTransitioningSplat = false;
  }
}

async function handleUploadedSplatFiles(files: FileList | File[]): Promise<void> {
  const list = Array.from(files);
  if (list.length === 0) return;

  const added: SplatRoomEntry[] = [];
  const rejected: string[] = [];

  for (const file of list) {
    const fmt = detectSplatFormat(file.name);
    if (!fmt) {
      rejected.push(file.name);
      continue;
    }
    const id = makeUploadedSplatId(file.name, getAllRooms().map((r) => r.id));
    const entry: SplatRoomEntry = {
      id,
      name: stripSplatExtension(file.name),
      isUploaded: true,
      fileType: fmt,
      fileExt: file.name.split(".").pop()?.toLowerCase() || "splat",
      objectUrl: URL.createObjectURL(file),
      fileSizeBytes: file.size,
      orientation: "colmap",
    };
    uploadedRooms.push(entry);
    added.push(entry);
  }

  if (rejected.length > 0) {
    showToast(`Skipped unsupported file(s): ${rejected.join(", ")}`, 3600);
  }
  if (added.length === 0) return;

  syncRoomSelectors();
  await loadVenue(added[0].id);
  showToast(
    `Loaded "${added[0].name}" (${added.length} splat${added.length > 1 ? "s" : ""} added) · Hold Ctrl + Left-Click to drop a teleport`,
    4200,
  );
}

async function loadVenue(venueId: string, spawnOverride: ResolvedSpawnPose | null = null): Promise<void> {
  const t0 = performance.now();
  activeSpawnOverride = spawnOverride;
  (window as any).__NAMMA_SPAWN_OVERRIDE_ACTIVE = Boolean(spawnOverride);
  try {
    const nb = (window as any).__NAMMA_BRIDGE;
    if (nb?.waveState) nb.waveState.active = false;
  } catch { /* ignore */ }
  document.body.classList.toggle("ns-venue-floor", venueId === "iitb_floor");

  const loaderEl = $("loader");
  loaderEl.classList.remove("hidden", "fade-out");
  closeTeleportPopover();

  const uploadedRoom = uploadedRooms.find((r) => r.id === venueId);
  setLoaderProgress(
    12,
    uploadedRoom ? "Loading uploaded Gaussian Splat…" : "Loading venue configuration…",
    uploadedRoom ? uploadedRoom.name.toUpperCase() : venueId.replace(/_/g, " ").toUpperCase(),
  );

  // Sync URL query param only for built-in venues
  if (!uploadedRoom) {
    const u = new URL(window.location.href);
    u.searchParams.set("venue", venueId);
    window.history.replaceState({}, "", u.toString());
  }

  autoWalker.stop();
  arNav.stop();
  navEngine.setPathVisible(true);
  $("ar-banner").classList.add("hidden");
  $("poi-action-card").classList.add("hidden");
  $("btn-ar-start").textContent = "Start Live AR";
  $("btn-autowalk").textContent = "Auto-Walk";
  activeGoalPt = null; activeDestId = ""; activeDestName = ""; activeCategory = "All";
  $("route-card").classList.add("hidden");

  if (splatMesh) {
    scene.remove(splatMesh);
    try { (splatMesh as any).dispose?.(); } catch { /* ignore */ }
    splatMesh = null;
  }

  if (uploadedRoom) {
    collision.dispose();
    poiManager.clear(uploadedRoom.id);

    const floorY = spawnOverride ? spawnOverride.position[1] : (uploadedRoom.floorY ?? 0);
    const sp = spawnOverride?.position ?? uploadedRoom.spawnPosition ?? [0, floorY, 0];
    const startYaw = spawnOverride?.yaw ?? uploadedRoom.spawnYaw ?? 0;
    currentVenue = {
      id: uploadedRoom.id,
      name: uploadedRoom.name,
      scale: 1,
      floor_height: floorY,
      sog_rotation_euler: SPLAT_ORIENTATIONS[uploadedRoom.orientation ?? "colmap"].euler,
      seed_position: [sp[0], floorY + eyeHeight, sp[2]],
      start_pose: { position: [sp[0], floorY + eyeHeight, sp[2]], yaw: startYaw },
    };

    feetPos.set(sp[0], floorY, sp[2]);
    yaw = startYaw;
    pitch = 0;
    camera.position.set(feetPos.x, feetPos.y + eyeHeight, feetPos.z);

    setLoaderProgress(38, `Decoding ${uploadedRoom.name} (.${uploadedRoom.fileExt})…`, uploadedRoom.name);
    let loadFailed = false;
    try {
      splatMesh = attachSplatWave(
        new SplatMesh({
          url: uploadedRoom.objectUrl,
          fileType: uploadedRoom.fileType,
          fileName: uploadedRoom.name,
          raycastable: true,
        }),
      );
      (window as any).__NAMMA_SPLAT = splatMesh;
      (window as any).__NAMMA_ACTIVE_VID = uploadedRoom.id;

      const sr = SPLAT_ORIENTATIONS[uploadedRoom.orientation ?? "colmap"].euler;
      splatMesh.rotation.set(sr[0], sr[1], sr[2]);
      scene.add(splatMesh);
      activeAssetFormat = "sog";

      if ((splatMesh as any).initialized && typeof (splatMesh as any).initialized.then === "function") {
        await Promise.race([
          (splatMesh as any).initialized.catch(() => { loadFailed = true; }),
          new Promise((resolve) => window.setTimeout(resolve, 25000)),
        ]);
      }

      if (!loadFailed && splatMesh) {
        try {
          splatMesh.updateMatrixWorld(true);
          const box = splatMesh.getBoundingBox(true).clone();
          box.applyMatrix4(splatMesh.matrixWorld);
          if (!box.isEmpty()) {
            const center = box.getCenter(new THREE.Vector3());
            const size = box.getSize(new THREE.Vector3());
            const maxSpan = Math.max(size.x, size.y, size.z);
            if (!spawnOverride && !uploadedRoom.spawnPosition && Number.isFinite(maxSpan) && maxSpan < 250) {
              const targetCamY = box.min.y + Math.min(eyeHeight, Math.max(0.45, size.y * 0.48));
              const nextFloorY = +(targetCamY - eyeHeight).toFixed(3);
              const spawnZ = +(center.z + Math.max(1.8, Math.min(3.5, size.z * 0.55))).toFixed(3);
              const spawnX = +center.x.toFixed(3);
              uploadedRoom.floorY = nextFloorY;
              uploadedRoom.spawnPosition = [spawnX, nextFloorY, spawnZ];
              uploadedRoom.spawnYaw = 0;
              currentVenue.floor_height = nextFloorY;
              feetPos.set(spawnX, nextFloorY, spawnZ);
              camera.position.set(feetPos.x, feetPos.y + eyeHeight, feetPos.z);
            }
            box.expandByPoint(feetPos);
            navEngine.seedOpenFloor(box, currentVenue.floor_height);
          } else {
            navEngine.seedOpenFloor(
              new THREE.Box3(
                new THREE.Vector3(feetPos.x - 8, feetPos.y, feetPos.z - 8),
                new THREE.Vector3(feetPos.x + 8, feetPos.y + 3, feetPos.z + 8),
              ),
              currentVenue.floor_height,
            );
          }
        } catch {
          navEngine.seedOpenFloor(
            new THREE.Box3(
              new THREE.Vector3(feetPos.x - 8, feetPos.y, feetPos.z - 8),
              new THREE.Vector3(feetPos.x + 8, feetPos.y + 3, feetPos.z + 8),
            ),
            currentVenue.floor_height,
          );
        }
      }
    } catch {
      loadFailed = true;
    }

    renderCategoriesAndPlaces();
    refreshActivePortals();
    suppressedPortalIds = computeSuppressedOnSpawn(activePortals, feetPos);

    const ttffSec = +((performance.now() - t0) / 1000).toFixed(2);
    (window as any).__nammaMetrics = {
      venue: venueId,
      ttffSec,
      pois: 0,
      portals: activePortals.length,
      navBackend: navEngine.getNavBackend(),
      assetFormat: uploadedRoom.fileExt || "splat",
      cloudSync: false,
      spawnReason: spawnOverride?.reason ?? "default",
    };

    setLoaderProgress(100, loadFailed ? "Loaded with fallback" : "Ready");
    loaderEl.classList.add("fade-out");
    window.setTimeout(() => loaderEl.classList.add("hidden"), 460);
    if (loadFailed) showToast(`Warning: "${uploadedRoom.name}" had parsing issues.`);
    return;
  }

  const builtinMeta = builtinRooms.find((r) => r.id === venueId);
  const builtinFloorY = builtinMeta?.floorY ?? 0;
  const builtinSpawn = builtinMeta?.spawnPosition ?? [0, builtinFloorY, 0];
  currentVenue = {
    id: venueId,
    name: builtinMeta?.name || venueId.replace(/_/g, " ").toUpperCase(),
    scale: 1,
    floor_height: builtinFloorY,
    seed_position: [builtinSpawn[0], builtinFloorY + eyeHeight, builtinSpawn[2]],
    start_pose: {
      position: [builtinSpawn[0], builtinFloorY + eyeHeight, builtinSpawn[2]],
      yaw: builtinMeta?.spawnYaw ?? 0,
    },
  };

  const base = `${ASSET_BASE}/venues/${venueId}`;
  const cb = `?v=${Date.now()}`;
  try {
    const vRes = await fetch(`${base}/venue.json${cb}`);
    if (vRes.ok && !String(vRes.headers.get("content-type") || "").includes("text/html")) {
      currentVenue = (await vRes.json()) as VenueConfig;
    }
  } catch { /* keep built-in fallback */ }

  setLoaderProgress(26, "Streaming 3D Gaussian Splat (.sog)…", currentVenue.name);

  if (spawnOverride) {
    currentVenue.floor_height = spawnOverride.position[1];
    feetPos.set(spawnOverride.position[0], spawnOverride.position[1], spawnOverride.position[2]);
    yaw = spawnOverride.yaw ?? (currentVenue.start_pose?.yaw ?? 0);
  } else {
    const sp = currentVenue.start_pose?.position ?? [0, currentVenue.floor_height + eyeHeight, 0];
    feetPos.set(sp[0], currentVenue.floor_height, sp[2]);
    yaw = currentVenue.start_pose?.yaw ?? 0;
  }
  pitch = 0;
  camera.position.set(feetPos.x, feetPos.y + eyeHeight, feetPos.z);

  const isBinOk = (r: Response) => r.ok && !String(r.headers.get("content-type") || "").toLowerCase().includes("text/html");
  let loadedUrl = "", usePaged = false;
  try { const rh = await fetch(`${base}/scene.rad${cb}`, { method: "HEAD" }); if (isBinOk(rh)) { loadedUrl = `${base}/scene.rad${cb}`; usePaged = true; } } catch { /* ignore */ }
  if (!loadedUrl) {
    if (isMobileGpu) {
      try { const mh = await fetch(`${base}/scene.mobile.sog${cb}`, { method: "HEAD" }); if (isBinOk(mh)) loadedUrl = `${base}/scene.mobile.sog${cb}`; } catch { /* ignore */ }
    }
    if (!loadedUrl) {
      try { const sh = await fetch(`${base}/scene.sog${cb}`, { method: "HEAD" }); if (isBinOk(sh)) loadedUrl = `${base}/scene.sog${cb}`; } catch { /* ignore */ }
    }
  }

  let splatInitPromise: Promise<unknown> = Promise.resolve();
  if (loadedUrl) {
    activeAssetFormat = usePaged ? "rad" : "sog";
    // __NAMMA_RAW_PLY_START
    let __isRawPly = false;
    const __targetVid = (String(base).match(/venues\/([^/?#]+)/i)?.[1] || new URLSearchParams(window.location.search).get('venue') || currentVenue.id || 'iitb_auditorium').toLowerCase();
    const __targetTitle = __targetVid === 'iitb_floor' ? 'IITB White Floor' : 'IITB Auditorium';
    if (window.innerWidth > 900 && new URLSearchParams(window.location.search).get('sog') !== '1') {
      const __plyUrl = `/local-ply/${__targetVid}.ply?v=${__targetVid}_${Date.now()}`;
      try {
        const __ph = await fetch(__plyUrl, { method: 'HEAD' });
        if (__ph.ok && !(__ph.headers.get('content-type') || '').includes('text/html')) {
          loadedUrl = __plyUrl;
          __isRawPly = true;
          setLoaderProgress(34, `Streaming 3D Gaussians (${__targetTitle})…`, __targetTitle);
        }
      } catch { /* fallback to .sog */ }
    }
    splatMesh = attachSplatWave(new SplatMesh((__isRawPly ? { url: loadedUrl, raycastable: true } : (usePaged ? { url: loadedUrl, paged: true, raycastable: true } : { url: loadedUrl, raycastable: true })) as any));
    (window as any).__NAMMA_SPLAT = splatMesh;
    (window as any).__NAMMA_ACTIVE_VID = __targetVid;
    // __NAMMA_RAW_PLY_END

    const sr = currentVenue.sog_rotation_euler ?? [0, 0, Math.PI];
    splatMesh.rotation.set(sr[0], sr[1], sr[2]);
    scene.add(splatMesh);
    if ((splatMesh as any).initialized && typeof (splatMesh as any).initialized.then === "function") {
      splatInitPromise = Promise.race([
        (splatMesh as any).initialized.catch(() => undefined),
        new Promise((resolve) => window.setTimeout(resolve, 120000)),
      ]);
    }
  } else {
    activeAssetFormat = "sandbox";
    // Still render clean floor navgrid/portals when built-in splat binary isn't bundled locally
    const __targetVid = (String(base).match(/venues\/([^/?#]+)/i)?.[1] || venueId).toLowerCase();
    (window as any).__NAMMA_ACTIVE_VID = __targetVid;
  }

  setLoaderProgress(54, "Loading collision geometry…");
  await collision.loadGlb(`${base}/scene.collision.glb${cb}`);

  setLoaderProgress(72, "Building walkable NavGrid & floor map…");
  await navEngine.loadOrSeed(venueId, `${base}/nav_grid.json${cb}`, collision, currentVenue.floor_height);

  setLoaderProgress(86, "Loading semantic landmarks & POIs…");
  await poiManager.load(venueId, `${base}/pois.json${cb}`);

  // Wait for splats to finish initializing before revealing scene
  setLoaderProgress(94, "Finalizing 3DGS shader & splats…");
  await splatInitPromise;

  if (!spawnOverride) {
    const eg = navEngine.getEffectiveGrid();
    if (eg) {
      const [gx, gz] = navEngine.worldToCell(feetPos.x, feetPos.z);
      if (eg.cells[gz * eg.width + gx] === 1) {
        let bestD = Infinity, bx = feetPos.x, bz = feetPos.z;
        for (let z = 0; z < eg.height; z++) {
          for (let x = 0; x < eg.width; x++) {
            if (eg.cells[z * eg.width + x] === 0) {
              const wpt = navEngine.cellToWorld(x, z);
              const d = Math.hypot(wpt.x - feetPos.x, wpt.z - feetPos.z);
              if (d < bestD) { bestD = d; bx = wpt.x; bz = wpt.z; }
            }
          }
        }
        feetPos.set(bx, currentVenue.floor_height, bz);
        camera.position.set(feetPos.x, feetPos.y + eyeHeight, feetPos.z);
      }
    }
  }

  renderCategoriesAndPlaces();
  refreshActivePortals();
  suppressedPortalIds = computeSuppressedOnSpawn(activePortals, feetPos);

  const ttffSec = +((performance.now() - t0) / 1000).toFixed(2);
  (window as any).__nammaMetrics = {
    venue: venueId, ttffSec, pois: poiManager.pois.length, portals: activePortals.length,
    navBackend: navEngine.getNavBackend(), assetFormat: activeAssetFormat, cloudSync: isSupabaseConfigured(),
    spawnReason: spawnOverride?.reason ?? "default",
  };

  setLoaderProgress(100, "Ready");
  loaderEl.classList.add("fade-out");
  window.setTimeout(() => loaderEl.classList.add("hidden"), 460);
  if (!spawnOverride) {
    showToast(`${currentVenue.name} ready (${ttffSec}s · ${activeAssetFormat.toUpperCase()})`);
  }
}

function drawGridEditor(): void {
  const c = $<HTMLCanvasElement>("grid-canvas"), ctx = c.getContext("2d"), g = navEngine.grid;
  if (!ctx || !g) return;
  const sx = c.width / g.width, sy = c.height / g.height;
  for (let z = 0; z < g.height; z++) {
    for (let x = 0; x < g.width; x++) {
      ctx.fillStyle = g.cells[z * g.width + x] === 0 ? "#1e293b" : "#ef4444";
      ctx.fillRect(x * sx, z * sy, Math.ceil(sx), Math.ceil(sy));
    }
  }
}
navEngine.onGridChanged = () => drawGridEditor();

// Top HUD & Modals
$("btn-mode").onclick = () => {
  walkMode = !walkMode;
  $("btn-mode").textContent = walkMode ? "Walk Mode" : "Free Fly";
  if (walkMode) feetPos.y = currentVenue.floor_height;
  showToast(walkMode ? "Walk Mode (eye-level collision)" : "Free Fly (WASD + E Up / Q Down)");
};
$("btn-places").onclick = () => {
  $("ar-panel").classList.add("hidden");
  $("splats-drawer").classList.add("hidden");
  $("places-drawer").classList.toggle("hidden");
  renderCategoriesAndPlaces();
};
$("btn-close-places").onclick = () => $("places-drawer").classList.add("hidden");
$("btn-splats").onclick = () => {
  $("ar-panel").classList.add("hidden");
  $("places-drawer").classList.add("hidden");
  $("splats-drawer").classList.toggle("hidden");
  syncRoomSelectors();
};
$("btn-close-splats").onclick = () => $("splats-drawer").classList.add("hidden");
$("btn-ar").onclick = () => {
  $("places-drawer").classList.add("hidden");
  $("splats-drawer").classList.add("hidden");
  $("ar-panel").classList.toggle("hidden");
  populateArSelects();
};
$("btn-close-ar").onclick = () => $("ar-panel").classList.add("hidden");
$("btn-zen").onclick = () => document.body.classList.toggle("zen-mode");
$("btn-exit-zen").onclick = () => document.body.classList.remove("zen-mode");
$("btn-help").onclick = () => $("help-modal").classList.toggle("hidden");
$("btn-close-help").onclick = () => $("help-modal").classList.add("hidden");

// Multi-Splat File Input & Drag-and-Drop + Teleport Popover Handlers
const splatFileInput = $<HTMLInputElement>("splat-file-input");
const splatDropzone = $("splat-dropzone");
splatFileInput.addEventListener("change", () => {
  if (splatFileInput.files && splatFileInput.files.length > 0) {
    void handleUploadedSplatFiles(splatFileInput.files);
    splatFileInput.value = "";
  }
});
splatDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  splatDropzone.classList.add("drag-over");
});
splatDropzone.addEventListener("dragleave", () => splatDropzone.classList.remove("drag-over"));
splatDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  splatDropzone.classList.remove("drag-over");
  if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
    void handleUploadedSplatFiles(e.dataTransfer.files);
  }
});

$("btn-close-teleport").onclick = () => closeTeleportPopover();
$("btn-cancel-teleport").onclick = () => closeTeleportPopover();
$<HTMLSelectElement>("teleport-spawn-mode").addEventListener("change", (e) => {
  const mode = (e.target as HTMLSelectElement).value;
  $("teleport-custom-spawn").classList.toggle("hidden", mode !== "custom");
});
$<HTMLFormElement>("teleport-popover").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!pendingPortalPos) return;
  const nameInput = $<HTMLInputElement>("teleport-name-input");
  const targetSel = $<HTMLSelectElement>("teleport-target-select");
  const spawnModeSel = $<HTMLSelectElement>("teleport-spawn-mode");
  const errEl = $("teleport-error");
  const name = nameInput.value.trim();
  if (!name) {
    errEl.textContent = "Enter a portal name first.";
    errEl.classList.remove("hidden");
    nameInput.focus();
    return;
  }
  const targetId = targetSel.value;
  if (!targetId) {
    errEl.textContent = "Select a destination splat first.";
    errEl.classList.remove("hidden");
    return;
  }

  const spawnMode = (spawnModeSel.value || "auto") as PortalSpawnMode;
  let targetSpawnPosition: [number, number, number] | undefined;
  if (spawnMode === "custom") {
    const sx = Number($<HTMLInputElement>("teleport-spawn-x").value);
    const sy = Number($<HTMLInputElement>("teleport-spawn-y").value);
    const sz = Number($<HTMLInputElement>("teleport-spawn-z").value);
    if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz)) {
      errEl.textContent = "Enter valid X, Y, Z spawn coordinates.";
      errEl.classList.remove("hidden");
      return;
    }
    targetSpawnPosition = [+sx.toFixed(3), +sy.toFixed(3), +sz.toFixed(3)];
  }

  const { portal } = addTeleportPortal(localStorage, {
    name,
    sourceSplatId: currentVenue.id,
    targetSplatId: targetId,
    position: pendingPortalPos,
    spawnMode,
    targetSpawnPosition,
  });
  closeTeleportPopover();
  refreshActivePortals();
  showToast(`Saved teleport "${portal.name}" → ${getRoomName(targetId)}`);
});

$("btn-close-poi-action").onclick = () => $("poi-action-card").classList.add("hidden");
$("btn-poi-nav").onclick = () => { if (selectedPoi) routeToPoi(selectedPoi); };
$("btn-poi-fly").onclick = () => { if (selectedPoi) teleportToPoi(selectedPoi); };

$("btn-edit").onclick = () => {
  editMode = !editMode;
  $("edit-bar").classList.toggle("hidden", !editMode);
  $("btn-edit").classList.toggle("gold", editMode);
  if (!editMode) { taggingMode = false; calibrator.cancel(); $("grid-editor").classList.add("hidden"); collision.setMeshVisible(false); meshVis = false; }
  renderCategoriesAndPlaces();
};

// AR Panel Actions
$("btn-ar-start").onclick = async () => {
  if (arNav.isActive()) {
    arNav.stop(); navEngine.setPathVisible(true);
    $("ar-banner").classList.add("hidden");
    $("btn-ar-start").textContent = "Start Live AR";
    $("ar-status").textContent = "AR stopped.";
    return;
  }
  const fromId = $<HTMLSelectElement>("ar-from").value;
  const toId = $<HTMLSelectElement>("ar-to").value;
  const fromPoi = poiManager.pois.find((p) => p.id === fromId);
  const toPoi = poiManager.pois.find((p) => p.id === toId);
  if (fromPoi) {
    const ap = fromPoi.approach_point ?? fromPoi.position;
    feetPos.set(ap[0], currentVenue.floor_height, ap[2]);
  }
  if (toPoi) routeToPoi(toPoi);
  if (navEngine.currentPath.length < 2) { showToast("Select a destination first to start AR."); return; }
  await arNav.start(navEngine.currentPath, currentVenue.floor_height, feetPos, (status) => { $("ar-status").textContent = status; showToast(status); });
  navEngine.setPathVisible(false);
  $("ar-banner").classList.remove("hidden");
  $("btn-ar-start").textContent = "Stop AR";
};
$("btn-ar-qr").onclick = () => void openQrModal($<HTMLSelectElement>("ar-from").value, $<HTMLSelectElement>("ar-to").value, true);
$("btn-open-ar-route").onclick = () => void openQrModal("", activeDestId, true);
const hdgSlider = $<HTMLInputElement>("ar-heading-slider");
if (hdgSlider) {
  hdgSlider.oninput = () => {
    const deg = Number(hdgSlider.value);
    $("ar-hdg-val").textContent = `${deg}°`;
    arNav.setHeadingDeg(deg);
  };
}
$("btn-ar-resync").onclick = () => { arNav.alignAtPoi(feetPos, 0); showToast("AR origin re-synced"); };

// Edit Mode Tools
$("btn-tag-poi").onclick = () => {
  calibrator.cancel();
  taggingMode = !taggingMode;
  $("btn-tag-poi").classList.toggle("warn", taggingMode);
  showToast(taggingMode ? "Click any surface (9-ray median BVH pick) to tag a POI" : "Tagging cancelled");
};
$("btn-calibrate").onclick = () => {
  taggingMode = false;
  if (calibrator.active) { calibrator.cancel(); $("btn-calibrate").classList.remove("warn"); showToast("Calibration cancelled"); return; }
  calibrator.start();
  $("btn-calibrate").classList.add("warn");
  showToast("Honest Calibrator: click Point A on a 297 mm A4 long edge.", 4000);
};
$("btn-show-mesh").onclick = () => { meshVis = !meshVis; collision.setMeshVisible(meshVis); $("btn-show-mesh").classList.toggle("gold", meshVis); };
$("btn-paint-grid").onclick = () => { $("grid-editor").classList.toggle("hidden"); drawGridEditor(); };
$("btn-close-grid").onclick = () => $("grid-editor").classList.add("hidden");
$("btn-brush-walk").onclick = () => { brushVal = 0; $("btn-brush-walk").classList.add("gold"); $("btn-brush-block").classList.remove("gold"); };
$("btn-brush-block").onclick = () => { brushVal = 1; $("btn-brush-block").classList.add("gold"); $("btn-brush-walk").classList.remove("gold"); };
$("btn-export-grid").onclick = () => {
  if (!navEngine.grid) return;
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(navEngine.grid)], { type: "application/json" })); a.download = "nav_grid.json"; a.click();
};
$("btn-export-pois").onclick = () => {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(poiManager.pois, null, 2)], { type: "application/json" })); a.download = "pois.json"; a.click();
};
$("btn-export-geojson").onclick = () => exportGeoJSON(currentVenue, poiManager.pois, navEngine.currentPath);
$("btn-export-imdf").onclick = () => exportIMDF(currentVenue, poiManager.pois);
$("btn-export-gml").onclick = () => exportIndoorGML(currentVenue, poiManager.pois, navEngine.grid);
$("btn-reset-pois").onclick = async () => {
  await poiManager.resetToCommitted(`${ASSET_BASE}/venues/${currentVenue.id}/pois.json?v=${Date.now()}`);
  renderCategoriesAndPlaces(); showToast("POIs reset to venue pois.json");
};

// Route Card Actions
$("btn-cancel-route").onclick = () => {
  autoWalker.stop(); navEngine.clearPathVisual(); navEngine.setPathVisible(true);
  arNav.stop(); $("ar-banner").classList.add("hidden"); $("btn-ar-start").textContent = "Start Live AR";
  $("btn-autowalk").textContent = "Auto-Walk";
  activeGoalPt = null; $("route-card").classList.add("hidden");
};
$("btn-autowalk").onclick = () => {
  if (autoWalker.active) { autoWalker.stop(); $("btn-autowalk").textContent = "Auto-Walk"; return; }
  if (autoWalker.start(navEngine.currentPath, 1.45)) { $("btn-autowalk").textContent = "Stop Walk"; showToast("Auto-Walk engaged"); }
};
$("btn-drop-obs").onclick = () => {
  const rerouted = navEngine.dropObstacleOnActivePath(feetPos);
  $("btn-clear-obs").classList.remove("hidden");
  if (rerouted) {
    $("route-dist").textContent = `${rerouted.totalDistanceM.toFixed(1)} m`;
    $("route-eta").textContent = `${rerouted.etaSeconds}s`;
    $("route-turn").textContent = rerouted.instructions[0]?.text ?? "Rerouted around obstacle";
    if (arNav.isActive()) arNav.updatePath(navEngine.currentPath, currentVenue.floor_height);
    showToast(`Obstacle carved → rerouted (${rerouted.totalDistanceM.toFixed(1)} m)`);
  } else showToast("Path blocked — click Clear.");
};
$("btn-clear-obs").onclick = () => { navEngine.clearDynamicObstacles(true); $("btn-clear-obs").classList.add("hidden"); showToast("Obstacles cleared"); };

// Search Bar
const searchInput = $<HTMLInputElement>("poi-search");
searchInput.addEventListener("input", () => {
  const q = searchInput.value.trim();
  $("btn-clear-search").classList.toggle("hidden", !q);
  const resEl = $("search-results");
  const hits = poiManager.search(q, activeCategory, feetPos);
  if (!q || hits.length === 0) { resEl.classList.add("hidden"); return; }
  resEl.innerHTML = "";
  for (const poi of hits.slice(0, 8)) {
    const item = document.createElement("div"); item.className = "search-item";
    const d = Math.hypot(poi.position[0] - feetPos.x, poi.position[2] - feetPos.z);
    item.innerHTML = `<span>${poi.name}</span><span class="search-meta">${poi.category} &middot; ${d.toFixed(1)} m</span>`;
    item.onclick = () => routeToPoi(poi);
    resEl.appendChild(item);
  }
  resEl.classList.remove("hidden");
});
$("btn-clear-search").onclick = () => { searchInput.value = ""; $("btn-clear-search").classList.add("hidden"); $("search-results").classList.add("hidden"); };

// Minimap + Grid Editor + QR Modal
$("btn-minimap-toggle").onclick = () => {
  const c = $("minimap-canvas");
  c.classList.toggle("hidden");
  $("btn-minimap-toggle").textContent = c.classList.contains("hidden") ? "+" : "–";
};
$("btn-minimap-expand").onclick = () => {
  $("minimap-card").classList.toggle("expanded");
  const c = $("minimap-canvas");
  if (c.classList.contains("hidden")) { c.classList.remove("hidden"); $("btn-minimap-toggle").textContent = "–"; }
};
$("minimap-canvas").addEventListener("click", (e) => {
  const g = navEngine.grid; if (!g) return;
  const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
  routeToPoint(
    new THREE.Vector3(g.originX + ((e.clientX - r.left) / r.width) * g.width * g.cellSize, g.floorY, g.originZ + ((e.clientY - r.top) / r.height) * g.height * g.cellSize),
    "Map Pin",
  );
});
const gridCanvas = $<HTMLCanvasElement>("grid-canvas");
const paintAt = (e: MouseEvent) => {
  const g = navEngine.grid; if (!g) return;
  const r = gridCanvas.getBoundingClientRect();
  navEngine.paintCell(Math.floor(((e.clientX - r.left) / r.width) * g.width), Math.floor(((e.clientY - r.top) / r.height) * g.height), brushVal, Number($<HTMLInputElement>("brush-size").value));
};
gridCanvas.addEventListener("mousedown", (e) => { if (e.button === 0) { isPaintingGrid = true; paintAt(e); } });
gridCanvas.addEventListener("mousemove", (e) => { if (isPaintingGrid) paintAt(e); });
window.addEventListener("mouseup", () => { isPaintingGrid = false; });
gridCanvas.addEventListener("contextmenu", (e) => {
  e.preventDefault(); const g = navEngine.grid; if (!g) return;
  const r = gridCanvas.getBoundingClientRect();
  routeToPoint(navEngine.cellToWorld(Math.floor(((e.clientX - r.left) / r.width) * g.width), Math.floor(((e.clientY - r.top) / r.height) * g.height)), "Grid Test");
});
$("btn-close-qr").onclick = () => $("qr-modal").classList.add("hidden");
$("btn-copy-link").onclick = () => { void navigator.clipboard.writeText($("qr-url").textContent || ""); showToast("Deep link copied"); };

// Viewport Mouse / Keyboard Controls
canvas.addEventListener("mousedown", (e) => {
  if (e.button !== 0) return;
  const ndc = new THREE.Vector2((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);

  // Hidden Ctrl + Left-Click Teleport Portal Placement
  if ((e.ctrlKey || e.metaKey) && !calibrator.active && !taggingMode) {
    e.preventDefault();
    e.stopPropagation();
    isDragging = false;
    const pickedPos = pickTeleportWorldPos(ndc);
    openTeleportPopover(e.clientX, e.clientY, pickedPos);
    return;
  }

  if (calibrator.active) {
    const pick = collision.pickMedianPoint(ndc, camera, currentVenue.floor_height);
    if (!pick) { showToast("Click directly on a room surface."); return; }
    const out = calibrator.addPick(pick.point, pick.spreadMm);
    showToast(out.prompt, 5200);
    if (!calibrator.active) $("btn-calibrate").classList.remove("warn");
    return;
  }
  if (taggingMode) {
    const pick = collision.pickMedianPoint(ndc, camera, currentVenue.floor_height);
    if (pick) {
      const name = window.prompt(`POI name (9-ray median spread ±${pick.spreadMm} mm):`);
      if (name && name.trim()) {
        const cat = window.prompt("Category (Seating / Safety / Access / Facilities / Storage):", "Seating") || "Landmark";
        poiManager.addPoi({
          id: `poi_${Date.now()}`, name: name.trim(), category: cat.trim(),
          position: [+pick.point.x.toFixed(3), +pick.point.y.toFixed(3), +pick.point.z.toFixed(3)],
          approach_point: [+feetPos.x.toFixed(3), +currentVenue.floor_height.toFixed(3), +feetPos.z.toFixed(3)],
        });
        renderCategoriesAndPlaces();
        showToast(`Tagged "${name.trim()}" (±${pick.spreadMm} mm)`);
      }
    } else showToast("Click directly on a room surface to tag.");
    taggingMode = false; $("btn-tag-poi").classList.remove("warn");
    return;
  }
  isDragging = true; lastX = e.clientX; lastY = e.clientY; downX = e.clientX; downY = e.clientY;
});
window.addEventListener("mousemove", (e) => {
  if (!isDragging) return;
  yaw -= (e.clientX - lastX) * 0.0042;
  pitch = Math.max(-1.42, Math.min(1.42, pitch - (e.clientY - lastY) * 0.0042));
  lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener("mouseup", (e) => {
  const wasDragging = isDragging;
  isDragging = false;
  if (wasDragging && e.button === 0 && e.target === canvas && !e.ctrlKey && !e.metaKey) {
    if (Math.hypot(e.clientX - downX, e.clientY - downY) < 5) {
      const ndc = new THREE.Vector2((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
      const hitPortal = portalWorld.pickPortalMesh(ndc, camera);
      if (hitPortal) void activateTeleportPortal(hitPortal);
    }
  }
});
canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  if (e.ctrlKey || e.metaKey) return;
  const ndc = new THREE.Vector2((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
  const pick = collision.pickMedianPoint(ndc, camera, currentVenue.floor_height);
  if (pick) routeToPoint(new THREE.Vector3(pick.point.x, currentVenue.floor_height, pick.point.z), "Pinned Spot");
});
window.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k === "escape" && !$("teleport-popover").classList.contains("hidden")) {
    e.preventDefault();
    closeTeleportPopover();
    return;
  }
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  keys.add(k);
  if (k === "f2" || (k === "e" && walkMode && !e.ctrlKey && !e.metaKey)) { e.preventDefault(); $("btn-edit").click(); }
  if (k === "z") $("btn-zen").click();
  if (k === "t" && editMode) $("btn-tag-poi").click();
  if (e.key === "?") $("help-modal").classList.toggle("hidden");
  if (k === "escape") {
    taggingMode = false; calibrator.cancel();
    $("qr-modal").classList.add("hidden");
    $("help-modal").classList.add("hidden");
    $("poi-action-card").classList.add("hidden");
    closeTeleportPopover();
  }
});
window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Silky Damped Render & Walk-Slide Loop
const euler = new THREE.Euler(0, 0, 0, "YXZ");
const fwd = new THREE.Vector3(), right = new THREE.Vector3(), move = new THREE.Vector3(), smoothVel = new THREE.Vector3();
let prevTime = performance.now(), fpsFrames = 0, fpsLast = prevTime, fpsVal = 60;

function animate(now: number): void {
  const dt = Math.min(0.05, Math.max(0.001, (now - prevTime) / 1000));
  prevTime = now;

  if (autoWalker.active) {
    smoothVel.set(0, 0, 0);
    const next = new THREE.Vector3();
    const { done, yaw: targetYaw } = autoWalker.step(dt, next);
    feetPos.set(next.x, currentVenue.floor_height, next.z);
    yaw += Math.atan2(Math.sin(targetYaw - yaw), Math.cos(targetYaw - yaw)) * (1 - Math.exp(-5.0 * dt));
    pitch += (0 - pitch) * (1 - Math.exp(-5.0 * dt));
    if (done) { $("btn-autowalk").textContent = "Auto-Walk"; showToast(`Arrived at ${activeDestName}!`); }
  } else {
    const maxSpd = keys.has("shift") ? 2.8 : 1.55;
    fwd.set(-Math.sin(yaw), 0, -Math.cos(yaw));
    right.set(Math.cos(yaw), 0, -Math.sin(yaw));
    move.set(0, 0, 0);
    if (keys.has("w") || keys.has("arrowup")) move.add(fwd);
    if (keys.has("s") || keys.has("arrowdown")) move.sub(fwd);
    if (keys.has("d") || keys.has("arrowright")) move.add(right);
    if (keys.has("a") || keys.has("arrowleft")) move.sub(right);
    if (!walkMode) {
      if (keys.has("q") || keys.has("c")) move.y -= 1;
      if (keys.has("e") || keys.has(" ")) move.y += 1;
    }
    if (move.lengthSq() > 0) move.normalize().multiplyScalar(maxSpd);
    smoothVel.lerp(move, 1 - Math.exp(-11.0 * dt));

    if (smoothVel.lengthSq() > 1e-5) {
      const stepVec = smoothVel.clone().multiplyScalar(dt);
      if (walkMode) {
        const nx = feetPos.x + stepVec.x, nz = feetPos.z + stepVec.z;
        if (navEngine.isWorldWalkable(nx, nz)) {
          feetPos.set(nx, currentVenue.floor_height, nz);
        } else if (navEngine.isWorldWalkable(nx, feetPos.z)) {
          feetPos.set(nx, currentVenue.floor_height, feetPos.z);
          smoothVel.z *= 0.25;
        } else if (navEngine.isWorldWalkable(feetPos.x, nz)) {
          feetPos.set(feetPos.x, currentVenue.floor_height, nz);
          smoothVel.x *= 0.25;
        } else {
          collision.moveWalkSubstepped(feetPos, stepVec, currentVenue.floor_height, 0.12, 1.55);
        }
      } else {
        feetPos.add(stepVec);
      }
    }
  }

  camera.position.set(feetPos.x, feetPos.y + eyeHeight, feetPos.z);
  euler.set(pitch, yaw, 0, "YXZ");
  camera.quaternion.setFromEuler(euler);

  if (activeGoalPt && navEngine.currentPath.length >= 2) {
    const rem = navEngine.getRemainingDistance(feetPos);
    $("route-dist").textContent = `${rem.toFixed(1)} m`;
    $("route-eta").textContent = `${Math.max(1, Math.round(rem / 1.25))}s`;
    const inst = navEngine.getNextInstruction(feetPos);
    if (inst) $("route-turn").textContent = rem < 0.85 ? "You have arrived!" : inst.text;

    if (!autoWalker.active) {
      const upd = navEngine.updateLiveRoute(feetPos, activeGoalPt, now);
      if (upd && arNav.isActive()) arNav.updatePath(navEngine.currentPath, currentVenue.floor_height);
    }
    if (arNav.isActive()) {
      $("ar-banner").classList.remove("hidden");
      $("ar-banner-dist").textContent = `${rem.toFixed(1)} m`;
      $("ar-banner-text").textContent = rem < 0.85 ? `Arrived at ${activeDestName}!` : (inst?.text ?? "Follow floor chevrons");
      $("ar-arrow").textContent = rem < 0.85 ? "✓" : inst?.action?.includes("left") ? "↰" : inst?.action?.includes("right") ? "↱" : "↑";
    }
  }

  navEngine.tick(now);
  arNav.tick(now);
  poiManager.updateOcclusion(camera, collision.getColliderMesh(), now);
  // __NAMMA_BRIDGE_START
  let __nb: any = (window as any).__NAMMA_BRIDGE;
  if (!__nb) {
    renderer.xr.enabled = true;
    const __xrRig = new THREE.Group();
    __xrRig.name = 'NammaXRRig';
    scene.add(__xrRig);
    let __xrSess: any = null;
    renderer.xr.addEventListener('sessionstart', () => {
      __xrRig.position.set(camera.position.x, Math.max(0, camera.position.y - 1.55), camera.position.z);
      __xrRig.add(camera);
      window.dispatchEvent(new CustomEvent('namma:vr-state', { detail: { active: true } }));
    });
    renderer.xr.addEventListener('sessionend', () => {
      const wp = new THREE.Vector3();
      camera.getWorldPosition(wp);
      scene.add(camera);
      camera.position.copy(wp);
      __xrSess = null;
      window.dispatchEvent(new CustomEvent('namma:vr-state', { detail: { active: false } }));
    });
    const __waveState = { active: false, startTs: 0, dur: 3400, startPos: new THREE.Vector3(), targetPos: new THREE.Vector3(), firedOnce: false };
    const __triggerFppWave = () => {
      const dir = camera.getWorldDirection(new THREE.Vector3());
      dir.y = 0; if (dir.lengthSq() < 0.001) dir.set(0, 0, -1); else dir.normalize();
      __waveState.targetPos.copy(camera.position);
      __waveState.startPos.copy(camera.position).addScaledVector(dir, -1.45);
      __waveState.startTs = performance.now();
      __waveState.active = true;
      __waveState.firedOnce = true;
      if (typeof (window as any).__NAMMA_REPLAY_WAVE === 'function') {
        try { (window as any).__NAMMA_REPLAY_WAVE(); } catch (_) {}
      }
      window.dispatchEvent(new CustomEvent('namma:wave-progress', { detail: { p: 0, radius: 0 } }));
    };
    __nb = {
      moveFwd: 0,
      moveRight: 0,
      vrRig: __xrRig,
      waveState: __waveState,
      triggerFppWave: __triggerFppWave,
      enterVR: async () => {
        if (__xrSess) { await __xrSess.end().catch(() => {}); return; }
        const xr = (navigator as any).xr;
        if (!xr) return;
        const sess = await xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking'] });
        __xrSess = sess;
        await renderer.xr.setSession(sess);
      },
      isVRSupported: async () => {
        const xr = (navigator as any).xr;
        return !!(xr && await xr.isSessionSupported('immersive-vr').catch(() => false));
      },
      getPos: () => ({ x: feetPos.x, y: feetPos.y, z: feetPos.z }),
      getHeadingDeg: () => {
        const v = camera.getWorldDirection(new THREE.Vector3());
        return ((Math.atan2(v.x, -v.z) * 180 / Math.PI) + 360) % 360;
      },
      project3DToScreen: (wx: number, wy: number, wz: number) => {
        const v = new THREE.Vector3(wx, wy, wz);
        v.project(camera);
        return {
          x: (v.x * 0.5 + 0.5) * window.innerWidth,
          y: (-v.y * 0.5 + 0.5) * window.innerHeight,
          visible: v.z >= -1 && v.z <= 1,
          ndcZ: v.z,
        };
      },
      addLook: (dYaw: number, dPitch: number) => { camera.rotation.order = 'YXZ'; camera.rotation.y += dYaw; camera.rotation.x = Math.max(-1.15, Math.min(1.15, camera.rotation.x + dPitch)); },
      setPosXZ: (nx: number, nz: number) => { feetPos.x = nx; feetPos.z = nz; camera.position.x = nx; camera.position.z = nz; },
    };
    (window as any).__NAMMA_BRIDGE = __nb;
    (window as any).__NAMMA_CAM = camera;
      // __NAMMA_SPAWN_GUARD: Keep White Floor exact lobby spawn; preserve return spawn overrides!
  setTimeout(() => {
    try {
      if ((window as any).__NAMMA_SPAWN_OVERRIDE_ACTIVE || activeSpawnOverride) return;
      const vid = ((window as any).__NAMMA_ACTIVE_VID || new URLSearchParams(window.location.search).get('venue') || 'iitb_auditorium').toLowerCase();
      const hasSaved = Object.keys(localStorage).some((k) => /lock|spawn|start|hero|cam/i.test(k) && k.toLowerCase().includes(vid));
      const nb = (window as any).__NAMMA_BRIDGE;
      const cam = (window as any).__NAMMA_CAM;
      if (!hasSaved && nb && cam && vid === 'iitb_floor') {
        nb.setPosXZ(9.06, 14.57);
        feetPos.y = +(2.27 - eyeHeight).toFixed(3);
        cam.position.y = 2.27;
        const dx = 1.29 - 9.06, dz = -0.72 - 14.57;
        yaw = Math.atan2(-dx, -dz);
        pitch = 0;
      }
    } catch (_) {}
  }, 650);
  setTimeout(() => { if (!__waveState.firedOnce) __triggerFppWave(); }, 950);
  }
  if (renderer.xr && renderer.xr.isPresenting) {
    const sess = renderer.xr.getSession();
    if (sess) {
      for (const src of sess.inputSources) {
        const gp = src.gamepad;
        if (!gp || gp.axes.length < 4) continue;
        const ax = gp.axes[2], ay = gp.axes[3];
        if (src.handedness === 'left' && (Math.abs(ax) > 0.15 || Math.abs(ay) > 0.15)) {
          const dir = camera.getWorldDirection(new THREE.Vector3()); dir.y = 0; dir.normalize();
          const right = new THREE.Vector3(-dir.z, 0, dir.x);
          __nb.vrRig.position.addScaledVector(dir, -ay * 0.045).addScaledVector(right, ax * 0.045);
        } else if (src.handedness === 'right' && Math.abs(ax) > 0.25) {
          __nb.vrRig.rotation.y -= ax * 0.032;
        }
      }
    }
  } else {
    const ws = __nb.waveState;
    if (ws && ws.active) {
      const rawP = Math.min(1, (performance.now() - ws.startTs) / ws.dur);
      const ease = 1 - Math.pow(1 - rawP, 3);
      const curX = ws.startPos.x + (ws.targetPos.x - ws.startPos.x) * ease;
      const curZ = ws.startPos.z + (ws.targetPos.z - ws.startPos.z) * ease;
      camera.position.x = curX;
      camera.position.z = curZ;
      if (true) {
        try { (window as any).__NAMMA_BRIDGE.setPosXZ(curX, curZ); } catch (_) {}
      }
      window.dispatchEvent(new CustomEvent('namma:wave-progress', { detail: { p: rawP, ease, radius: ease * 26.0 } }));
      if (rawP >= 1) ws.active = false;
    }
    if (__nb.moveFwd || __nb.moveRight) {
      const spd = 0.048;
      const fwdV = camera.getWorldDirection(new THREE.Vector3());
      const flen = Math.hypot(fwdV.x, fwdV.z) || 1;
      const fx = fwdV.x / flen, fz = fwdV.z / flen;
      const rx = -fz, rz = fx;
      const dx = (fx * __nb.moveFwd + rx * __nb.moveRight) * spd;
      const dz = (fz * __nb.moveFwd + rz * __nb.moveRight) * spd;
      feetPos.x += dx; feetPos.z += dz; camera.position.x = feetPos.x; camera.position.z = feetPos.z;
    }
  }
  // __NAMMA_BRIDGE_END
  // __NAMMA_AUTOWALK_START
  let __aw: any = (window as any).__NAMMA_AUTOWALK;
  if (!__aw) {
    const awGroup = new THREE.Group();
    awGroup.name = 'NammaAutoWalk3D';
    awGroup.visible = false;
    scene.add(awGroup);
  
    let pts: any[] = [];
    let totalLen = 1;
    let cornerS = 5;
    let walkS = 0;
    let playing = false;
    let active = false;
    let startSnap: any = null;
    let cfg: any = { mode: 'lpath', defaultFwd: 6.2, defaultRight: 7.2, aisleDrop: 0.65, corner: null, end: null };
    let lastFrameT = performance.now();
  
    const clearMeshes = () => {
      while (awGroup.children.length) {
        const ch: any = awGroup.children.pop();
        ch.geometry?.dispose?.();
        ch.material?.dispose?.();
      }
    };
  
    const makeRibbonGeo = (arr: any[], halfW: number, yLift: number) => {
      const pos: number[] = [], idx: number[] = [];
      for (let i = 0; i < arr.length; i++) {
        const p = arr[i];
        const a = arr[Math.max(0, i - 1)], b = arr[Math.min(arr.length - 1, i + 1)];
        let tx = b.x - a.x, tz = b.z - a.z;
        const tl = Math.hypot(tx, tz) || 1;
        tx /= tl; tz /= tl;
        const rx = -tz, rz = tx;
        pos.push(p.x - rx * halfW, p.y + yLift, p.z - rz * halfW);
        pos.push(p.x + rx * halfW, p.y + yLift, p.z + rz * halfW);
        if (i < arr.length - 1) {
          const k = i * 2;
          idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.setIndex(idx);
      return g;
    };
  
    const makeArrowGeo = () => {
      const s = new THREE.Shape();
      s.moveTo(-0.22, -0.11);
      s.lineTo(0.0, 0.17);
      s.lineTo(0.22, -0.11);
      s.lineTo(0.14, -0.18);
      s.lineTo(0.0, 0.01);
      s.lineTo(-0.14, -0.18);
      s.closePath();
      const g = new THREE.ShapeGeometry(s);
      g.rotateX(-Math.PI / 2); // Tip points strictly along local -Z
      return g;
    };
  
    // Build a PURE 2-segment L-path (Straight -> smooth 90° Right fillet -> Straight to Fire Extinguisher)
    const buildLPath = (pStart: any, pCorner: any, pEnd: any) => {
      const l1 = Math.hypot(pCorner.x - pStart.x, pCorner.z - pStart.z) || 0.1;
      const l2 = Math.hypot(pEnd.x - pCorner.x, pEnd.z - pCorner.z) || 0.1;
      const r = Math.min(0.85, l1 * 0.35, l2 * 0.35);
      const d1x = (pCorner.x - pStart.x) / l1, d1z = (pCorner.z - pStart.z) / l1;
      const d2x = (pEnd.x - pCorner.x) / l2, d2z = (pEnd.z - pCorner.z) / l2;
  
      const b0 = { x: pCorner.x - d1x * r, y: pCorner.y, z: pCorner.z - d1z * r };
      const b2 = { x: pCorner.x + d2x * r, y: pCorner.y, z: pCorner.z + d2z * r };
  
      const raw: any[] = [];
      // Leg 1: Straight down aisle
      const n1 = Math.max(4, Math.ceil((l1 - r) / 0.25));
      for (let i = 0; i <= n1; i++) {
        const t = i / n1;
        raw.push({
          x: pStart.x + (b0.x - pStart.x) * t,
          y: pStart.y + (b0.y - pStart.y) * t,
          z: pStart.z + (b0.z - pStart.z) * t,
        });
      }
      // Rounded 90° Right turn arc (quadratic Bezier around corner)
      const nArc = 12;
      for (let i = 1; i <= nArc; i++) {
        const t = i / nArc, inv = 1 - t;
        raw.push({
          x: inv * inv * b0.x + 2 * inv * t * pCorner.x + t * t * b2.x,
          y: pCorner.y,
          z: inv * inv * b0.z + 2 * inv * t * pCorner.z + t * t * b2.z,
        });
      }
      // Leg 2: Straight right across front walkway to Fire Extinguisher
      const n2 = Math.max(4, Math.ceil((l2 - r) / 0.25));
      for (let i = 1; i <= n2; i++) {
        const t = i / n2;
        raw.push({
          x: b2.x + (pEnd.x - b2.x) * t,
          y: b2.y + (pEnd.y - b2.y) * t,
          z: b2.z + (pEnd.z - b2.z) * t,
        });
      }
  
      // Compute cumulative arc length
      let cum = 0;
      const dense = [{ ...raw[0], s: 0 }];
      for (let i = 1; i < raw.length; i++) {
        cum += Math.hypot(raw[i].x - raw[i - 1].x, raw[i].z - raw[i - 1].z);
        dense.push({ ...raw[i], s: cum });
      }
      cornerS = l1;
      return { dense, len: Math.max(0.2, cum) };
    };
  
    const buildVisuals = () => {
      clearMeshes();
      if (pts.length < 2) return;
      // 1. Sleek translucent floor path ribbon
      const rMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.26, side: THREE.DoubleSide, depthWrite: false, depthTest: false });
      const rMesh = new THREE.Mesh(makeRibbonGeo(pts, 0.22, 0.06), rMat);
      rMesh.renderOrder = 990;
      awGroup.add(rMesh);
      // 2. Thin luminous center rail
      const sMat = new THREE.MeshBasicMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.80, side: THREE.DoubleSide, depthWrite: false, depthTest: false });
      const sMesh = new THREE.Mesh(makeRibbonGeo(pts, 0.032, 0.08), sMat);
      sMesh.renderOrder = 992;
      awGroup.add(sMesh);
      // 3. Clean forward-pointing 3D floor arrows every 0.85m
      const aGeo = makeArrowGeo();
      for (let d = 0.80; d < totalLen - 0.50; d += 0.85) {
        let i = pts.findIndex((p) => p.s >= d);
        if (i < 0) i = pts.length - 1;
        const p = pts[i], p2 = pts[Math.min(pts.length - 1, i + 2)];
        const dx = p2.x - p.x, dz = p2.z - p.z;
        const aMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.92, side: THREE.DoubleSide, depthWrite: false, depthTest: false });
        const arrow = new THREE.Mesh(aGeo, aMat);
        arrow.position.set(p.x, p.y + 0.11, p.z);
        arrow.rotation.y = Math.atan2(-dx, -dz);
        arrow.userData = { arrowS: d };
        arrow.renderOrder = 995;
        awGroup.add(arrow);
      }
      // 4. Clean green floor arrival ring at Fire Extinguisher
      const endP = pts[pts.length - 1];
      const ringG = new THREE.RingGeometry(0.24, 0.36, 32); ringG.rotateX(-Math.PI / 2);
      const ringM = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.92, side: THREE.DoubleSide, depthWrite: false, depthTest: false });
      const ring = new THREE.Mesh(ringG, ringM);
      ring.position.set(endP.x, endP.y + 0.09, endP.z); ring.renderOrder = 996;
      awGroup.add(ring);
    };
  
    const evalS = (dist: number) => {
      const d = Math.max(0, Math.min(totalLen, dist));
      let i = pts.findIndex((p) => p.s >= d);
      if (i <= 0) return pts[0] || { x: 0, y: 0, z: 0, s: 0 };
      const a = pts[i - 1], b = pts[i];
      const t = (d - a.s) / Math.max(0.0001, b.s - a.s);
      return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: a.z + (b.z - a.z) * t, s: d };
    };
  
    const startFromCurrent = async (autoPlay = true) => {
      let lcfg: any = {"mode": "aud_lpath", "fx": -0.11689, "fz": -0.99314, "rx": 0.99314, "rz": -0.11689, "walkwayF": 1.67, "endR": 5.91, "walkwayY": 0.12, "corner": null, "end": null};
      try {
        const tr = await fetch(`/venues/iitb_auditorium/autowalk_target.json?t=${Date.now()}`);
        if (tr.ok) {
          const j = await tr.json();
          if (j?.mode === 'aud_lpath') lcfg = j;
        }
      } catch (_) {}
      cfg = lcfg;
      const nb = (window as any).__NAMMA_BRIDGE;
      const cur = nb?.getPos?.() || camera.position;
      const eyeH = 1.48;
      const pStart = { x: cur.x, y: (camera.position.y || 1.6) - eyeH, z: cur.z };
    
      // Strictly follow auditorium structural axes: F = straight down aisle to stage, R = 90 deg right across front walkway!
      const fx = Number(lcfg.fx) || 0, fz = Number(lcfg.fz) || -1;
      const rx = Number(lcfg.rx) || 1, rz = Number(lcfg.rz) || 0;
      const startF = pStart.x * fx + pStart.z * fz;
      const startR = pStart.x * rx + pStart.z * rz;
      const wY = typeof lcfg.walkwayY === 'number' ? lcfg.walkwayY : (pStart.y - 0.85);
    
      let pCorner: any, pEnd: any;
      if (lcfg.corner && lcfg.end) {
        pCorner = { x: +lcfg.corner.x, y: +lcfg.corner.y, z: +lcfg.corner.z };
        pEnd = { x: +lcfg.end.x, y: +lcfg.end.y, z: +lcfg.end.z };
      } else {
        // Leg 1: Straight down aisle ALL the way to the open front walkway in front of the stage
        const dF = lcfg.corner
          ? Math.max(2.0, (+lcfg.corner.x - pStart.x) * fx + (+lcfg.corner.z - pStart.z) * fz)
          : Math.max(3.0, (Number(lcfg.walkwayF) - startF));
        const cY = lcfg.corner ? +lcfg.corner.y : wY;
        pCorner = { x: pStart.x + fx * dF, y: cY, z: pStart.z + fz * dF };
        // Leg 2: Crisp 90 deg RIGHT strictly along the open front walkway to the Stage-Right Fire Extinguisher
        const targetR = lcfg.end ? (+lcfg.end.x * rx + +lcfg.end.z * rz) : Number(lcfg.endR);
        const dR = Math.max(3.5, targetR - startR);
        const eY = lcfg.end ? +lcfg.end.y : cY;
        pEnd = { x: pCorner.x + rx * dR, y: eY, z: pCorner.z + rz * dR };
      }
    
      startSnap = { x: cur.x, y: camera.position.y, z: cur.z, fx, fz };
      const res = buildLPath(pStart, pCorner, pEnd);
      pts = res.dense;
      totalLen = res.len;
      walkS = 0;
      active = true;
      playing = autoPlay;
      lastFrameT = performance.now();
      buildVisuals();
      awGroup.visible = true;
    };
  
    const saveCfg = async () => {
      try {
        await fetch('/api/save-autowalk-target', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cfg, null, 2)
        });
      } catch (_) {}
    };
  
    // Strictly deterministic Straight -> Turn Right -> Straight -> Arrived (ZERO flicker!)
    const getStatus = () => {
      if (!active || pts.length < 2) return { action: 'READY', icon: '↑', distLeft: 0, detail: 'Fire Extinguisher (Right of Stage)', playing: false };
      const left = Math.max(0, totalLen - walkS);
      if (left < 1.25) return { action: 'ARRIVED', icon: '✓', distLeft: 0, detail: 'Reached Fire Extinguisher', playing };
      const toCorner = cornerS - walkS;
      if (toCorner > 1.8) {
        return { action: 'GO STRAIGHT', icon: '↑', distLeft: left, detail: `Walk straight ${toCorner.toFixed(1)} m, then turn right`, playing };
      }
      if (toCorner > -0.9) {
        return { action: 'TURN RIGHT', icon: '↱', distLeft: left, detail: 'Turn right toward the Fire Extinguisher', playing };
      }
      return { action: 'GO STRAIGHT', icon: '↑', distLeft: left, detail: 'Continue straight to the Fire Extinguisher', playing };
    };
  
    __aw = {
      start: startFromCurrent,
      togglePlay: () => { if (walkS >= totalLen - 0.8) walkS = 0; playing = !playing; lastFrameT = performance.now(); return playing; },
      replay: () => {
        if (!active || !startSnap) return;
        walkS = 0; playing = true; lastFrameT = performance.now();
        const nb = (window as any).__NAMMA_BRIDGE;
        nb?.setPosXZ?.(startSnap.x, startSnap.z);
        camera.position.y = startSnap.y;
        // Re-face original aisle direction cleanly
        const cf = camera.getWorldDirection(new THREE.Vector3());
        const angCur = Math.atan2(-cf.x, -cf.z);
        const angDes = Math.atan2(-startSnap.fx, -startSnap.fz);
        const errYaw = Math.atan2(Math.sin(angDes - angCur), Math.cos(angDes - angCur));
        nb?.addLook?.(errYaw * (1), 0);
      },
      stop: () => { active = false; playing = false; awGroup.visible = false; },
      isActive: () => active,
      getStatus,
      setCornerHere: async () => {
        const p = camera.position;
        cfg.corner = { x: Number(p.x.toFixed(2)), y: Number((p.y - 1.48).toFixed(2)), z: Number(p.z.toFixed(2)) };
        await saveCfg();
        return cfg.corner;
      },
      setEndHere: async () => {
        const p = camera.position;
        cfg.end = { x: Number(p.x.toFixed(2)), y: Number((p.y - 1.48).toFixed(2)), z: Number(p.z.toFixed(2)) };
        await saveCfg();
        return cfg.end;
      },
      tick: () => {
        if (!active || !awGroup.visible) return;
        const now = performance.now();
        const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameT) / 1000));
        lastFrameT = now;
        const phase = (now * 0.0022) % 1;
        for (const ch of awGroup.children as any[]) {
          if (ch.userData && typeof ch.userData.arrowS === 'number' && ch.material) {
            const w = 0.5 + 0.5 * Math.sin(ch.userData.arrowS * 0.9 - phase * Math.PI * 2);
            ch.material.opacity = ch.userData.arrowS < walkS - 0.2 ? 0.08 : (0.45 + w * 0.55);
          }
        }
        if (playing && pts.length >= 2) {
          const stopAt = Math.max(0.3, totalLen - 1.0);
          const easeIn = Math.min(1, 0.35 + (walkS / 1.4) * 0.65);
          const easeOut = Math.min(1, 0.25 + ((stopAt - walkS) / 1.8) * 0.75);
          // Gently slow down around the 90° right corner for natural cinematic turning
          const cornerSlow = Math.abs(walkS - cornerS) < 1.2 ? 0.72 : 1.0;
          const spd = 1.42 * easeIn * Math.max(0.22, easeOut) * cornerSlow;
          walkS = Math.min(stopAt, walkS + dt * spd);
          const pos = evalS(walkS);
          const ahead = evalS(Math.min(totalLen, walkS + 2.2));
          const nb = (window as any).__NAMMA_BRIDGE;
          nb?.setPosXZ?.(pos.x, pos.z);
          const tgtY = pos.y + 1.48;
          camera.position.y += (tgtY - camera.position.y) * (1 - Math.exp(-5.0 * dt));
          const cf = camera.getWorldDirection(new THREE.Vector3());
          const dx = ahead.x - pos.x, dz = ahead.z - pos.z;
          const dl = Math.hypot(dx, dz);
          if (dl > 0.05) {
            const angCur = Math.atan2(-cf.x, -cf.z);
            const angDes = Math.atan2(-dx, -dz);
            const errYaw = Math.atan2(Math.sin(angDes - angCur), Math.cos(angDes - angCur));
            const desiredPitch = -0.07;
            const curPitch = Math.asin(Math.max(-0.99, Math.min(0.99, cf.y)));
            const k = 1 - Math.exp(-4.4 * dt);
            nb?.addLook?.(errYaw * k * (1), (desiredPitch - curPitch) * k);
          }
          if (walkS >= stopAt - 0.02) playing = false;
        }
      },
    };
    (window as any).__NAMMA_AUTOWALK = __aw;
    window.addEventListener('keydown', (e: KeyboardEvent) => {
      if (['w','a','s','d','W','A','S','D'].includes(e.key) && __aw.isActive()) playing = false;
    });
  }
  __aw?.tick?.();
  // __NAMMA_AUTOWALK_END
  updateSuppressedPortals(suppressedPortalIds, activePortals, feetPos);
  if (!isTransitioningSplat && activePortals.length > 0 && smoothVel.lengthSq() > 0.002) {
    const hitPortal = findTriggeredPortal(activePortals, feetPos, now, teleportCooldownUntilMs, 0.85, suppressedPortalIds);
    if (hitPortal) {
      void activateTeleportPortal(hitPortal);
    }
  }

  renderer.render(scene, camera);
  poiManager.updateScreenLabels(camera, window.innerWidth, window.innerHeight, scene);
  portalWorld.tick(camera, window.innerWidth, window.innerHeight, now);
  drawMinimap($<HTMLCanvasElement>("minimap-canvas"), navEngine, poiManager.pois, feetPos, yaw, activePortals);

  fpsFrames++;
  if (now - fpsLast >= 500) {
    fpsVal = Math.round((fpsFrames * 1000) / (now - fpsLast));
    fpsFrames = 0; fpsLast = now;
    $("telemetry").textContent = `${fpsVal} FPS | ${feetPos.x.toFixed(2)}, ${feetPos.y.toFixed(2)}, ${feetPos.z.toFixed(2)}`;
  }
}

async function initApp(): Promise<void> {
  const select = $<HTMLSelectElement>("venue-select");
  let venues: VenueManifestItem[] = [];
  try {
    const res = await fetch(`${ASSET_BASE}/venues/venues.json?v=${Date.now()}`);
    if (res.ok && !String(res.headers.get("content-type") || "").includes("text/html")) {
      venues = (await res.json()) as VenueManifestItem[];
    }
  } catch { /* none */ }

  if (venues.length === 0) {
    venues = [
      { id: "iitb_auditorium", name: "IITB Auditorium" },
      { id: "iitb_floor", name: "IITB White Floor" },
    ];
  }
  builtinRooms.length = 0;
  for (const v of venues) {
    let spawnPosition: [number, number, number] | undefined;
    let spawnYaw: number | undefined;
    let floorY: number | undefined;
    if (v.spawn?.position) {
      floorY = +(v.spawn.position[1] - eyeHeight).toFixed(3);
      spawnPosition = [v.spawn.position[0], floorY, v.spawn.position[2]];
      if (v.spawn.target) {
        const dx = v.spawn.target[0] - v.spawn.position[0];
        const dz = v.spawn.target[2] - v.spawn.position[2];
        if (dx * dx + dz * dz > 1e-4) spawnYaw = Math.atan2(-dx, -dz);
      }
    }
    builtinRooms.push({
      id: v.id,
      name: v.name,
      isUploaded: false,
      floorY,
      spawnPosition,
      spawnYaw,
    });
  }
  syncRoomSelectors();

  const params = new URLSearchParams(window.location.search);
  const reqVenue = params.get("venue");
  const initial = reqVenue && venues.some((v) => v.id === reqVenue) ? reqVenue : venues[0].id;
  select.value = initial;
  select.addEventListener("change", () => { void loadVenue(select.value); });

  await loadVenue(initial);

  const syncId = params.get("sync") || params.get("from");
  if (syncId) {
    const p = poiManager.pois.find((x) => x.id === syncId) ?? poiManager.search(syncId)[0];
    if (p) { teleportToPoi(p); arNav.alignAtPoi(feetPos, 0); }
  }
  const reqTo = params.get("to") || params.get("poi");
  if (reqTo) {
    const hit = poiManager.pois.find((x) => x.id === reqTo) ?? poiManager.search(reqTo)[0];
    if (hit) routeToPoi(hit);
  }
  if (params.get("ar") === "1") {
    $("ar-panel").classList.remove("hidden");
    showToast("Tap 'Start Live AR' to launch camera wayfinding.", 4000);
  }

  renderer.setAnimationLoop(animate);
}

void initApp();