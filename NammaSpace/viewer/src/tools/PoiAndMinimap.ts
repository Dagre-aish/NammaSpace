import * as THREE from "three";
import Fuse from "fuse.js";
import type { POI } from "../types";
import type { NavEngine } from "../navigation/NavEngine";
import { pullCloudPois, pushCloudPois } from "../cloud/SupabasePoiSync";

export class PoiManager {
  private occRay = new THREE.Raycaster();
  private occDir = new THREE.Vector3();
  private occTarget = new THREE.Vector3();
  private lastOccMs = 0;
  private occludedIds = new Set<string>();

  public pois: POI[] = [];
  private venueId = "";
  private fuse!: Fuse<POI>;
  private labelsLayer: HTMLElement;
  private tagEls = new Map<string, HTMLDivElement>();
  private onSelectPoi: (poi: POI) => void;
  private proj = new THREE.Vector3();

  constructor(labelsLayer: HTMLElement, onSelectPoi: (poi: POI) => void) {
    this.labelsLayer = labelsLayer;
    this.onSelectPoi = onSelectPoi;
    this.rebuildIndex();
  }

  public async load(venueId: string, poisUrl: string): Promise<void> {
    this.venueId = venueId;
    let loaded: POI[] = [];

    // 1. Prioritize committed venue pois.json
    try {
      const res = await fetch(poisUrl);
      if (res.ok && !String(res.headers.get("content-type") || "").includes("text/html")) {
        const data = (await res.json()) as POI[];
        if (Array.isArray(data)) loaded = data;
      }
    } catch { /* ignore */ }

    // 2. Overlay local edits if saved
    const local = localStorage.getItem(`namma_pois_v5_${venueId}`);
    if (local) {
      try {
        const parsed = JSON.parse(local) as POI[];
        if (Array.isArray(parsed) && parsed.length > 0) loaded = parsed;
      } catch { /* ignore */ }
    }

    // 3. Optional Supabase cloud sync
    const cloud = await pullCloudPois(venueId);
    if (cloud && cloud.length > 0) loaded = cloud;

    this.pois = loaded;
    this.rebuildIndex();
    this.rebuildDomTags();
  }

  public addPoi(poi: POI): void {
    this.pois.push(poi);
    this.persist();
    this.rebuildIndex();
    this.rebuildDomTags();
  }

  public renamePoi(id: string, newName: string): void {
    const p = this.pois.find((x) => x.id === id);
    if (!p) return;
    p.name = newName;
    this.persist();
    this.rebuildIndex();
    this.rebuildDomTags();
  }

  public updateOcclusion(camera: THREE.Camera, collider: THREE.Object3D | null, nowMs: number): void {
    if (!collider || nowMs - this.lastOccMs < 100) return;
    this.lastOccMs = nowMs;
    this.occludedIds.clear();
    const camPos = camera.position;
    for (const poi of this.pois) {
      this.occTarget.set(poi.position[0], poi.position[1] + 0.08, poi.position[2]);
      const dist = camPos.distanceTo(this.occTarget);
      if (dist < 0.6) continue;
      this.occDir.subVectors(this.occTarget, camPos).normalize();
      this.occRay.set(camPos, this.occDir);
      this.occRay.far = dist - 0.25;
      const hits = this.occRay.intersectObject(collider, true);
      if (hits.length > 0 && hits[0].distance < dist - 0.25) {
        this.occludedIds.add(poi.id);
      }
    }
    const layer = (this as any).layer as HTMLElement | undefined;
    if (layer) {
      layer.querySelectorAll<HTMLElement>("[data-poi-id]").forEach((el) => {
        const occ = this.occludedIds.has(el.dataset.poiId || "");
        el.style.opacity = occ ? "0.14" : "1";
        el.style.pointerEvents = occ ? "none" : "auto";
      });
    }
  }

  public deletePoi(id: string): void {
    this.pois = this.pois.filter((p) => p.id !== id);
    this.persist();
    this.rebuildIndex();
    this.rebuildDomTags();
  }

  public async resetToCommitted(poisUrl: string): Promise<void> {
    localStorage.removeItem(`namma_pois_v5_${this.venueId}`);
    await this.load(this.venueId, poisUrl);
  }

  public clear(venueId = ""): void {
    this.venueId = venueId;
    this.pois = [];
    this.occludedIds.clear();
    this.occlHidden.clear();
    this.rebuildIndex();
    this.rebuildDomTags();
  }

  private persist(): void {
    localStorage.setItem(`namma_pois_v5_${this.venueId}`, JSON.stringify(this.pois));
    void pushCloudPois(this.venueId, this.pois);
  }

  private rebuildIndex(): void {
    this.fuse = new Fuse(this.pois, {
      includeScore: true,
      threshold: 0.38,
      ignoreLocation: true,
      keys: [
        { name: "name", weight: 0.50 },
        { name: "aliases", weight: 0.30 },
        { name: "category", weight: 0.20 },
      ],
    });
  }

  public search(query: string, category = "All", userPos?: THREE.Vector3): POI[] {
    const catOk = (p: POI) => category === "All" || p.category.toLowerCase() === category.toLowerCase();
    const q = query.trim();
    if (!q) {
      const list = this.pois.filter(catOk);
      if (userPos) {
        return [...list].sort((a, b) =>
          Math.hypot(a.position[0] - userPos.x, a.position[2] - userPos.z) -
          Math.hypot(b.position[0] - userPos.x, b.position[2] - userPos.z)
        );
      }
      return list;
    }
    const hits = this.fuse.search(q).filter((h) => catOk(h.item));
    return hits
      .map((h) => {
        const sFuzzy = h.score ?? 0.5;
        const d2d = userPos ? Math.hypot(h.item.position[0] - userPos.x, h.item.position[2] - userPos.z) : 0;
        const rank = 0.85 * sFuzzy + 0.15 * Math.min(d2d / 30.0, 1.0);
        return { item: h.item, rank };
      })
      .sort((a, b) => a.rank - b.rank)
      .map((x) => x.item);
  }

  private rebuildDomTags(): void {
    this.labelsLayer.innerHTML = "";
    this.tagEls.clear();
    for (const poi of this.pois) {
      const el = document.createElement("div");
      el.className = "poi-tag"; el.dataset.poiId = poi.id;
      el.textContent = poi.name;
      el.addEventListener("click", (e) => { e.stopPropagation(); this.onSelectPoi(poi); });
      this.labelsLayer.appendChild(el);
      this.tagEls.set(poi.id, el);
    }
  }

  private occlRay = new THREE.Raycaster();
  private occlDir = new THREE.Vector3();
  private occlTarget = new THREE.Vector3();
  private lastOcclPos = new THREE.Vector3(1e9, 1e9, 1e9);
  private lastOcclTime = 0;
  private lastOcclPoiCount = -1;
  private occlHidden = new Map<string, boolean>();

  private refreshOcclusion(camera: THREE.Camera, occluderRoot: THREE.Object3D): void {
    const meshes: THREE.Mesh[] = [];
    occluderRoot.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh)) return;
      const anyObj = obj as unknown as Record<string, unknown>;
      if (anyObj.packedSplats || anyObj.isSplatMesh) return;
      const geo = obj.geometry as THREE.BufferGeometry | undefined;
      if (!geo || (geo as unknown as Record<string, unknown>).isInstancedBufferGeometry) return;
      const posAttr = geo.getAttribute("position");
      if (!posAttr || posAttr.count < 500) return;
      meshes.push(obj);
    });
    if (meshes.length === 0) {
      this.occlHidden.clear();
      return;
    }

    (this.occlRay as unknown as { firstHitOnly?: boolean }).firstHitOnly = true;
    const savedSides: Array<[THREE.Material, THREE.Side]> = [];
    for (const m of meshes) {
      const mats = Array.isArray(m.material) ? m.material : [m.material];
      for (const mat of mats) {
        if (mat && mat.side !== THREE.DoubleSide) {
          savedSides.push([mat, mat.side]);
          mat.side = THREE.DoubleSide;
        }
      }
    }

    try {
      for (const poi of this.pois) {
        this.occlTarget.set(poi.position[0], poi.position[1] + 0.18, poi.position[2]);
        this.occlDir.subVectors(this.occlTarget, camera.position);
        const dist = this.occlDir.length();
        if (dist <= 1.6) {
          this.occlHidden.set(poi.id, false);
          continue;
        }
        this.occlDir.divideScalar(dist);
        this.occlRay.set(camera.position, this.occlDir);
        this.occlRay.near = 0.25;
        this.occlRay.far = Math.max(0.3, dist - 0.65);
        const hits = this.occlRay.intersectObjects(meshes, false);
        this.occlHidden.set(poi.id, hits.length > 0);
      }
    } finally {
      for (const [mat, side] of savedSides) mat.side = side;
    }
  }

  public updateScreenLabels(
    camera: THREE.Camera,
    width: number,
    height: number,
    occluderRoot?: THREE.Object3D,
  ): void {
    if (occluderRoot && this.pois.length > 0) {
      const now = performance.now();
      const dt = now - this.lastOcclTime;
      const moved = camera.position.distanceToSquared(this.lastOcclPos) > 0.64;
      if ((moved && dt > 450) || dt > 2500 || this.lastOcclPoiCount !== this.pois.length) {
        this.refreshOcclusion(camera, occluderRoot);
        this.lastOcclPos.copy(camera.position);
        this.lastOcclTime = now;
        this.lastOcclPoiCount = this.pois.length;
      }
    }

    for (const poi of this.pois) {
      const el = this.tagEls.get(poi.id);
      if (!el) continue;
      if (this.occlHidden.get(poi.id)) {
        el.style.display = "none";
        continue;
      }
      this.proj.set(poi.position[0], poi.position[1] + 0.08, poi.position[2]).project(camera);
      const visible = this.proj.z >= -1 && this.proj.z <= 1 && Math.abs(this.proj.x) <= 1.05 && Math.abs(this.proj.y) <= 1.05;
      if (!visible) {
        el.style.display = "none";
      } else {
        el.style.display = "block";
        el.style.left = `${(this.proj.x * 0.5 + 0.5) * width}px`;
        el.style.top = `${(-this.proj.y * 0.5 + 0.5) * height}px`;
      }
    }
  }
}

export function drawMinimap(
  canvas: HTMLCanvasElement,
  nav: NavEngine,
  pois: POI[],
  playerPos: THREE.Vector3,
  playerYaw: number,
  portals: ReadonlyArray<{ position: [number, number, number] }> = [],
): void {
  const ctx = canvas.getContext("2d");
  const g = nav.getEffectiveGrid();
  if (!ctx || !g) return;

  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#0a101a";
  ctx.fillRect(0, 0, w, h);

  const sx = w / g.width, sy = h / g.height;
  for (let z = 0; z < g.height; z++) {
    for (let x = 0; x < g.width; x++) {
      ctx.fillStyle = g.cells[z * g.width + x] === 0 ? "#1e293b" : "#0b111d";
      ctx.fillRect(x * sx, z * sy, Math.ceil(sx), Math.ceil(sy));
    }
  }

  const toPx = (wx: number, wz: number): [number, number] => [
    ((wx - g.originX) / g.cellSize) * sx,
    ((wz - g.originZ) / g.cellSize) * sy,
  ];

  // Active path
  if (nav.currentPath.length >= 2) {
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    nav.currentPath.forEach((pt, idx) => {
      const [px, py] = toPx(pt.x, pt.z);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  // Dynamic obstacles
  ctx.fillStyle = "#f43f5e";
  for (const obs of nav.dynamicObstacles) {
    const [ox, oy] = toPx(obs.pos.x, obs.pos.z);
    ctx.beginPath(); ctx.arc(ox, oy, 4, 0, Math.PI * 2); ctx.fill();
  }

  // POIs
  ctx.fillStyle = "#f59e0b";
  for (const p of pois) {
    const [px, py] = toPx(p.position[0], p.position[2]);
    ctx.beginPath(); ctx.arc(px, py, 2.8, 0, Math.PI * 2); ctx.fill();
  }

  // Teleport Portals
  ctx.fillStyle = "#38bdf8";
  ctx.strokeStyle = "#fef08a";
  ctx.lineWidth = 1.2;
  for (const pt of portals) {
    const [px, py] = toPx(pt.position[0], pt.position[2]);
    ctx.beginPath();
    ctx.moveTo(px, py - 5);
    ctx.lineTo(px + 5, py);
    ctx.lineTo(px, py + 5);
    ctx.lineTo(px - 5, py);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // Player dot + heading cone
  const [ux, uy] = toPx(playerPos.x, playerPos.z);
  const fx = -Math.sin(playerYaw), fz = -Math.cos(playerYaw);
  ctx.strokeStyle = "#b7f36b";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(ux + fx * 11, uy + fz * 11); ctx.stroke();
  ctx.fillStyle = "#b7f36b";
  ctx.beginPath(); ctx.arc(ux, uy, 4, 0, Math.PI * 2); ctx.fill();
}