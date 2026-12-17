import * as THREE from "three";
import type { NavGridData } from "../types";
import type { CollisionWorld } from "../physics/CollisionWorld";
import { RecastNavEngine } from "./RecastNavEngine";

export interface TurnInstruction {
  action: "start" | "straight" | "left" | "right" | "slight-left" | "slight-right" | "arrive";
  text: string;
  distanceM: number;
  waypoint: THREE.Vector3;
}

export interface RouteResult {
  valid: boolean;
  waypoints: THREE.Vector3[];
  instructions: TurnInstruction[];
  totalDistanceM: number;
  etaSeconds: number;
  backend: "recast3d" | "grid2d";
}

export interface DynamicObstacle {
  pos: THREE.Vector3;
  radius: number;
}

class MinHeap {
  private ids: number[] = [];
  private prios: number[] = [];
  get size(): number { return this.ids.length; }
  push(id: number, p: number): void {
    this.ids.push(id); this.prios.push(p);
    let i = this.ids.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.prios[parent] <= this.prios[i]) break;
      [this.ids[parent], this.ids[i]] = [this.ids[i], this.ids[parent]];
      [this.prios[parent], this.prios[i]] = [this.prios[i], this.prios[parent]];
      i = parent;
    }
  }
  pop(): number {
    const top = this.ids[0];
    const lastId = this.ids.pop()!;
    const lastP = this.prios.pop()!;
    if (this.ids.length > 0) {
      this.ids[0] = lastId; this.prios[0] = lastP;
      let i = 0; const n = this.ids.length;
      while (true) {
        const l = (i << 1) + 1, r = l + 1;
        let sm = i;
        if (l < n && this.prios[l] < this.prios[sm]) sm = l;
        if (r < n && this.prios[r] < this.prios[sm]) sm = r;
        if (sm === i) break;
        [this.ids[sm], this.ids[i]] = [this.ids[i], this.ids[sm]];
        [this.prios[sm], this.prios[i]] = [this.prios[i], this.prios[sm]];
        i = sm;
      }
    }
    return top;
  }
}

export class RouteAutoWalker {
  private curve: THREE.CatmullRomCurve3 | null = null;
  private length = 0;
  private traveled = 0;
  private maxSpeed = 1.45;
  public active = false;

  public start(waypoints: THREE.Vector3[], speedMps = 1.45): boolean {
    if (waypoints.length < 2) return false;
    this.curve = new THREE.CatmullRomCurve3(waypoints, false, "centripetal", 0.5);
    this.length = Math.max(0.15, this.curve.getLength());
    this.traveled = 0;
    this.maxSpeed = speedMps;
    this.active = true;
    return true;
  }

  public stop(): void { this.active = false; }

  public step(dt: number, outPos: THREE.Vector3): { done: boolean; yaw: number } {
    if (!this.active || !this.curve) return { done: true, yaw: 0 };
    // Smooth ease-in and ease-out near start and destination
    const rem = Math.max(0, this.length - this.traveled);
    const easeIn = Math.min(1, this.traveled / 0.65 + 0.25);
    const easeOut = Math.min(1, rem / 0.85 + 0.20);
    const curSpeed = this.maxSpeed * Math.min(easeIn, easeOut);
    this.traveled = Math.min(this.length, this.traveled + curSpeed * dt);

    const t = this.traveled / this.length;
    const pt = this.curve.getPointAt(t);
    // Look 1.6m ahead along the curve so turns through doorways feel natural and cinematic
    const tAhead = Math.min(1.0, (this.traveled + 1.6) / this.length);
    const ahead = this.curve.getPointAt(tAhead);
    const dx = ahead.x - pt.x, dz = ahead.z - pt.z;
    const yaw = Math.hypot(dx, dz) > 0.05 ? Math.atan2(-dx, -dz) : 0;

    outPos.set(pt.x, pt.y, pt.z);
    if (t >= 0.992) {
      this.active = false;
      return { done: true, yaw };
    }
    return { done: false, yaw };
  }
}

export class NavEngine {
  private scene: THREE.Scene;
  private pathGroup = new THREE.Group();
  private obstacleGroup = new THREE.Group();
  private recast = new RecastNavEngine();
  public grid: NavGridData | null = null;
  private inflated = new Uint8Array(0);
  private wallDist = new Float32Array(0);
  public currentPath: THREE.Vector3[] = [];
  public lastRoute: RouteResult | null = null;
  public dynamicObstacles: DynamicObstacle[] = [];
  public navBackend: "recast3d" | "grid2d" = "grid2d";
  private preferGridOverride = false;
  private currentStart: THREE.Vector3 | null = null;
  private currentGoal: THREE.Vector3 | null = null;

  // Sleek modern floor carpet + animated flat chevrons (shared GPU materials)
  private chevronMeshes: THREE.Mesh[] = [];
  private carpetMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee, transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false,
  });
  private coreLineMat = new THREE.MeshBasicMaterial({
    color: 0x67e8f9, transparent: true, opacity: 0.78, side: THREE.DoubleSide, depthWrite: false,
  });
  private chevGeo: THREE.BufferGeometry;
  private ringMat = new THREE.MeshBasicMaterial({ color: 0xb7f36b, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false });
  private coneRedMat = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.45 });
  private coneStripeMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc });
  private coneRingMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false });

  public onGridChanged: (() => void) | null = null;

  constructor(scene: THREE.Scene) {
    this.scene = scene;
    const shape = new THREE.Shape();
    shape.moveTo(0, 0.09);
    shape.lineTo(0.10, -0.04);
    shape.lineTo(0.06, -0.07);
    shape.lineTo(0, 0.02);
    shape.lineTo(-0.06, -0.07);
    shape.lineTo(-0.10, -0.04);
    shape.closePath();
    this.chevGeo = new THREE.ShapeGeometry(shape);
    this.chevGeo.rotateX(-Math.PI / 2);
    this.chevGeo.rotateY(Math.PI);

    this.scene.add(this.pathGroup);
    this.scene.add(this.obstacleGroup);
  }

  public setPathVisible(visible: boolean): void { this.pathGroup.visible = visible; }
  public getNavBackend(): "recast3d" | "grid2d" { return this.navBackend; }

  public tick(nowMs: number): void {
    if (!this.pathGroup.visible || this.chevronMeshes.length === 0) return;
    const n = this.chevronMeshes.length;
    const phase = (nowMs * 0.004) % n;
    for (let i = 0; i < n; i++) {
      const d = Math.abs(((i - phase + n) % n));
      const p = Math.max(0.28, 1.0 - Math.min(d, n - d) * 0.30);
      (this.chevronMeshes[i].material as THREE.MeshBasicMaterial).opacity = p;
    }
  }

  public async loadOrSeed(venueId: string, gridUrl: string, collision: CollisionWorld, floorY: number): Promise<void> {
    this.preferGridOverride = false;
    this.recast.dispose();
    this.clearPathVisual();
    this.clearDynamicObstacles(false);

    void this.recast.buildFromMesh(collision.getColliderMesh(), floorY).then((ok) => {
      if (ok) {
        const m = (window as any).__nammaMetrics;
        if (m) m.recastReady = true;
      }
    });

    try {
      const res = await fetch(gridUrl);
      if (res.ok && !String(res.headers.get("content-type") || "").includes("text/html")) {
        const data = (await res.json()) as NavGridData;
        if (data && Array.isArray(data.cells) && data.width > 0 && data.height > 0) {
          this.grid = data;
          this.rebuildInflated();
          this.onGridChanged?.();
          return;
        }
      }
    } catch { /* fallback */ }

    const b = collision.getBounds();
    this.seedOpenFloor(b, floorY);
  }

  public seedOpenFloor(bounds: THREE.Box3, floorY: number): void {
    this.preferGridOverride = false;
    this.recast.dispose();
    this.clearPathVisual();
    this.clearDynamicObstacles(false);
    const cx = Number.isFinite(bounds.min.x) && Number.isFinite(bounds.max.x) ? (bounds.min.x + bounds.max.x) * 0.5 : 0;
    const cz = Number.isFinite(bounds.min.z) && Number.isFinite(bounds.max.z) ? (bounds.min.z + bounds.max.z) * 0.5 : 0;
    const rawSpanX = Number.isFinite(bounds.max.x - bounds.min.x) ? bounds.max.x - bounds.min.x + 4 : 16;
    const rawSpanZ = Number.isFinite(bounds.max.z - bounds.min.z) ? bounds.max.z - bounds.min.z + 4 : 16;
    const spanX = Math.max(16, Math.min(80, rawSpanX));
    const spanZ = Math.max(16, Math.min(80, rawSpanZ));
    const minX = cx - spanX * 0.5;
    const minZ = cz - spanZ * 0.5;
    const cellSize = Number(Math.max(0.22, Math.max(spanX, spanZ) / 64).toFixed(3));
    const width = Math.max(16, Math.ceil(spanX / cellSize));
    const height = Math.max(16, Math.ceil(spanZ / cellSize));
    this.grid = {
      cellSize,
      originX: minX,
      originZ: minZ,
      floorY,
      width,
      height,
      agentRadius: 0.14,
      cells: new Array(width * height).fill(0),
    };
    this.rebuildInflated();
    this.onGridChanged?.();
  }

  public getEffectiveGrid() {
    if (!this.grid) return null;
    return { ...this.grid, cells: this.inflated };
  }

  public isWorldWalkable(wx: number, wz: number): boolean {
    if (!this.grid) return true;
    const [gx, gz] = this.worldToCell(wx, wz);
    return this.inflated[gz * this.grid.width + gx] === 0;
  }

  public paintCell(gx: number, gz: number, val: 0 | 1, radiusCells: number): void {
    if (!this.grid) return;
    this.preferGridOverride = true;
    const { width, height, cells } = this.grid;
    for (let dz = -radiusCells; dz <= radiusCells; dz++) {
      for (let dx = -radiusCells; dx <= radiusCells; dx++) {
        if (dx * dx + dz * dz > radiusCells * radiusCells) continue;
        const nx = gx + dx, nz = gz + dz;
        if (nx >= 0 && nx < width && nz >= 0 && nz < height) cells[nz * width + nx] = val;
      }
    }
    this.rebuildInflated();
    this.onGridChanged?.();
  }

  private rebuildInflated(): void {
    if (!this.grid) return;
    const { width, height, cells, cellSize, agentRadius } = this.grid;
    const out = new Uint8Array(width * height);
    const r = agentRadius > 0.01 ? Math.max(0, Math.min(1, Math.round(agentRadius / cellSize))) : 0;
    for (let z = 0; z < height; z++) {
      for (let x = 0; x < width; x++) {
        if (cells[z * width + x] === 1) {
          if (r === 0) { out[z * width + x] = 1; continue; }
          for (let dz = -r; dz <= r; dz++) {
            const nz = z + dz;
            if (nz < 0 || nz >= height) continue;
            for (let dx = -r; dx <= r; dx++) {
              if (dx * dx + dz * dz > r * r) continue;
              const nx = x + dx;
              if (nx >= 0 && nx < width) out[nz * width + nx] = 1;
            }
          }
        }
      }
    }
    for (const obs of this.dynamicObstacles) {
      const [ox, oz] = this.worldToCell(obs.pos.x, obs.pos.z);
      const rad = Math.max(1, Math.ceil((obs.radius + 0.16) / cellSize));
      for (let dz = -rad; dz <= rad; dz++) {
        const nz = oz + dz;
        if (nz < 0 || nz >= height) continue;
        for (let dx = -rad; dx <= rad; dx++) {
          if (dx * dx + dz * dz > rad * rad) continue;
          const nx = ox + dx;
          if (nx >= 0 && nx < width) out[nz * width + nx] = 1;
        }
      }
    }
    this.inflated = out;

    // 2-pass Chamfer Distance Transform (wall clearance map so paths stay centered down corridors!)
    const dist = new Float32Array(width * height);
    for (let i = 0; i < dist.length; i++) dist[i] = out[i] === 1 ? 0 : 999;
    for (let z = 0; z < height; z++) {
      for (let x = 0; x < width; x++) {
        const i = z * width + x;
        if (dist[i] === 0) continue;
        let v = dist[i];
        if (x > 0) v = Math.min(v, dist[i - 1] + 1);
        if (z > 0) v = Math.min(v, dist[i - width] + 1);
        if (x > 0 && z > 0) v = Math.min(v, dist[i - width - 1] + 1.414);
        if (x + 1 < width && z > 0) v = Math.min(v, dist[i - width + 1] + 1.414);
        dist[i] = v;
      }
    }
    for (let z = height - 1; z >= 0; z--) {
      for (let x = width - 1; x >= 0; x--) {
        const i = z * width + x;
        if (dist[i] === 0) continue;
        let v = dist[i];
        if (x + 1 < width) v = Math.min(v, dist[i + 1] + 1);
        if (z + 1 < height) v = Math.min(v, dist[i + width] + 1);
        if (x + 1 < width && z + 1 < height) v = Math.min(v, dist[i + width + 1] + 1.414);
        if (x > 0 && z + 1 < height) v = Math.min(v, dist[i + width - 1] + 1.414);
        dist[i] = v;
      }
    }
    this.wallDist = dist;
  }

  public worldToCell(x: number, z: number): [number, number] {
    if (!this.grid) return [0, 0];
    const gx = Math.max(0, Math.min(this.grid.width - 1, Math.floor((x - this.grid.originX) / this.grid.cellSize)));
    const gz = Math.max(0, Math.min(this.grid.height - 1, Math.floor((z - this.grid.originZ) / this.grid.cellSize)));
    return [gx, gz];
  }

  public cellToWorld(gx: number, gz: number): THREE.Vector3 {
    if (!this.grid) return new THREE.Vector3();
    return new THREE.Vector3(
      this.grid.originX + (gx + 0.5) * this.grid.cellSize,
      this.grid.floorY + 0.04,
      this.grid.originZ + (gz + 0.5) * this.grid.cellSize,
    );
  }

  private findNearestWalkable(gx: number, gz: number): [number, number] | null {
    if (!this.grid) return null;
    const { width, height } = this.grid;
    if (this.inflated[gz * width + gx] === 0) return [gx, gz];
    for (let r = 1; r <= 64; r++) {
      for (let dz = -r; dz <= r; dz++) {
        for (let dx = -r; dx <= r; dx++) {
          if (Math.abs(dx) !== r && Math.abs(dz) !== r) continue;
          const nx = gx + dx, nz = gz + dz;
          if (nx >= 0 && nx < width && nz >= 0 && nz < height && this.inflated[nz * width + nx] === 0) return [nx, nz];
        }
      }
    }
    return null;
  }

  private hasClearLos(a: [number, number], b: [number, number], minClearance = 1.4): boolean {
    if (!this.grid) return false;
    const { width, height } = this.grid;
    let [x0, y0] = a; const [x1, y1] = b;
    const dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    let err = dx - dy;
    let step = 0;
    while (true) {
      if (x0 < 0 || x0 >= width || y0 < 0 || y0 >= height) return false;
      const idx = y0 * width + x0;
      if (this.inflated[idx] === 1) return false;
      if (minClearance > 0 && step > 1 && (x0 !== x1 || y0 !== y1) && this.wallDist[idx] < minClearance) return false;
      if (x0 === x1 && y0 === y1) return true;
      const prevX = x0, prevY = y0;
      const e2 = err * 2;
      if (e2 > -dy) { err -= dy; x0 += sx; }
      if (e2 < dx) { err += dx; y0 += sy; }
      // Prevent diagonal Bresenham steps from leaking across 1-cell-thick wall corners
      if (x0 !== prevX && y0 !== prevY) {
        if (this.inflated[prevY * width + x0] === 1 || this.inflated[y0 * width + prevX] === 1) return false;
      }
      step++;
    }
  }

  private hasWorldLos(a: THREE.Vector3, b: THREE.Vector3, minClearance = 0.0): boolean {
    if (!this.grid) return false;
    return this.hasClearLos(this.worldToCell(a.x, a.z), this.worldToCell(b.x, b.z), minClearance);
  }

  private chaikinSmooth(pts: THREE.Vector3[]): THREE.Vector3[] {
    if (pts.length < 3 || !this.grid) return pts;
    // Corner-preserving, wall-verified filleting: never drops a doorway corner or cuts through walls
    const out: THREE.Vector3[] = [pts[0]];
    for (let i = 1; i < pts.length - 1; i++) {
      const prev = out[out.length - 1];
      const cur = pts[i];
      const nxt = pts[i + 1];
      const d1 = Math.max(0.05, cur.distanceTo(prev));
      const d2 = Math.max(0.05, cur.distanceTo(nxt));
      const q = cur.clone().lerp(prev, Math.min(0.28, 0.28 / d1));
      const r = cur.clone().lerp(nxt, Math.min(0.28, 0.28 / d2));
      if (
        this.isWorldWalkable(q.x, q.z) &&
        this.isWorldWalkable(r.x, r.z) &&
        this.hasWorldLos(prev, q, 0.0) &&
        this.hasWorldLos(q, r, 0.0) &&
        this.hasWorldLos(r, nxt, 0.0)
      ) {
        out.push(q, r);
      } else {
        out.push(cur);
      }
    }
    out.push(pts[pts.length - 1]);
    return out;
  }

  private runCenterlineAStar(startWorld: THREE.Vector3, goalWorld: THREE.Vector3): THREE.Vector3[] | null {
    if (!this.grid) return null;
    const { width, height } = this.grid;
    const s0 = this.findNearestWalkable(...this.worldToCell(startWorld.x, startWorld.z));
    const g0 = this.findNearestWalkable(...this.worldToCell(goalWorld.x, goalWorld.z));
    if (!s0 || !g0) return null;

    const total = width * height;
    const startIdx = s0[1] * width + s0[0];
    const goalIdx = g0[1] * width + g0[0];
    const gScore = new Float32Array(total).fill(Infinity);
    const parent = new Int32Array(total).fill(-1);
    const closed = new Uint8Array(total);
    const open = new MinHeap();
    gScore[startIdx] = 0;
    open.push(startIdx, Math.hypot(g0[0] - s0[0], g0[1] - s0[1]));

    const dirs: [number, number, number][] = [
      [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
      [1, 1, 1.414], [1, -1, 1.414], [-1, 1, 1.414], [-1, -1, 1.414],
    ];

    while (open.size > 0) {
      const cur = open.pop();
      if (closed[cur]) continue;
      closed[cur] = 1;
      if (cur === goalIdx) {
        const raw: [number, number][] = [];
        let p = cur;
        while (p !== -1) {
          raw.push([p % width, Math.floor(p / width)]);
          p = parent[p];
        }
        raw.reverse();

        // Clearance-preserving LOS string-pulling (never pulls path against doorframes!)
        let pts = raw;
        for (let pass = 0; pass < 3 && pts.length > 2; pass++) {
          const next: [number, number][] = [pts[0]];
          let anchor = 0;
          while (anchor < pts.length - 1) {
            let far = anchor + 1;
            for (let probe = pts.length - 1; probe > anchor + 1; probe--) {
              if (this.hasClearLos(pts[anchor], pts[probe], 1.5)) { far = probe; break; }
            }
            next.push(pts[far]);
            anchor = far;
          }
          pts = next;
        }
        return this.chaikinSmooth(pts.map(([gx, gz]) => this.cellToWorld(gx, gz)));
      }

      const cx = cur % width, cz = Math.floor(cur / width);
      for (const [dx, dz, stepCost] of dirs) {
        const nx = cx + dx, nz = cz + dz;
        if (nx < 0 || nx >= width || nz < 0 || nz >= height) continue;
        const ni = nz * width + nx;
        if (closed[ni] || this.inflated[ni] === 1) continue;
        if (dx !== 0 && dz !== 0 && (this.inflated[cz * width + (cx + dx)] === 1 || this.inflated[(cz + dz) * width + cx] === 1)) continue;
        // Centerline bias: prefer middle of hallways & doorways over hugging walls
        const wallPenalty = 3.0 / (this.wallDist[ni] + 0.5);
        const ng = gScore[cur] + stepCost + wallPenalty;
        if (ng < gScore[ni]) {
          gScore[ni] = ng;
          parent[ni] = cur;
          open.push(ni, ng + Math.hypot(g0[0] - nx, g0[1] - nz));
        }
      }
    }
    return null;
  }

  private buildRoute(wps: THREE.Vector3[], backend: "recast3d" | "grid2d"): RouteResult {
    const instructions: TurnInstruction[] = [];
    let totalDistanceM = 0;
    for (let i = 0; i < wps.length - 1; i++) {
      const seg = wps[i].distanceTo(wps[i + 1]);
      totalDistanceM += seg;
      if (i === 0) {
        instructions.push({ action: "start", text: `Head forward ${seg.toFixed(1)} m`, distanceM: +seg.toFixed(1), waypoint: wps[i + 1] });
      } else {
        const v1 = new THREE.Vector2(wps[i].x - wps[i - 1].x, wps[i].z - wps[i - 1].z).normalize();
        const v2 = new THREE.Vector2(wps[i + 1].x - wps[i].x, wps[i + 1].z - wps[i].z).normalize();
        const angle = (Math.atan2(v1.x * v2.y - v1.y * v2.x, v1.dot(v2)) * 180) / Math.PI;
        let action: TurnInstruction["action"] = "straight";
        let verb = "Continue straight";
        if (angle > 42) { action = "right"; verb = "Turn right"; }
        else if (angle > 20) { action = "slight-right"; verb = "Bear right"; }
        else if (angle < -42) { action = "left"; verb = "Turn left"; }
        else if (angle < -20) { action = "slight-left"; verb = "Bear left"; }
        instructions.push({ action, text: `${verb}, then ${seg.toFixed(1)} m`, distanceM: +seg.toFixed(1), waypoint: wps[i + 1] });
      }
    }
    instructions.push({ action: "arrive", text: "You have arrived", distanceM: 0, waypoint: wps[wps.length - 1] });
    return {
      valid: true, waypoints: wps, instructions,
      totalDistanceM: +totalDistanceM.toFixed(2),
      etaSeconds: Math.max(1, Math.round(totalDistanceM / 1.25)),
      backend,
    };
  }

  public computePath(startWorld: THREE.Vector3, goalWorld: THREE.Vector3, keepExistingOnFail = false): RouteResult | null {
    if (!this.grid) return null;
    this.currentStart = startWorld.clone();
    this.currentGoal = goalWorld.clone();

    // Single-story stays on wall-proof 2D Centerline A*; multi-story routes automatically climb stairs via Recast3D
    const fy0 = this.grid.floorY;
    const isMultiFloor =
      Math.abs(startWorld.y - goalWorld.y) > 1.35 ||
      Math.abs(startWorld.y - fy0) > 1.35 ||
      Math.abs(goalWorld.y - fy0) > 1.35;
    let wps: THREE.Vector3[] | null = null;
    let backend: "recast3d" | "grid2d" = "grid2d";
    if (isMultiFloor && !this.preferGridOverride && this.recast.isReady()) {
      const r3d = this.recast.computePath(startWorld, goalWorld, fy0);
      if (r3d && r3d.length >= 2) {
        wps = r3d.map((p) => new THREE.Vector3(p.x, p.y + 0.04, p.z));
        backend = "recast3d";
      }
    }
    if (!wps) {
      wps = this.runCenterlineAStar(startWorld, goalWorld);
      backend = "grid2d";
    }
    if (!wps && !this.preferGridOverride && this.recast.isReady()) {
      const r3d = this.recast.computePath(startWorld, goalWorld, fy0);
      if (r3d && r3d.length >= 2) {
        wps = r3d.map((p) => new THREE.Vector3(p.x, p.y + 0.04, p.z));
        backend = "recast3d";
      }
    }
    if (!wps || wps.length < 2) {
      if (!keepExistingOnFail) this.clearPathVisual();
      return null;
    }

    this.navBackend = backend;
    const route = this.buildRoute(wps, backend);
    this.currentPath = wps;
    this.lastRoute = route;
    this.render3DPath(wps);
    return route;
  }

  public dropObstacleOnActivePath(userPos: THREE.Vector3): RouteResult | null {
    if (!this.grid || this.currentPath.length < 2 || !this.currentGoal) return null;
    const curve = new THREE.CatmullRomCurve3(this.currentPath, false, "centripetal", 0.5);
    const mid = curve.getPointAt(0.48);
    mid.y = this.grid.floorY;

    this.dynamicObstacles.push({ pos: mid.clone(), radius: 0.42 });
    this.addConeMesh(mid);
    if (this.recast.isReady()) this.recast.addCylinderObstacle(mid, 0.42, 2.0);
    this.rebuildInflated();
    this.onGridChanged?.();
    return this.computePath(new THREE.Vector3(userPos.x, this.grid.floorY, userPos.z), this.currentGoal);
  }

  public clearDynamicObstacles(recompute = true): void {
    this.dynamicObstacles = [];
    this.recast.clearObstacles();
    while (this.obstacleGroup.children.length > 0) {
      const g = this.obstacleGroup.children.pop()!;
      g.traverse((o) => { if ((o as THREE.Mesh).geometry) (o as THREE.Mesh).geometry.dispose(); });
    }
    this.rebuildInflated();
    this.onGridChanged?.();
    if (recompute && this.currentStart && this.currentGoal) this.computePath(this.currentStart, this.currentGoal);
  }

  private addConeMesh(pos: THREE.Vector3): void {
    const grp = new THREE.Group();
    grp.position.set(pos.x, pos.y, pos.z);
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.52, 16), this.coneRedMat);
    cone.position.y = 0.26;
    const stripe = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.115, 0.10, 16), this.coneStripeMat);
    stripe.position.y = 0.26;
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.36, 0.44, 32), this.coneRingMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.03;
    grp.add(cone, stripe, ring);
    this.obstacleGroup.add(grp);
  }

  private clearPathMeshes(): void {
    this.chevronMeshes = [];
    while (this.pathGroup.children.length > 0) {
      const obj = this.pathGroup.children.pop() as THREE.Mesh;
      if (obj.geometry && obj.geometry !== this.chevGeo) obj.geometry.dispose();
      if (obj.material && obj.material !== this.carpetMat && obj.material !== this.coreLineMat && obj.material !== this.ringMat) {
        (obj.material as THREE.Material).dispose();
      }
    }
  }

  public clearPathVisual(): void {
    this.currentPath = [];
    this.lastRoute = null;
    this.clearPathMeshes();
  }

  private buildFlatRibbon(curve: THREE.CatmullRomCurve3, segs: number, halfW: number, y: number): THREE.BufferGeometry {
    const pos: number[] = [];
    const idx: number[] = [];
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const p = curve.getPointAt(t);
      const tan = curve.getTangentAt(t);
      const side = new THREE.Vector3(-tan.z, 0, tan.x).normalize().multiplyScalar(halfW);
      pos.push(p.x - side.x, y, p.z - side.z, p.x + side.x, y, p.z + side.z);
      if (i < segs) { const b = i * 2; idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2); }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setIndex(idx);
    return geo;
  }

  private render3DPath(wps: THREE.Vector3[]): void {
    this.clearPathMeshes();
    if (!this.grid || wps.length < 2) return;
    const fy = this.grid.floorY;
    const is3DPath = wps.some((p) => Math.abs(p.y - fy) > 0.35);
    const flat: THREE.Vector3[] = [];
    for (let i = 0; i < wps.length; i++) {
      const a = new THREE.Vector3(wps[i].x, is3DPath ? wps[i].y + 0.04 : fy + 0.03, wps[i].z);
      flat.push(a);
      if (i < wps.length - 1) {
        const b = new THREE.Vector3(wps[i + 1].x, is3DPath ? wps[i + 1].y + 0.04 : fy + 0.03, wps[i + 1].z);
        const segLen = a.distanceTo(b);
        const sub = Math.floor(segLen / 0.55);
        for (let s = 1; s < sub; s++) flat.push(a.clone().lerp(b, s / sub));
      }
    }
    const curve = new THREE.CatmullRomCurve3(flat, false, "centripetal", 0.2);
    const len = Math.max(0.25, curve.getLength());
    const segs = Math.max(24, Math.min(220, Math.round(len * 18)));

    // Sleek layered glowing floor carpet (outer halo + crisp center line)
    this.pathGroup.add(new THREE.Mesh(this.buildFlatRibbon(curve, segs, 0.11, fy + 0.03), this.carpetMat));
    this.pathGroup.add(new THREE.Mesh(this.buildFlatRibbon(curve, segs, 0.028, fy + 0.038), this.coreLineMat));

    // Smooth flat flowing chevrons every 0.65m
    const numChevs = Math.max(2, Math.floor(len / 0.65));
    for (let i = 1; i < numChevs; i++) {
      const t = i / numChevs;
      const p = curve.getPointAt(t);
      const tan = curve.getTangentAt(t);
      const mat = new THREE.MeshBasicMaterial({ color: 0xb7f36b, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false });
      const chev = new THREE.Mesh(this.chevGeo, mat);
      chev.position.set(p.x, fy + 0.055, p.z);
      chev.lookAt(p.x + tan.x, fy + 0.055, p.z + tan.z);
      this.pathGroup.add(chev);
      this.chevronMeshes.push(chev);
    }

    // Subtle destination target ring
    const end = flat[flat.length - 1];
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.20, 0.30, 32), this.ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(end.x, fy + 0.045, end.z);
    this.pathGroup.add(ring);
  }

  private lastTrimMs = 0;
  private lastLiveReplanMs = 0;
  private lastTrimPos = new THREE.Vector3(1e9, 0, 1e9);

  /** Live Google-Maps-style route tracking: trims passed path behind you AND reroutes immediately if you deviate or change rooms. */
  public updateLiveRoute(userPos: THREE.Vector3, goalWorld: THREE.Vector3, nowMs: number): RouteResult | null {
    if (!this.grid) return null;
    if (this.currentPath.length < 2) {
      return this.computePath(new THREE.Vector3(userPos.x, this.grid.floorY, userPos.z), goalWorld, true);
    }

    const distFromPath = this.getDistanceFromPath(userPos);
    const movedSinceTrim = Math.hypot(userPos.x - this.lastTrimPos.x, userPos.z - this.lastTrimPos.z);

    // 1. If user stepped off-route (> 0.65m) or entered another room, reroute live from current feet!
    if (distFromPath > 0.65 && nowMs - this.lastLiveReplanMs > 260) {
      this.lastLiveReplanMs = nowMs;
      this.lastTrimPos.copy(userPos);
      this.lastTrimMs = nowMs;
      return this.computePath(new THREE.Vector3(userPos.x, this.grid.floorY, userPos.z), goalWorld, true);
    }

    // 2. While walking along the route, continuously trim passed carpet behind user so the line moves with you!
    if (movedSinceTrim > 0.14 && nowMs - this.lastTrimMs > 90) {
      this.lastTrimMs = nowMs;
      this.lastTrimPos.copy(userPos);

      let bestSeg = 0, bestD = Infinity;
      const p2 = new THREE.Vector2(userPos.x, userPos.z);
      for (let i = 0; i < this.currentPath.length - 1; i++) {
        const a = new THREE.Vector2(this.currentPath[i].x, this.currentPath[i].z);
        const b = new THREE.Vector2(this.currentPath[i + 1].x, this.currentPath[i + 1].z);
        const ab = b.clone().sub(a);
        const l2 = ab.lengthSq();
        const t = l2 > 1e-6 ? Math.max(0, Math.min(1, p2.clone().sub(a).dot(ab) / l2)) : 0;
        const d = a.add(ab.multiplyScalar(t)).distanceTo(p2);
        if (d < bestD) { bestD = d; bestSeg = i; }
      }

      const fy = this.grid.floorY + 0.03;
      const tail = this.currentPath.slice(bestSeg + 1);
      const startPt = new THREE.Vector3(userPos.x, fy, userPos.z);
      // Avoid zero-length first segment if already right on next waypoint
      while (tail.length > 1 && Math.hypot(tail[0].x - startPt.x, tail[0].z - startPt.z) < 0.25) {
        tail.shift();
      }
      if (tail.length >= 1 && Math.abs(userPos.y - this.grid.floorY) <= 1.35 && !this.hasWorldLos(startPt, tail[0], 0.0)) {
        this.lastLiveReplanMs = nowMs;
        return this.computePath(new THREE.Vector3(userPos.x, this.grid.floorY, userPos.z), goalWorld, true);
      }
      if (tail.length >= 1 && Math.hypot(tail[tail.length - 1].x - startPt.x, tail[tail.length - 1].z - startPt.z) > 0.30) {
        const trimmed = [startPt, ...tail];
        const route = this.buildRoute(trimmed, this.navBackend);
        this.currentPath = trimmed;
        this.lastRoute = route;
        this.render3DPath(trimmed);
        return route;
      }
    }
    return null;
  }

  public getRemainingDistance(pos: THREE.Vector3): number {
    if (this.currentPath.length < 2) return 0;
    let bestSeg = 0, bestD = Infinity, bestProj = this.currentPath[0];
    const p2 = new THREE.Vector2(pos.x, pos.z);
    for (let i = 0; i < this.currentPath.length - 1; i++) {
      const a = new THREE.Vector2(this.currentPath[i].x, this.currentPath[i].z);
      const b = new THREE.Vector2(this.currentPath[i + 1].x, this.currentPath[i + 1].z);
      const ab = b.clone().sub(a);
      const l2 = ab.lengthSq();
      const t = l2 > 1e-6 ? Math.max(0, Math.min(1, p2.clone().sub(a).dot(ab) / l2)) : 0;
      const proj = a.clone().add(ab.multiplyScalar(t));
      const d = proj.distanceTo(p2);
      if (d < bestD) { bestD = d; bestSeg = i; bestProj = new THREE.Vector3(proj.x, this.currentPath[i].y, proj.y); }
    }
    let rem = bestProj.distanceTo(this.currentPath[bestSeg + 1]);
    for (let i = bestSeg + 1; i < this.currentPath.length - 1; i++) rem += this.currentPath[i].distanceTo(this.currentPath[i + 1]);
    return rem;
  }

  public getDistanceFromPath(pos: THREE.Vector3): number {
    if (this.currentPath.length < 2) return 0;
    let best = Infinity;
    const p2 = new THREE.Vector2(pos.x, pos.z);
    for (let i = 0; i < this.currentPath.length - 1; i++) {
      const a = new THREE.Vector2(this.currentPath[i].x, this.currentPath[i].z);
      const b = new THREE.Vector2(this.currentPath[i + 1].x, this.currentPath[i + 1].z);
      const ab = b.clone().sub(a);
      const l2 = ab.lengthSq();
      const t = l2 > 1e-6 ? Math.max(0, Math.min(1, p2.clone().sub(a).dot(ab) / l2)) : 0;
      best = Math.min(best, a.add(ab.multiplyScalar(t)).distanceTo(p2));
    }
    return best;
  }

  public getNextInstruction(pos: THREE.Vector3): TurnInstruction | null {
    if (!this.lastRoute || this.lastRoute.instructions.length === 0) return null;
    for (const inst of this.lastRoute.instructions) {
      if (inst.action === "arrive") continue;
      if (Math.hypot(pos.x - inst.waypoint.x, pos.z - inst.waypoint.z) > 0.75) return inst;
    }
    return this.lastRoute.instructions[this.lastRoute.instructions.length - 1];
  }
}