import * as THREE from "three";
import { init, NavMesh, NavMeshQuery, TileCache } from "@recast-navigation/core";
import type { Obstacle } from "@recast-navigation/core";
import { threeToTileCache } from "@recast-navigation/three";

let recastInitPromise: Promise<void> | null = null;
function ensureRecastInit(): Promise<void> {
  if (!recastInitPromise) recastInitPromise = init();
  return recastInitPromise;
}

export class RecastNavEngine {
  private navMesh: NavMesh | null = null;
  private tileCache: TileCache | null = null;
  private query: NavMeshQuery | null = null;
  private obstacles: Obstacle[] = [];
  private ready = false;

  public isReady(): boolean {
    return this.ready && this.navMesh !== null && this.query !== null;
  }

  public dispose(): void {
    this.ready = false;
    this.obstacles = [];
    if (this.query) { try { this.query.destroy(); } catch { /* ignore */ } this.query = null; }
    if (this.tileCache) { try { this.tileCache.destroy(); } catch { /* ignore */ } this.tileCache = null; }
    if (this.navMesh) { try { this.navMesh.destroy(); } catch { /* ignore */ } this.navMesh = null; }
  }

  public async buildFromMesh(colliderMesh: THREE.Mesh | null, floorY: number): Promise<boolean> {
    this.dispose();
    if (!colliderMesh || !colliderMesh.geometry) return false;
    try {
      await ensureRecastInit();
      const result = threeToTileCache([colliderMesh], {
        cs: 0.08,
        ch: 0.08,
        walkableSlopeAngle: 48,
        walkableHeight: 18,
        walkableClimb: 4,
        walkableRadius: 3,
        maxSimplificationError: 1.2,
        maxVertsPerPoly: 6,
        tileSize: 32,
        expectedLayersPerTile: 8,
        maxObstacles: 64,
      });
      if (!result.success || !result.navMesh || !result.tileCache) return false;

      this.navMesh = result.navMesh;
      this.tileCache = result.tileCache;
      this.query = new NavMeshQuery(this.navMesh);

      const probe = this.query.findClosestPoint(
        { x: 0, y: floorY + 0.1, z: 0 },
        { halfExtents: { x: 40, y: 24, z: 40 } },
      );
      if (!probe.success) {
        this.dispose();
        return false;
      }
      this.ready = true;
      console.info("[Recast3D] DetourTileCache 3D NavMesh active (32cm N-story stair climb, 8 layers, live obstacle carving).");
      return true;
    } catch (err) {
      console.warn("[Recast3D] Fallback to 2D A*:", err);
      this.dispose();
      return false;
    }
  }

  private pumpUpdates(): void {
    if (!this.tileCache || !this.navMesh) return;
    for (let i = 0; i < 24; i++) {
      if (this.tileCache.update(this.navMesh).upToDate) break;
    }
  }

  public addCylinderObstacle(center: THREE.Vector3, radius = 0.45, height = 2.0): boolean {
    if (!this.isReady() || !this.tileCache) return false;
    const res = this.tileCache.addCylinderObstacle({ x: center.x, y: center.y, z: center.z }, radius, height);
    if (res.success && res.obstacle) {
      this.obstacles.push(res.obstacle);
      this.pumpUpdates();
      return true;
    }
    return false;
  }

  public clearObstacles(): void {
    if (!this.tileCache || this.obstacles.length === 0) {
      this.obstacles = [];
      return;
    }
    for (const obs of this.obstacles) {
      try { this.tileCache.removeObstacle(obs); } catch { /* ignore */ }
    }
    this.obstacles = [];
    this.pumpUpdates();
  }

  public computePath(start: THREE.Vector3, goal: THREE.Vector3, floorY: number): THREE.Vector3[] | null {
    if (!this.isReady() || !this.query) return null;
    const halfExtents = { x: 1.8, y: 2.5, z: 1.8 };
    const sSnap = this.query.findClosestPoint({ x: start.x, y: start.y, z: start.z }, { halfExtents });
    const gSnap = this.query.findClosestPoint({ x: goal.x, y: goal.y, z: goal.z }, { halfExtents });
    if (!sSnap.success || !gSnap.success) return null;

    const res = this.query.computePath(sSnap.point, gSnap.point, { halfExtents });
    if (!res.success || !res.path || res.path.length < 2) return null;

    const last = res.path[res.path.length - 1];
    if (Math.hypot(last.x - gSnap.point.x, last.z - gSnap.point.z) > 1.25 || Math.abs(last.y - gSnap.point.y) > 1.35) return null;
    return res.path.map((pt) => new THREE.Vector3(pt.x, pt.y, pt.z));
  }
}