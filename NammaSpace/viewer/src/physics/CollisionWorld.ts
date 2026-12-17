import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { MeshBVH } from "three-mesh-bvh";

export interface MedianPickResult {
  point: THREE.Vector3;
  spreadMm: number;
  hits: number;
}

export class CollisionWorld {
  private scene: THREE.Scene;
  private loader = new GLTFLoader();
  private colliderMesh: THREE.Mesh | null = null;
  private bvh: MeshBVH | null = null;
  private bounds = new THREE.Box3(new THREE.Vector3(-8, 0, -8), new THREE.Vector3(8, 4, 8));
  private tempBox = new THREE.Box3();
  private tempSeg = new THREE.Line3();
  private triPt = new THREE.Vector3();
  private capPt = new THREE.Vector3();
  private delta = new THREE.Vector3();
  private triNormal = new THREE.Vector3();

  constructor(scene: THREE.Scene) { this.scene = scene; }
  public getColliderMesh(): THREE.Mesh | null { return this.colliderMesh; }
  public hasCollider(): boolean { return this.bvh !== null && this.colliderMesh !== null; }
  public getBounds(): THREE.Box3 { return this.bounds.clone(); }
  public setMeshVisible(visible: boolean): void { if (this.colliderMesh) this.colliderMesh.visible = visible; }

  public dispose(): void {
    if (this.colliderMesh) {
      this.scene.remove(this.colliderMesh);
      this.colliderMesh.geometry.dispose();
      (this.colliderMesh.material as THREE.Material).dispose();
      this.colliderMesh = null;
    }
    this.bvh = null;
  }

  public async loadGlb(url: string): Promise<boolean> {
    this.dispose();
    try {
      const gltf = await this.loader.loadAsync(url);
      gltf.scene.updateMatrixWorld(true);
      const geos: THREE.BufferGeometry[] = [];
      gltf.scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh && mesh.geometry) {
          const clone = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
          clone.applyMatrix4(mesh.matrixWorld);
          const pos = clone.getAttribute("position");
          if (pos && pos.count >= 3) {
            const clean = new THREE.BufferGeometry();
            clean.setAttribute("position", pos.clone());
            geos.push(clean);
          }
          clone.dispose();
        }
      });
      if (geos.length === 0) return false;
      const merged = mergeGeometries(geos, false);
      geos.forEach((g) => g.dispose());
      if (!merged) return false;
      merged.computeBoundingBox();
      if (merged.boundingBox) this.bounds.copy(merged.boundingBox);

      this.bvh = new MeshBVH(merged);
      (merged as any).boundsTree = this.bvh;
      const mat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.16 });
      this.colliderMesh = new THREE.Mesh(merged, mat);
      this.colliderMesh.visible = false;
      this.scene.add(this.colliderMesh);
      return true;
    } catch { return false; }
  }

  public resolveCapsule(feetPos: THREE.Vector3, radius = 0.24, height = 1.65, horizontalOnly = true): boolean {
    if (!this.bvh) return false;
    let hitAny = false;
    const segBottomY = feetPos.y + radius + 0.32;
    const segTopY = feetPos.y + Math.max(height - radius - 0.10, radius + 0.30);

    for (let iter = 0; iter < 5; iter++) {
      let iterHit = false;
      this.tempSeg.start.set(feetPos.x, segBottomY, feetPos.z);
      this.tempSeg.end.set(feetPos.x, segTopY, feetPos.z);
      this.tempBox.makeEmpty().expandByPoint(this.tempSeg.start).expandByPoint(this.tempSeg.end).expandByScalar(radius);

      this.bvh.shapecast({
        intersectsBounds: (box) => box.intersectsBox(this.tempBox),
        intersectsTriangle: (tri: any) => {
          if (horizontalOnly && typeof tri.getNormal === 'function') {
            tri.getNormal(this.triNormal);
            if (Math.abs(this.triNormal.y) > 0.65) return false;
          }
          const dist = tri.closestPointToSegment(this.tempSeg, this.triPt, this.capPt);
          if (dist < radius) {
            const depth = radius - dist;
            this.delta.subVectors(this.capPt, this.triPt);
            if (horizontalOnly) this.delta.y = 0;
            const len = this.delta.length();
            if (len > 1e-5) {
              this.delta.multiplyScalar(depth / len);
              feetPos.add(this.delta);
              this.tempSeg.start.add(this.delta);
              this.tempSeg.end.add(this.delta);
              this.tempBox.translate(this.delta);
              hitAny = true; iterHit = true;
            }
          }
          return false;
        },
      });
      if (!iterHit) break;
    }
    return hitAny;
  }

  private readonly walkRay = new THREE.Raycaster();
  private readonly downDir = new THREE.Vector3(0, -1, 0);
  private readonly rayOrigin = new THREE.Vector3();

  /** Probe walkable floor/stair height under feet (5-point foot kernel, supports N-story stairs without snagging on tables) */
  private sampleWalkFloorY(x: number, currentY: number, z: number, floorY: number): number {
    if (!this.colliderMesh) return floorY;
    const maxStepUp = 0.45;
    const maxStepDown = 0.65;
    const offsets: [number, number][] = [[0, 0], [0.13, 0], [-0.13, 0], [0, 0.13], [0, -0.13]];
    const nearHits: number[] = [];
    const fallHits: number[] = [];

    this.walkRay.near = 0.02;
    this.walkRay.far = 3.2;
    for (const [ox, oz] of offsets) {
      this.rayOrigin.set(x + ox, currentY + 0.58, z + oz);
      this.walkRay.set(this.rayOrigin, this.downDir);
      const hits = this.walkRay.intersectObject(this.colliderMesh, false);
      for (const h of hits) {
        if (h.face && Math.abs(h.face.normal.y) < 0.50) continue;
        const hy = h.point.y;
        if (hy > currentY + maxStepUp) continue;
        if (hy >= currentY - maxStepDown) {
          nearHits.push(hy);
        } else {
          fallHits.push(hy);
        }
        break;
      }
    }

    if (nearHits.length > 0) {
      nearHits.sort((a, b) => a - b);
      const targetY = nearHits[Math.floor(nearHits.length * 0.5)];
      const diff = targetY - currentY;
      return Math.abs(diff) < 0.01 ? targetY : currentY + diff * 0.65;
    }
    if (fallHits.length > 0) {
      fallHits.sort((a, b) => b - a);
      return Math.max(fallHits[0], currentY - 0.15);
    }
    return Math.abs(currentY - floorY) < 0.35 ? floorY : currentY;
  }

  /** Sub-stepped walk movement (max 0.125m per step) + N-story stair climbing & floor tracking */
  public moveWalkSubstepped(feetPos: THREE.Vector3, moveVec: THREE.Vector3, floorY: number, radius = 0.24, height = 1.65): void {
    const dist = Math.hypot(moveVec.x, moveVec.z);
    const steps = Math.max(1, Math.ceil(dist / 0.125));
    const stepX = moveVec.x / steps, stepZ = moveVec.z / steps;
    for (let i = 0; i < steps; i++) {
      feetPos.x += stepX;
      feetPos.z += stepZ;
      this.resolveCapsule(feetPos, radius, height, true);
      feetPos.y = this.sampleWalkFloorY(feetPos.x, feetPos.y, feetPos.z, floorY);
    }
  }

  /** 3x3 jittered 9-ray median BVH surface sampler (Master Plan Sec 5 & F5) */
  public pickMedianPoint(ndc: THREE.Vector2, camera: THREE.Camera, floorY = 0): MedianPickResult | null {
    const ray = new THREE.Raycaster();
    const offsets = [-0.008, 0, 0.008];
    const pts: THREE.Vector3[] = [];
    if (this.colliderMesh) {
      for (const ox of offsets) {
        for (const oy of offsets) {
          ray.setFromCamera(new THREE.Vector2(ndc.x + ox, ndc.y + oy), camera);
          const hits = ray.intersectObject(this.colliderMesh, false);
          if (hits.length > 0) pts.push(hits[0].point.clone());
        }
      }
    }
    if (pts.length === 0) {
      ray.setFromCamera(ndc, camera);
      const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -floorY);
      const out = new THREE.Vector3();
      if (ray.ray.intersectPlane(plane, out)) return { point: out, spreadMm: 0, hits: 1 };
      return null;
    }
    const med = (arr: number[]) => {
      const s = [...arr].sort((a, b) => a - b);
      const m = s.length >> 1;
      return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
    };
    const point = new THREE.Vector3(med(pts.map((p) => p.x)), med(pts.map((p) => p.y)), med(pts.map((p) => p.z)));
    const dists = pts.map((p) => p.distanceTo(point) * 1000);
    return { point, spreadMm: +med(dists).toFixed(1), hits: pts.length };
  }
}