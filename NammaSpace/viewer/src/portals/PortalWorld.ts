import * as THREE from "three";
import type { TeleportPortal } from "./PortalStore";

interface PortalVisual {
  portal: TeleportPortal;
  group: THREE.Group;
  torus: THREE.Mesh;
  beacon: THREE.Mesh;
  labelBtn: HTMLButtonElement;
}

export class PortalWorld {
  private scene: THREE.Scene;
  private labelsLayer: HTMLElement;
  private root = new THREE.Group();
  private previewGroup = new THREE.Group();
  private visuals: PortalVisual[] = [];
  private onActivate: (portal: TeleportPortal) => void;
  private getTargetLabel: (targetSplatId: string) => string;

  // Scratch vectors (zero allocation in render loop)
  private proj = new THREE.Vector3();
  private raycaster = new THREE.Raycaster();

  // Shared geometries & materials
  private ringGeo = new THREE.RingGeometry(0.42, 0.56, 36);
  private discGeo = new THREE.CircleGeometry(0.40, 36);
  private torusGeo = new THREE.TorusGeometry(0.36, 0.026, 12, 36);
  private beaconGeo = new THREE.OctahedronGeometry(0.09, 0);

  private ringMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.9,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  private discMat = new THREE.MeshBasicMaterial({
    color: 0x0ea5e9,
    transparent: true,
    opacity: 0.24,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  private torusMat = new THREE.MeshBasicMaterial({
    color: 0xe2a857,
    transparent: true,
    opacity: 0.88,
  });
  private beaconMat = new THREE.MeshBasicMaterial({
    color: 0xfef08a,
    transparent: true,
    opacity: 0.95,
  });
  private previewMat = new THREE.MeshBasicMaterial({
    color: 0x34d399,
    transparent: true,
    opacity: 0.88,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  constructor(
    scene: THREE.Scene,
    labelsLayer: HTMLElement,
    onActivate: (portal: TeleportPortal) => void,
    getTargetLabel: (targetSplatId: string) => string,
  ) {
    this.scene = scene;
    this.labelsLayer = labelsLayer;
    this.onActivate = onActivate;
    this.getTargetLabel = getTargetLabel;

    this.ringGeo.rotateX(-Math.PI / 2);
    this.discGeo.rotateX(-Math.PI / 2);

    this.root.name = "NammaTeleportPortals";
    this.scene.add(this.root);

    this.buildPreviewMarker();
    this.previewGroup.visible = false;
    this.scene.add(this.previewGroup);
  }

  private buildPreviewMarker(): void {
    const ring = new THREE.Mesh(this.ringGeo, this.previewMat);
    ring.position.y = 0.03;
    const beacon = new THREE.Mesh(this.beaconGeo, this.previewMat);
    beacon.position.y = 0.52;
    this.previewGroup.add(ring, beacon);
  }

  public showPreview(pos: [number, number, number]): void {
    this.previewGroup.position.set(pos[0], pos[1], pos[2]);
    this.previewGroup.visible = true;
  }

  public hidePreview(): void {
    this.previewGroup.visible = false;
  }

  public setPortals(portals: ReadonlyArray<TeleportPortal>): void {
    this.clear();
    for (const portal of portals) {
      const group = new THREE.Group();
      group.position.set(portal.position[0], portal.position[1], portal.position[2]);
      group.userData = { portalId: portal.id };

      // 1. Base outer ring on floor
      const baseRing = new THREE.Mesh(this.ringGeo, this.ringMat);
      baseRing.position.y = 0.03;
      baseRing.userData = { portalId: portal.id };

      // 2. Inner glowing portal disc (offset +0.02 from ring to avoid Z-fighting)
      const innerDisc = new THREE.Mesh(this.discGeo, this.discMat);
      innerDisc.position.y = 0.05;
      innerDisc.userData = { portalId: portal.id };

      // 3. Elevated portal archway torus
      const torus = new THREE.Mesh(this.torusGeo, this.torusMat);
      torus.position.y = 0.62;
      torus.userData = { portalId: portal.id };

      // 4. Floating beacon core
      const beacon = new THREE.Mesh(this.beaconGeo, this.beaconMat);
      beacon.position.y = 0.62;
      beacon.userData = { portalId: portal.id };

      group.add(baseRing, innerDisc, torus, beacon);
      this.root.add(group);

      const labelBtn = document.createElement("button");
      labelBtn.type = "button";
      labelBtn.className = "teleport-pin";
      labelBtn.dataset.portalId = portal.id;
      const targetName = this.getTargetLabel(portal.targetSplatId);
      labelBtn.innerHTML = `<span class="teleport-pin-icon">⬡</span><span class="teleport-pin-name"></span><span class="teleport-pin-dest"></span>`;
      (labelBtn.querySelector(".teleport-pin-name") as HTMLElement).textContent = portal.name;
      (labelBtn.querySelector(".teleport-pin-dest") as HTMLElement).textContent = `→ ${targetName}`;
      labelBtn.setAttribute("aria-label", `Teleport via ${portal.name} to ${targetName}`);
      labelBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        this.onActivate(portal);
      });
      this.labelsLayer.appendChild(labelBtn);

      this.visuals.push({ portal, group, torus, beacon, labelBtn });
    }
  }

  public clear(): void {
    while (this.root.children.length > 0) {
      this.root.remove(this.root.children[0]);
    }
    this.labelsLayer.innerHTML = "";
    this.visuals = [];
  }

  public pickPortalMesh(ndc: THREE.Vector2, camera: THREE.Camera): TeleportPortal | null {
    if (this.visuals.length === 0) return null;
    this.raycaster.setFromCamera(ndc, camera);
    const hits = this.raycaster.intersectObjects(this.root.children, true);
    for (const hit of hits) {
      const pid = hit.object?.userData?.portalId as string | undefined;
      if (pid) {
        const found = this.visuals.find((v) => v.portal.id === pid);
        if (found) return found.portal;
      }
    }
    return null;
  }

  public tick(camera: THREE.Camera, width: number, height: number, nowMs: number): void {
    const t = nowMs * 0.0022;
    if (this.previewGroup.visible) {
      this.previewGroup.rotation.y = t * 0.8;
    }
    for (let i = 0; i < this.visuals.length; i++) {
      const v = this.visuals[i];
      v.torus.rotation.y = t * 0.65 + i;
      v.beacon.rotation.y = -t * 1.1;
      v.beacon.position.y = 0.62 + Math.sin(t * 1.6 + i) * 0.06;

      this.proj
        .set(v.portal.position[0], v.portal.position[1] + 1.12, v.portal.position[2])
        .project(camera);

      const inFront =
        this.proj.z >= -1 &&
        this.proj.z <= 1 &&
        Math.abs(this.proj.x) <= 1.08 &&
        Math.abs(this.proj.y) <= 1.08;

      if (!inFront) {
        v.labelBtn.style.display = "none";
      } else {
        v.labelBtn.style.display = "inline-flex";
        v.labelBtn.style.left = `${(this.proj.x * 0.5 + 0.5) * width}px`;
        v.labelBtn.style.top = `${(-this.proj.y * 0.5 + 0.5) * height}px`;
      }
    }
  }
}
