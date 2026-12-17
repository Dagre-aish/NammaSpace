import * as THREE from "three";

export type ArMode = "off" | "webxr" | "gyro" | "preview3d";

export class ArNavigator {
  private scene: THREE.Scene;
  private renderer: THREE.WebGLRenderer;
  private arRoot = new THREE.Group();
  private pathLayer = new THREE.Group();
  private mode: ArMode = "off";
  private headingOffsetRad = 0;
  private anchorPos = new THREE.Vector3();
  private xrSession: any = null;
  private videoEl: HTMLVideoElement | null = null;
  private mediaStream: MediaStream | null = null;
  private gyroHandler: ((e: DeviceOrientationEvent) => void) | null = null;
  private chevronMeshes: THREE.Mesh[] = [];
  private ribbonMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee, transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false,
  });
  private chevronGeo: THREE.BufferGeometry;

  constructor(scene: THREE.Scene, renderer: THREE.WebGLRenderer) {
    this.scene = scene;
    this.renderer = renderer;
    this.arRoot.visible = false;
    this.arRoot.add(this.pathLayer);
    this.scene.add(this.arRoot);

    // Sleek flat directional V-chevron shape pointing along +Z
    const shape = new THREE.Shape();
    shape.moveTo(0, 0.14);
    shape.lineTo(0.15, -0.05);
    shape.lineTo(0.09, -0.10);
    shape.lineTo(0, 0.03);
    shape.lineTo(-0.09, -0.10);
    shape.lineTo(-0.15, -0.05);
    shape.closePath();
    this.chevronGeo = new THREE.ShapeGeometry(shape);
    this.chevronGeo.rotateX(-Math.PI / 2); // Lies flat parallel to floor, pointing -Z -> flip to +Z
    this.chevronGeo.rotateY(Math.PI);
  }

  public getMode(): ArMode { return this.mode; }
  public isActive(): boolean { return this.mode !== "off"; }

  public async supportsWebXR(): Promise<boolean> {
    const xr = (navigator as any).xr;
    if (!xr || typeof xr.isSessionSupported !== "function") return false;
    try { return Boolean(await xr.isSessionSupported("immersive-ar")); } catch { return false; }
  }

  public setHeadingDeg(deg: number): void {
    this.headingOffsetRad = THREE.MathUtils.degToRad(deg);
    this.applyTransform();
  }

  public alignAtPoi(poiPos: THREE.Vector3, headingDeg = 0): void {
    this.anchorPos.copy(poiPos);
    this.headingOffsetRad = THREE.MathUtils.degToRad(headingDeg);
    this.applyTransform();
  }

  private applyTransform(): void {
    if (this.mode === "preview3d") {
      // Desktop 3D Preview sits 1:1 in venue world coordinates
      this.arRoot.position.set(0, 0, 0);
      this.arRoot.rotation.set(0, 0, 0);
      this.pathLayer.position.set(0, 0, 0);
    } else {
      // Mobile WebXR / Gyro shifts route so anchorPos sits at phone origin (0, 0, 0)
      this.arRoot.position.set(0, 0, 0);
      this.arRoot.rotation.set(0, this.headingOffsetRad, 0);
      this.pathLayer.position.set(-this.anchorPos.x, -this.anchorPos.y, -this.anchorPos.z);
    }
  }

  public updatePath(waypoints: THREE.Vector3[], floorY: number): void {
    this.chevronMeshes = [];
    while (this.pathLayer.children.length > 0) {
      const obj = this.pathLayer.children.pop() as THREE.Mesh;
      if (obj.geometry && obj.geometry !== this.chevronGeo) obj.geometry.dispose();
      if (obj.material && obj.material !== this.ribbonMat) (obj.material as THREE.Material).dispose();
    }
    if (waypoints.length < 2) return;

    // Ground-clamped smooth waypoints (never shoots vertically into couches/walls!)
    const flat = waypoints.map((p) => new THREE.Vector3(p.x, floorY + 0.04, p.z));
    const curve = new THREE.CatmullRomCurve3(flat, false, "centripetal", 0.5);
    const len = Math.max(0.25, curve.getLength());
    const segs = Math.max(20, Math.min(200, Math.round(len * 16)));
    const halfW = 0.09; // 18 cm ground-clamped carpet

    const positions: number[] = [];
    const indices: number[] = [];
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const p = curve.getPointAt(t);
      const tan = curve.getTangentAt(t);
      const side = new THREE.Vector3(-tan.z, 0, tan.x).normalize().multiplyScalar(halfW);
      positions.push(p.x - side.x, floorY + 0.04, p.z - side.z);
      positions.push(p.x + side.x, floorY + 0.04, p.z + side.z);
      if (i < segs) {
        const b = i * 2;
        indices.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
      }
    }
    const ribGeo = new THREE.BufferGeometry();
    ribGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    ribGeo.setIndex(indices);
    this.pathLayer.add(new THREE.Mesh(ribGeo, this.ribbonMat));

    // Flowing directional V-chevrons spaced every 0.65m along floor
    const count = Math.max(3, Math.floor(len / 0.65));
    for (let i = 1; i < count; i++) {
      const t = i / count;
      const p = curve.getPointAt(t);
      const tan = curve.getTangentAt(t);
      const mat = new THREE.MeshBasicMaterial({ color: 0xb7f36b, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false });
      const chev = new THREE.Mesh(this.chevronGeo, mat);
      chev.position.set(p.x, floorY + 0.08, p.z);
      chev.lookAt(p.x + tan.x, floorY + 0.08, p.z + tan.z);
      this.pathLayer.add(chev);
      this.chevronMeshes.push(chev);
    }

    // Glowing destination beacon ring
    const end = flat[flat.length - 1];
    const ringMat = new THREE.MeshBasicMaterial({ color: 0xb7f36b, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.24, 0.36, 32), ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(end.x, floorY + 0.06, end.z);
    this.pathLayer.add(ring);
    this.applyTransform();
  }

  public tick(nowMs: number): void {
    if (!this.isActive() || this.chevronMeshes.length === 0) return;
    const phase = (nowMs * 0.0045) % this.chevronMeshes.length;
    this.chevronMeshes.forEach((m, idx) => {
      const dist = Math.abs(((idx - phase + this.chevronMeshes.length) % this.chevronMeshes.length));
      const pulse = Math.max(0.28, 1.0 - Math.min(dist, this.chevronMeshes.length - dist) * 0.28);
      (m.material as THREE.MeshBasicMaterial).opacity = pulse;
      const s = 0.88 + pulse * 0.24;
      m.scale.set(s, s, s);
    });
  }

  public async start(waypoints: THREE.Vector3[], floorY: number, userPos: THREE.Vector3, onStatus: (msg: string) => void): Promise<ArMode> {
    this.anchorPos.set(userPos.x, floorY, userPos.z);
    this.arRoot.visible = true;

    if (await this.supportsWebXR()) {
      try {
        const xr = (navigator as any).xr;
        const session = await xr.requestSession("immersive-ar", {
          requiredFeatures: ["local-floor"],
          optionalFeatures: ["dom-overlay"],
          domOverlay: { root: document.body },
        });
        this.xrSession = session;
        (this.renderer.xr as any).enabled = true;
        await (this.renderer.xr as any).setSession(session);
        session.addEventListener("end", () => this.stop());
        this.mode = "webxr";
        this.updatePath(waypoints, floorY);
        onStatus("Live Android WebXR AR active (6-DoF ARCore)");
        return this.mode;
      } catch { /* fallback */ }
    }

    const isMobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
    if (isMobile && navigator.mediaDevices?.getUserMedia) {
      try {
        const doe = DeviceOrientationEvent as any;
        if (typeof doe?.requestPermission === "function") await doe.requestPermission();
        this.mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
        const vid = document.createElement("video");
        vid.srcObject = this.mediaStream;
        vid.playsInline = true; vid.muted = true;
        vid.style.cssText = "position:fixed;inset:0;width:100%;height:100%;object-fit:cover;z-index:-1;";
        document.body.prepend(vid);
        await vid.play();
        this.videoEl = vid;
        this.gyroHandler = (ev: DeviceOrientationEvent) => {
          if (typeof ev.alpha === "number") this.arRoot.rotation.y = THREE.MathUtils.degToRad(ev.alpha) + this.headingOffsetRad;
        };
        window.addEventListener("deviceorientation", this.gyroHandler);
        this.mode = "gyro";
        this.updatePath(waypoints, floorY);
        onStatus("Mobile Camera + Gyro AR active");
        return this.mode;
      } catch { /* fallback */ }
    }

    this.mode = "preview3d";
    this.updatePath(waypoints, floorY);
    onStatus("AR Wayfinding Preview active (pulsing floor chevrons + live HUD)");
    return this.mode;
  }

  public stop(): void {
    this.mode = "off";
    this.arRoot.visible = false;
    if (this.xrSession) { try { void this.xrSession.end(); } catch { /* ignore */ } this.xrSession = null; }
    (this.renderer.xr as any).enabled = false;
    if (this.gyroHandler) { window.removeEventListener("deviceorientation", this.gyroHandler); this.gyroHandler = null; }
    if (this.mediaStream) { this.mediaStream.getTracks().forEach((t) => t.stop()); this.mediaStream = null; }
    if (this.videoEl) { this.videoEl.remove(); this.videoEl = null; }
  }
}