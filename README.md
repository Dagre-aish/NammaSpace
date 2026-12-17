# NammaSpace

**Turn any smartphone walkthrough video into a photorealistic, navigable 3D Gaussian Splatting (3DGS) digital twin — with 3D collision physics, multi-story pathfinding, semantic POI discovery, teleport portals, and browser-native AR wayfinding.**

Built for the **IIT Bombay NAMMA Space Hackathon**, NammaSpace bridges the gap between pretty 3D captures and real spatial intelligence: no LiDAR rig, no Matterport hardware, and no native app install required.

---

## Key Capabilities

### 1. End-to-End 9-Stage Video-to-3DGS Pipeline (`NammaSpace/pipeline/`)
- **Motion-Adaptive HDR Keyframe Ingest (`smart_video_ingest.py`, `smart_extract.py`):** Probes HDR transfer curves, handles smartphone rotation metadata (`--no-autorotate` / `--rotate`), and selects crisp frames using optical flow + Sobel/Laplacian sharpness.
- **Privacy & Dynamic-Person Masking (`clean_people_and_privacy.py`):** Generates ignore masks for moving people via YOLO11m-seg / SAM 2.1 and optional face blurring so bystanders are never baked into the 3D scene.
- **CUDA SfM, Sanitization & Pose Hygiene (`run_namma.py`, `sanitize_sparse.py`, `pose_hygiene.py`, `check_sfm_visual.py`):** Runs COLMAP CUDA (with global mapper fallback), strips outlier/rolled/teleporting camera poses, and outputs top-down trajectory diagnostics.
- **PINHOLE Undistortion & Plane Seeding (`seed_floor_ceiling.py`, `prep_lichtfeld_dataset.py`):** Seeds sparse floor and ceiling anchor points to eliminate holes and fog on textureless indoor surfaces.
- **Dual-Engine 3DGS Training (`--trainer auto | lichtfeld | brush`):** Supports **LichtFeld-Studio** (CUDA MCMC + Mip-Splatting + PPISP) and **Brush** (cross-GPU WebGPU/Burn MCMC fallback for 6 GB laptop GPUs).
- **Anti-Floater Scrubbing & Metric Leveling (`clean_splats.py`, `scrub_indoor_floaters.py`, `compute_defaults.py`):** Prunes needle spikes, translucent sheets, and camera-corridor ghosts, then gravity-levels and metric-scales the scene.
- **SOG v2 Compression, Voxel Collision & NavGrid (`rebuild_clean_mesh.py`, `build_navgrid.py`, `optimize_venue_runtime.py`):** Produces compressed `scene.sog` / `scene.mobile.sog` splats, a watertight `scene.collision.glb` mesh, and a camera-carved `nav_grid.json` / `navgrid.json`.
- **Multi-View 3D POI Tagging & AR QR Cards (`auto_detect_pois.py`, `auto_detect_pois_extra.py`, `generate_ar_qr_cards.py`):** Combines YOLO11m, open-vocabulary YOLO-World, and RapidOCR signage recognition with 9-ray mesh casting to auto-tag landmarks and generate printable QR entry anchors.
- **Volumetric Spatial Studio (`studio_server.py`):** Local mission-control dashboard (`http://127.0.0.1:8765`) with live NVIDIA GPU telemetry, point-cloud preview, workflow presets, and QA auditing (`audit_venues.py`).

### 2. Interactive WebGL2 / WebXR Spatial Viewer (`NammaSpace/viewer/`)
Built with **Vite + TypeScript + Three.js + `@sparkjsdev/spark` + `three-mesh-bvh` + `@recast-navigation/core`**:
- **Photoreal 3DGS Streaming (`src/main.ts`):** Streams `.rad`, `scene.sog`, `scene.mobile.sog`, `.ply`, `.splat`, and `.spz` files with adaptive desktop/mobile LOD budgets.
- **Anime Ocean Wave 3DGS Reveal (`src/nammaSplatWave.ts`):** Custom SparkJS Dyno GPU shader modifier that materializes the architectural splat scene through a sweeping trochoidal ocean wave reveal.
- **Physics & Navigation (`src/physics/CollisionWorld.ts`, `src/navigation/NavEngine.ts`, `src/navigation/RecastNavEngine.ts`):**
  - **Walk Mode** with BVH capsule wall-sliding & floor clamping, **Free Fly** (`WASD` + `Q/E`), **Auto-Walk** along smooth `CatmullRomCurve3` routes, and **Zen Mode**.
  - **Dual-Backend Routing:** 3D **Recast / DetourTileCache** NavMesh generated in-browser from `scene.collision.glb` (supporting multi-story slopes/stairs and dynamic obstacle carving) with centerline-weighted **2D A\*** grid fallback and turn-by-turn directions.
- **Multi-Room Teleport Portals (`src/portals/PortalStore.ts`, `src/portals/PortalWorld.ts`):** Place 3D portal archways inside a venue to teleport seamlessly between scenes or locally uploaded splat rooms, complete with return-pose history.
- **Zero-Hardware Mobile AR Wayfinding (`src/ar/ArNavigator.ts`, `public/ar.html`):** Supports **WebXR (`immersive-ar`)**, **Mobile Camera + DeviceOrientation Gyroscope fallback**, and **Desktop 3D AR Preview**, plus QR code deep links.
- **In-Browser Authoring & GIS Exports (`src/tools/PoiAndMinimap.ts`, `src/tools/CalibrationAndExports.ts`, `src/cloud/SupabasePoiSync.ts`):**
  - 9-ray median BVH surface picker for POI tagging.
  - Honest two-edge **A4 Metric Calibrator** (`297 mm` calibration + `210 mm` independent residual error check).
  - Interactive NavGrid brush and one-click export to **GeoJSON**, **Apple IMDF**, and **OGC IndoorGML**.
  - Optional collaborative POI sync via Supabase.

---

## Repository Structure

```text
.
├── .env.example                        # Optional Supabase & asset CDN environment variables
├── .gitignore
├── package.json                        # Root npm workspace scripts (dev, build, preview, lint)
├── package-lock.json
└── NammaSpace/
    ├── requirements.txt                # Python dependencies for pipeline & studio server
    ├── pipeline/
    │   ├── run_namma.py                # 9-stage reconstruction & optimization orchestrator
    │   ├── studio_server.py            # Local Spatial Studio web UI & job runner (port 8765)
    │   └── scripts/                    # Ingest, privacy masking, SfM hygiene, cleaning, POI, QR, QA
    └── viewer/
        ├── index.html
        ├── package.json
        ├── vite.config.ts
        ├── public/
        │   ├── ar.html                 # Dedicated AR wayfinding entry
        │   ├── auditorium-wave-ui.*    # Auditorium wave reveal & HUD overlays
        │   ├── pitch-wave-ui.*         # Pitch/demo wave UI overlays
        │   └── venues/                 # Ready-to-run venues (iitb_auditorium, iitb_floor)
        └── src/
            ├── main.ts                 # Core Three.js + SparkJS viewer & HUD controller
            ├── nammaSplatWave.ts       # SparkJS Dyno GPU wave materialization modifier
            ├── ar/ArNavigator.ts       # WebXR + Gyroscope AR navigator
            ├── cloud/SupabasePoiSync.ts
            ├── navigation/             # Recast 3D NavMesh + 2D A* NavEngine
            ├── physics/CollisionWorld.ts
            ├── portals/                # Teleport portals & multi-room entry history
            └── tools/                  # POI picker, minimap, A4 calibrator, GeoJSON/IMDF/IndoorGML
```

---

## Quick Start

### 1. Run the 3D Spatial Viewer
**Prerequisites:** Node.js 18+

From the repository root:

```bash
npm install
npm run dev
```

Or directly inside `NammaSpace/viewer`:

```bash
cd NammaSpace/viewer
npm install
npm run dev
```

Open `http://localhost:3000/` in your browser (or `http://localhost:3000/?venue=iitb_auditorium` / `http://localhost:3000/?venue=iitb_floor`).

Other workspace scripts from the root:
- `npm run build` — Type-check and build the production viewer bundle into `NammaSpace/viewer/dist`
- `npm run preview` — Preview the built bundle locally
- `npm run lint` — Run TypeScript type checking (`tsc --noEmit`)

### 2. Optional Environment Variables
Copy `.env.example` to `.env` if using cloud POI sync or remote CDN venue hosting:

```env
VITE_SUPABASE_URL=
VITE_SUPABASE_ANON_KEY=
VITE_ASSET_BASE_URL=
```

### 3. Run the Reconstruction Pipeline & Studio Server (Optional, GPU)
**Prerequisites:** Python 3.11+ (tested on 3.13 with CUDA PyTorch), FFmpeg, COLMAP (CUDA), Brush or LichtFeld-Studio, and `splat-transform`.

```bash
cd NammaSpace
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start the **Volumetric Spatial Studio** dashboard:

```bash
python pipeline/studio_server.py
# Open http://127.0.0.1:8765
```

Or run the CLI pipeline on a new walkthrough video:

```bash
python pipeline/scripts/smart_video_ingest.py "<video.mp4>" "pipeline/work/<room>/images" --target 600 --max-width 1920 --no-autorotate
python pipeline/run_namma.py --room <room> --profile fast --trainer auto --people-mode skip --max-res 1600 --max-splats 1400000 --steps 22000 --all-frames --auto-fallback --seed-planes --skip-viewer
python pipeline/scripts/optimize_venue_runtime.py --room <room> --target-faces 58000 --fast-tier
```

---

## Included Demo Venues

- **`iitb_auditorium`** (`IITB Auditorium`) — Photoreal 3DGS venue with `scene.sog`, `scene.mobile.sog`, `scene.collision.glb`, `nav_grid.json`, `autowalk_target.json`, and `pois.json`.
- **`iitb_floor`** (`IITB White Floor`) — Multi-corridor floor venue with `scene.sog`, `scene.mobile.sog`, `navgrid.json`, `ar_navgrid.json`, `ar_route.json`, and `pois.json`.

---

## Open Standards & Formats Supported
- **3DGS Formats:** `.sog` (SOG v2), `.rad`, `.ply`, `.splat`, `.spz`
- **Collision & Navigation:** `.glb` (BVH + Recast/DetourTileCache NavMesh), `nav_grid.json`
- **GIS Exports:** GeoJSON, Apple IMDF, OGC IndoorGML
