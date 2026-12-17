import json
import math
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
VENUES = ROOT / "viewer" / "public" / "venues"
SCRIPTS = ROOT / "pipeline" / "scripts"
RAW_VIDEOS = ROOT / "pipeline" / "raw_videos"
RAW_VIDEOS.mkdir(parents=True, exist_ok=True)

JOB_LOCK = threading.Lock()
JOB_STATE = {
    "running": False,
    "title": "STANDBY",
    "stage": 0,
    "stage_label": "Engine ready — select a spatial workflow.",
    "logs": [],
    "rc": None,
    "started_at": 0.0,
}

GPU_CACHE = {"ts": 0.0, "data": {"name": "RTX 4090", "util": 0, "vram_used": 0.0, "vram_total": 24.0, "temp": 0}}
CLOUD_CACHE: dict[str, dict] = {}
STAGE_RE = re.compile(r"\[(\d)[a-z+]?/9\]\s*(.+?)(?:\s*=+)?$")


def read_gpu_stats():
    now = time.time()
    if now - GPU_CACHE["ts"] < 2.0:
        return GPU_CACHE["data"]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=2.0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        GPU_CACHE["data"] = {
            "name": parts[0].replace("NVIDIA GeForce ", ""),
            "util": int(float(parts[1])),
            "vram_used": round(float(parts[2]) / 1024.0, 1),
            "vram_total": round(float(parts[3]) / 1024.0, 1),
            "temp": int(float(parts[4])),
        }
    except Exception:
        pass
    GPU_CACHE["ts"] = now
    return GPU_CACHE["data"]


def list_venues_data():
    rows = []
    if VENUES.exists():
        for d in sorted(VENUES.iterdir()):
            if not d.is_dir() or not (d / "scene.sog").exists():
                continue
            sog = round((d / "scene.sog").stat().st_size / 1e6, 1)
            fast = round((d / "scene.fast.sog").stat().st_size / 1e6, 1) if (d / "scene.fast.sog").exists() else 0
            glb = round((d / "scene.collision.glb").stat().st_size / 1e6, 2) if (d / "scene.collision.glb").exists() else 0
            pois, walk_pct, water_cnt = 0, 0.0, 0
            if (d / "venue.json").exists():
                try:
                    vj = json.loads((d / "venue.json").read_text(encoding="utf-8-sig"))
                    water_cnt = len(vj.get("water_zones") or [])
                except Exception:
                    pass
            if (d / "pois.json").exists():
                try:
                    pd = json.loads((d / "pois.json").read_text(encoding="utf-8-sig"))
                    pois = len(pd) if isinstance(pd, list) else len(pd.get("pois", []))
                except Exception:
                    pass
            if (d / "nav_grid.json").exists():
                try:
                    ng = json.loads((d / "nav_grid.json").read_text(encoding="utf-8-sig"))
                    cells = ng.get("cells") or []
                    walk_pct = round(100.0 * sum(1 for c in cells if c == 0) / max(len(cells), 1), 1)
                except Exception:
                    pass
            rows.append({
                "id": d.name, "sog_mb": sog, "fast_mb": fast, "glb_mb": glb,
                "pois": pois, "walk_pct": walk_pct, "water_cnt": water_cnt,
            })
    return rows


def load_preview_cloud(room_id: str | None = None):
    """Samples 18,000 real 3D surface vertices from a deployed scene.collision.glb for the live WebGL2 FPP flythrough."""
    target_dir = None
    if room_id and (VENUES / room_id / "scene.collision.glb").exists():
        target_dir = VENUES / room_id
    else:
        for pref in ("zipnerf_london", "dl3dv_garden_pond", "zipnerf_alameda", "eyeful_apartment_4k_ultra"):
            if (VENUES / pref / "scene.collision.glb").exists():
                target_dir = VENUES / pref
                break
        if target_dir is None and VENUES.exists():
            for d in sorted(VENUES.iterdir()):
                if (d / "scene.collision.glb").exists():
                    target_dir = d
                    break

    cache_key = target_dir.name if target_dir else "_synthetic"
    if cache_key in CLOUD_CACHE:
        return CLOUD_CACHE[cache_key]

    pts_flat = []
    venue_label = cache_key.replace("_", " ").upper()
    if target_dir is not None:
        try:
            import numpy as np
            import trimesh
            mesh = trimesh.load(str(target_dir / "scene.collision.glb"), force="mesh")
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            pts, _ = trimesh.sample.sample_surface(mesh, 18000)
            pts = np.asarray(pts, dtype=np.float32)
            lo = np.percentile(pts, 2, axis=0)
            hi = np.percentile(pts, 98, axis=0)
            ctr = 0.5 * (lo + hi)
            span = max(float(np.max(hi - lo)), 1e-3)
            pts = (pts - ctr) * (10.5 / span)
            pts_flat = [round(float(v), 3) for v in pts.ravel()]
        except Exception:
            pts_flat = []

    # Procedural architectural pavilion fallback if no GLB is present yet
    if not pts_flat:
        import random
        rng = random.Random(2026)
        venue_label = "NAMMASPACE PAVILION"
        for _ in range(14000):
            r = rng.random()
            if r < 0.35:  # floor + ceiling planes
                x, z = rng.uniform(-5.2, 5.2), rng.uniform(-4.2, 4.2)
                y = -1.6 if rng.random() < 0.55 else 1.8
            elif r < 0.72:  # walls & colonnade
                side = rng.randint(0, 3)
                y = rng.uniform(-1.6, 1.8)
                if side == 0: x, z = -5.2, rng.uniform(-4.2, 4.2)
                elif side == 1: x, z = 5.2, rng.uniform(-4.2, 4.2)
                elif side == 2: x, z = rng.uniform(-5.2, 5.2), -4.2
                else: x, z = rng.uniform(-5.2, 5.2), 4.2
            else:  # sculptural staircase + atrium arch
                t = rng.random()
                x = -2.2 + t * 4.4 + rng.uniform(-0.35, 0.35)
                y = -1.6 + t * 3.2 + rng.uniform(-0.08, 0.08)
                z = -1.5 + math.sin(t * math.pi) * 2.4 + rng.uniform(-0.4, 0.4)
            pts_flat.extend([round(x, 3), round(y, 3), round(z, 3)])

    res = {"venue": venue_label, "count": len(pts_flat) // 3, "points": pts_flat}
    CLOUD_CACHE[cache_key] = res
    return res


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NammaSpace — Volumetric Spatial Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Syne:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #07060a;
    --glass: rgba(19, 16, 25, 0.70);
    --glass-strong: rgba(24, 20, 32, 0.86);
    --line: rgba(247, 232, 212, 0.13);
    --line-hi: rgba(255, 179, 71, 0.45);
    --amber: #ffb347;
    --coral: #ff4d6d;
    --orchid: #9b5de5;
    --champagne: #f8f1e5;
    --stone: #9d94a8;
    --sage: #6ee7b7;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100vh; background: var(--bg); color: var(--champagne);
    font-family: "Plus Jakarta Sans", system-ui, sans-serif; overflow-x: hidden;
  }

  /* Fullscreen WebGL2 3D Color-Wave Model Canvas */
  #glCanvas { position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: 0; display: block; }
  .film-grain {
    position: fixed; inset: 0; z-index: 1; pointer-events: none; opacity: 0.045;
    background-image: radial-gradient(rgba(255,241,214,0.6) 0.6px, transparent 0.6px);
    background-size: 3px 3px;
  }
  .vignette {
    position: fixed; inset: 0; z-index: 1; pointer-events: none;
    background: radial-gradient(ellipse at 50% 45%, transparent 38%, rgba(7,6,10,0.88) 100%);
  }

  /* ============ CINEMATIC INTRO & FPP FLYTHROUGH STAGE ============ */
  #introStage {
    position: fixed; inset: 0; z-index: 60; pointer-events: auto;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    transition: opacity 0.9s cubic-bezier(.22,1,.36,1);
  }
  #introStage.done { pointer-events: none; opacity: 0; }

  .gate-card {
    text-align: center; max-width: 680px; padding: 34px 36px; border-radius: 28px;
    background: rgba(12, 10, 17, 0.56); border: 1px solid rgba(255, 179, 71, 0.25);
    backdrop-filter: blur(22px); box-shadow: 0 32px 90px rgba(0,0,0,0.65);
    transition: opacity 0.65s ease, transform 0.65s cubic-bezier(.22,1,.36,1);
  }
  .gate-card.away { opacity: 0; transform: scale(0.94) translateY(-18px); pointer-events: none; }
  .eyebrow {
    font-family: "IBM Plex Mono", monospace; font-size: 11px; letter-spacing: 0.28em;
    color: var(--amber); text-transform: uppercase; margin-bottom: 14px;
  }
  .hero-title {
    font-family: "Syne", sans-serif; font-size: clamp(38px, 6vw, 66px); font-weight: 800;
    letter-spacing: -0.02em; line-height: 0.96; margin: 0;
    background: linear-gradient(105deg, #fff7ea 15%, var(--amber) 50%, var(--coral) 82%, var(--orchid) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .hero-italic {
    font-family: "Instrument Serif", serif; font-style: italic; font-weight: 400;
    font-size: clamp(22px, 3vw, 32px); color: rgba(248, 241, 229, 0.88); margin: 10px 0 20px;
  }
  .hero-desc { font-size: 13.5px; line-height: 1.6; color: var(--stone); max-width: 500px; margin: 0 auto 28px; }
  .gate-btns { display: flex; justify-content: center; gap: 12px; flex-wrap: wrap; }

  .btn-solar {
    font-family: "Plus Jakarta Sans", sans-serif; font-size: 13px; font-weight: 700; letter-spacing: 0.04em;
    padding: 14px 28px; border-radius: 999px; border: 0; cursor: pointer; color: #120c08;
    background: linear-gradient(115deg, #ffe0a3, var(--amber) 45%, var(--coral));
    box-shadow: 0 12px 38px rgba(255, 122, 89, 0.38); transition: transform 0.2s, box-shadow 0.2s;
  }
  .btn-solar:hover { transform: translateY(-2px) scale(1.02); box-shadow: 0 18px 46px rgba(255, 179, 71, 0.52); }
  .btn-subtle {
    font-family: "Plus Jakarta Sans", sans-serif; font-size: 13px; font-weight: 600;
    padding: 14px 22px; border-radius: 999px; border: 1px solid var(--line);
    background: rgba(255,255,255,0.04); color: var(--champagne); cursor: pointer; transition: 0.2s;
  }
  .btn-subtle:hover { border-color: var(--amber); background: rgba(255,179,71,0.08); }

  /* FPP Flight Bottom HUD Bar (visible only during the 8s FPP flythrough) */
  #flightBar {
    position: fixed; bottom: 28px; left: 50%; transform: translateX(-50%) translateY(20px); z-index: 75;
    display: flex; align-items: center; gap: 18px; padding: 12px 22px; border-radius: 999px;
    background: rgba(14, 11, 20, 0.78); border: 1px solid rgba(255,179,71,0.28); backdrop-filter: blur(18px);
    opacity: 0; pointer-events: none; transition: all 0.5s ease;
  }
  #flightBar.active { opacity: 1; transform: translateX(-50%) translateY(0); pointer-events: auto; }
  .flight-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--coral);
    box-shadow: 0 0 12px var(--coral); animation: beat 1.2s infinite; }
  @keyframes beat { 0%,100%{transform:scale(1)} 50%{transform:scale(1.45)} }
  .flight-txt { font-family: "IBM Plex Mono", monospace; font-size: 11px; letter-spacing: 0.12em; color: var(--champagne); }
  .flight-track { width: 150px; height: 4px; border-radius: 99px; background: rgba(255,255,255,0.12); overflow: hidden; }
  .flight-prog { height: 100%; width: 0%; background: linear-gradient(90deg, var(--amber), var(--coral), var(--orchid)); }
  .flight-skip { background: none; border: 0; color: var(--amber); font-family: "IBM Plex Mono", monospace;
    font-size: 11px; cursor: pointer; text-transform: uppercase; letter-spacing: 0.1em; }

  /* SVG Leader Lines + Floating 3D-Anchored Callouts That FLIP-Morph Into Dashboard Slots! */
  #leaderSvg { position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: 68; pointer-events: none; transition: opacity 0.45s ease; }
  .fly-card {
    position: fixed; z-index: 70; width: 255px; padding: 16px 18px; border-radius: 18px;
    background: rgba(18, 14, 26, 0.82); border: 1px solid rgba(255, 179, 71, 0.35);
    backdrop-filter: blur(20px); box-shadow: 0 20px 55px rgba(0,0,0,0.6), 0 0 28px rgba(255, 77, 109, 0.15);
    opacity: 0; pointer-events: none; transform-origin: top left;
    transition: opacity 0.55s ease;
  }
  .fly-card.shown { opacity: 1; }
  .fly-card.docking {
    transition: left 1.05s cubic-bezier(.22,1,.36,1), top 1.05s cubic-bezier(.22,1,.36,1),
                width 1.05s cubic-bezier(.22,1,.36,1), height 1.05s cubic-bezier(.22,1,.36,1),
                border-color 0.8s ease, box-shadow 0.8s ease, opacity 0.4s ease;
    border-color: rgba(255, 179, 71, 0.65);
    box-shadow: 0 0 42px rgba(255, 179, 71, 0.35);
  }
  .fc-k { font-family: "IBM Plex Mono", monospace; font-size: 10px; letter-spacing: 0.15em; color: var(--amber); text-transform: uppercase; }
  .fc-v { font-family: "Syne", sans-serif; font-size: 24px; font-weight: 800; color: #fff; margin: 4px 0 3px; }
  .fc-s { font-size: 12px; color: var(--stone); line-height: 1.35; }

  /* ============ MAIN EDITORIAL DASHBOARD SHELL ============ */
  #appShell {
    position: relative; z-index: 10; min-height: 100vh; display: flex; flex-direction: column;
    opacity: 0; pointer-events: none; transition: opacity 0.85s cubic-bezier(.22,1,.36,1);
  }
  #appShell.visible { opacity: 1; pointer-events: auto; }

  header {
    display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
    padding: 16px 32px; border-bottom: 1px solid var(--line);
    background: rgba(9, 8, 13, 0.72); backdrop-filter: blur(20px); position: sticky; top: 0; z-index: 30;
  }
  .brand-lock { display: flex; align-items: baseline; gap: 12px; }
  .brand-word {
    font-family: "Syne", sans-serif; font-size: 19px; font-weight: 800; letter-spacing: 0.04em;
    background: linear-gradient(95deg, #fff8ec, var(--amber), var(--coral)); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .brand-tag { font-family: "Instrument Serif", serif; font-style: italic; font-size: 17px; color: var(--stone); }
  .hdr-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }

  .audio-pill {
    display: flex; align-items: center; gap: 8px; padding: 7px 14px; border-radius: 999px; cursor: pointer;
    border: 1px solid var(--line); background: rgba(255,179,71,0.06); transition: 0.2s;
  }
  .audio-pill:hover { border-color: var(--amber); }
  .eq { display: flex; align-items: flex-end; gap: 2px; height: 14px; }
  .eq span { width: 2.5px; height: 4px; border-radius: 2px; background: linear-gradient(180deg, var(--amber), var(--coral)); transition: height 0.1s; }
  .audio-lbl { font-family: "IBM Plex Mono", monospace; font-size: 10px; letter-spacing: 0.1em; color: var(--champagne); }

  .nav-btn {
    font-family: "Plus Jakarta Sans", sans-serif; font-size: 12px; font-weight: 600;
    padding: 8px 15px; border-radius: 999px; border: 1px solid var(--line);
    background: rgba(255,255,255,0.03); color: var(--champagne); text-decoration: none; cursor: pointer; transition: 0.2s;
  }
  .nav-btn:hover { border-color: var(--amber); color: var(--amber); }
  .nav-btn.primary { background: linear-gradient(115deg, #ffe2a8, var(--amber), var(--coral)); color: #120c08; border: 0; font-weight: 700; }
  .nav-btn.primary:hover { color: #120c08; box-shadow: 0 8px 26px rgba(255,122,89,0.4); }

  .status-pill {
    font-family: "IBM Plex Mono", monospace; font-size: 11px; padding: 7px 13px; border-radius: 999px;
    border: 1px solid var(--line); color: var(--stone);
  }
  .status-pill.live { border-color: var(--coral); color: #ffd4dc; background: rgba(255,77,109,0.16); }

  main { max-width: 1400px; width: 100%; margin: 26px auto 56px; padding: 0 28px; display: grid;
    grid-template-columns: 1.06fr 1fr; gap: 22px; }

  /* 4 Landing Slots (Exact Targets for the 4 FLIP-Docking Telemetry Cards) */
  .dock-row { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
  .dock-slot {
    position: relative; background: var(--glass); border: 1px solid var(--line); border-radius: 20px;
    padding: 18px 20px; backdrop-filter: blur(20px); overflow: hidden;
    transition: border-color 0.25s, transform 0.25s, opacity 0.45s ease;
  }
  .dock-slot.pre-land { opacity: 0; }
  .dock-slot.landed { animation: dockFlash 0.8s ease; }
  @keyframes dockFlash {
    0% { border-color: var(--amber); box-shadow: 0 0 36px rgba(255,179,71,0.45); }
    100% { border-color: var(--line); box-shadow: none; }
  }
  .dock-slot:hover { border-color: var(--line-hi); transform: translateY(-2px); }
  .ds-k { font-family: "IBM Plex Mono", monospace; font-size: 10px; letter-spacing: 0.14em; color: var(--amber); text-transform: uppercase; }
  .ds-v { font-family: "Syne", sans-serif; font-size: 26px; font-weight: 800; color: #fff; margin: 6px 0 3px; }
  .ds-s { font-size: 12px; color: var(--stone); }
  .ds-bar { height: 3px; border-radius: 99px; background: rgba(255,255,255,0.08); margin-top: 12px; overflow: hidden; }
  .ds-bar > i { display: block; height: 100%; width: 0%; background: linear-gradient(90deg, var(--amber), var(--coral), var(--orchid)); transition: width 0.5s ease; }

  /* Main Glass Cards */
  .card {
    background: var(--glass); border: 1px solid var(--line); border-radius: 24px; padding: 24px;
    backdrop-filter: blur(22px); box-shadow: 0 24px 64px rgba(0,0,0,0.52);
    opacity: 0; transform: translateY(18px); transition: opacity 0.7s ease, transform 0.7s cubic-bezier(.22,1,.36,1);
  }
  #appShell.cards-in .card { opacity: 1; transform: translateY(0); }
  .card-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 18px; }
  .card-title { font-family: "Syne", sans-serif; font-size: 16px; font-weight: 700; color: var(--champagne); margin: 0; }
  .card-title em { font-family: "Instrument Serif", serif; font-weight: 400; font-size: 20px; color: var(--amber); margin-left: 6px; }
  .chip-meta { font-family: "IBM Plex Mono", monospace; font-size: 10px; color: var(--stone); letter-spacing: 0.08em; }

  .mode-tabs { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 14px; }
  .mode-tab {
    padding: 10px 8px; border-radius: 12px; border: 1px solid var(--line); text-align: center;
    font-size: 12px; font-weight: 600; color: var(--stone); background: rgba(255,255,255,0.02); cursor: pointer; transition: 0.2s;
  }
  .mode-tab:hover { color: var(--champagne); border-color: rgba(255,179,71,0.35); }
  .mode-tab.active { color: #120c08; background: linear-gradient(120deg, #ffe0a3, var(--amber)); border-color: transparent; font-weight: 700; }

  .g2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .g4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  label.lbl { display: block; font-family: "IBM Plex Mono", monospace; font-size: 10px; letter-spacing: 0.12em;
    color: var(--stone); text-transform: uppercase; margin: 12px 0 6px; }
  input[type=text], input[type=number] {
    width: 100%; background: rgba(10, 8, 15, 0.85); color: var(--champagne); border: 1px solid var(--line);
    border-radius: 12px; padding: 10px 14px; font-size: 13px; font-family: "Plus Jakarta Sans", sans-serif; outline: none; transition: 0.2s;
  }
  input:focus { border-color: var(--amber); box-shadow: 0 0 0 3px rgba(255,179,71,0.12); }

  .drop {
    margin-top: 8px; border: 1.5px dashed rgba(255,179,71,0.35); border-radius: 16px; padding: 18px;
    text-align: center; cursor: pointer; background: linear-gradient(135deg, rgba(255,179,71,0.05), rgba(155,93,229,0.05));
    transition: 0.2s;
  }
  .drop:hover, .drop.drag { border-color: var(--coral); background: rgba(255,77,109,0.09); }
  .drop strong { display: block; font-size: 13px; color: var(--champagne); }
  .drop small { display: block; font-size: 11.5px; color: var(--stone); margin-top: 4px; }

  .checks { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 14px; }
  .checks label { display: flex; align-items: center; gap: 7px; font-size: 12.5px; color: var(--champagne); cursor: pointer; }
  .checks input { accent-color: var(--amber); width: 15px; height: 15px; }

  .actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 18px; }
  .btn-act {
    font-family: "Plus Jakarta Sans", sans-serif; font-size: 12.5px; font-weight: 700; padding: 11px 18px;
    border-radius: 12px; border: 1px solid var(--line); background: rgba(255,255,255,0.04); color: var(--champagne);
    cursor: pointer; transition: 0.2s; text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
  }
  .btn-act:hover { transform: translateY(-1px); border-color: var(--amber); }
  .btn-act.solar { background: linear-gradient(120deg, #ffe0a3, var(--amber), var(--coral)); color: #120c08; border: 0; }
  .btn-act.orchid { background: linear-gradient(120deg, var(--coral), var(--orchid)); color: #fff; border: 0; }
  .btn-act.sm { padding: 7px 12px; font-size: 11.5px; border-radius: 10px; }

  /* 9-Stage Stepper + Console */
  .stages { display: grid; grid-template-columns: repeat(9, 1fr); gap: 6px; margin-bottom: 14px; }
  .st-pill {
    padding: 7px 4px; border-radius: 10px; text-align: center; font-family: "IBM Plex Mono", monospace; font-size: 9.5px;
    border: 1px solid var(--line); color: var(--stone); background: rgba(255,255,255,0.02); transition: 0.25s;
  }
  .st-pill.done { border-color: rgba(110,231,183,0.45); color: var(--sage); background: rgba(110,231,183,0.09); }
  .st-pill.active { border-color: var(--amber); color: #120c08; background: linear-gradient(120deg, var(--amber), var(--coral)); font-weight: 600; }
  .meter { height: 6px; border-radius: 99px; background: rgba(255,255,255,0.07); overflow: hidden; margin-bottom: 10px; }
  .meter > i { display: block; height: 100%; width: 0%; background: linear-gradient(90deg, var(--amber), var(--coral), var(--orchid)); transition: width 0.4s; }
  .console {
    background: rgba(6, 5, 9, 0.88); border: 1px solid var(--line); border-radius: 16px; padding: 14px;
    height: 315px; overflow-y: auto; font-family: "IBM Plex Mono", monospace; font-size: 11.5px; line-height: 1.55;
    color: #d8cfc4; white-space: pre-wrap;
  }

  /* Venue Showcase Grid */
  .venues { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 16px; }
  .v-card {
    background: rgba(14, 12, 19, 0.82); border: 1px solid var(--line); border-radius: 18px; padding: 18px;
    transition: transform 0.22s, border-color 0.22s;
  }
  .v-card:hover { transform: translateY(-3px); border-color: var(--line-hi); }
  .v-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 12px; }
  .v-name { font-family: "Syne", sans-serif; font-size: 15px; font-weight: 700; color: var(--champagne); text-transform: capitalize; }
  .v-badge { font-family: "IBM Plex Mono", monospace; font-size: 10px; padding: 3px 8px; border-radius: 99px; white-space: nowrap; }
  .v-badge.ok { background: rgba(110,231,183,0.14); color: var(--sage); border: 1px solid rgba(110,231,183,0.35); }
  .v-badge.warn { background: rgba(255,179,71,0.14); color: var(--amber); border: 1px solid rgba(255,179,71,0.35); }
  .v-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 14px; }
  .v-s { background: rgba(255,255,255,0.03); border-radius: 10px; padding: 8px; text-align: center; }
  .v-s small { display: block; font-family: "IBM Plex Mono", monospace; font-size: 9px; color: var(--stone); }
  .v-s b { font-size: 13px; color: var(--champagne); }

  dialog {
    background: #120f18; color: var(--champagne); border: 1px solid var(--line-hi); border-radius: 22px;
    max-width: 580px; width: 92%; padding: 26px; box-shadow: 0 32px 90px rgba(0,0,0,0.75);
  }
  dialog::backdrop { background: rgba(4,3,7,0.78); backdrop-filter: blur(8px); }

  @media (max-width: 1040px) {
    main { grid-template-columns: 1fr; }
    .dock-row { grid-template-columns: repeat(2, 1fr); }
    .stages { grid-template-columns: repeat(3, 1fr); }
  }
</style>
</head>
<body>

<canvas id="glCanvas"></canvas>
<div class="film-grain"></div>
<div class="vignette"></div>

<!-- SVG LEADER LINES CONNECTING 3D MODEL LANDMARKS TO FLOATING CALLOUTS -->
<svg id="leaderSvg"></svg>

<!-- 4 FLOATING 3D CALLOUTS THAT FLY THROUGH THE MODEL & FLIP-DOCK INTO THE DASHBOARD -->
<div id="fly0" class="fly-card">
  <div class="fc-k">01 // GPU NEURAL CORE</div>
  <div id="fly0v" class="fc-v">RTX 4090</div>
  <div id="fly0s" class="fc-s">LichtFeld CUDA MCMC + Mip-Splatting</div>
</div>
<div id="fly1" class="fly-card">
  <div class="fc-k">02 // VOLUMETRIC VRAM</div>
  <div id="fly1v" class="fc-v">0.0 GB</div>
  <div id="fly1s" class="fc-s">Up to 8M SH3 Gaussians on 24 GB</div>
</div>
<div id="fly2" class="fly-card">
  <div class="fc-k">03 // THERMAL & PHYSICS</div>
  <div id="fly2v" class="fc-v">60 FPS</div>
  <div id="fly2s" class="fc-s">58K Decimated Mesh + Recast N-Story</div>
</div>
<div id="fly3" class="fly-card">
  <div class="fc-k">04 // SPATIAL LIBRARY</div>
  <div id="fly3v" class="fc-v">3 Worlds</div>
  <div id="fly3s" class="fc-s">Auto YOLO + Florence-2 3D POIs</div>
</div>

<!-- PRE-FLIGHT ENTRY GATE -->
<div id="introStage">
  <div id="gateCard" class="gate-card">
    <div id="cloudTag" class="eyebrow">LOADING REAL 3D SPATIAL CLOUD...</div>
    <h1 class="hero-title">NAMMASPACE</h1>
    <div class="hero-italic">Volumetric Architecture, in Motion.</div>
    <p class="hero-desc">
      Experience a real-time first-person flight through your reconstructed 3D model illuminated by a flowing solar-aurora color wave, docking live telemetry directly into your studio workspace.
    </p>
    <div class="gate-btns">
      <button class="btn-solar" onclick="startFppExperience(true)">▶ Launch FPP Color-Wave Tour (Audio On)</button>
      <button class="btn-subtle" onclick="startFppExperience(false)">Silent Flythrough</button>
      <button class="btn-subtle" onclick="skipStraightToHud()">Skip to Studio</button>
    </div>
  </div>
</div>

<!-- BOTTOM PROGRESS BAR DURING FPP FLYTHROUGH -->
<div id="flightBar">
  <div class="flight-dot"></div>
  <div id="flightLabel" class="flight-txt">FPP CAMERA // GLIDING THROUGH MODEL</div>
  <div class="flight-track"><div id="flightProg" class="flight-prog"></div></div>
  <button class="flight-skip" onclick="finishFppAndDock()">Dock Now →</button>
</div>

<!-- MAIN STUDIO WEBPAGE (REVEALED AS CALLOUTS DOCK INTO THEIR SLOTS) -->
<div id="appShell">
  <header>
    <div class="brand-lock">
      <span class="brand-word">NAMMASPACE</span>
      <span class="brand-tag">Spatial Studio v6</span>
    </div>
    <div class="hdr-right">
      <div class="audio-pill" onclick="toggleAudio()" title="Toggle Ambient Hall Synth">
        <div class="eq"><span></span><span></span><span></span><span></span><span></span></div>
        <span id="audioLbl" class="audio-lbl">AMBIENT OFF</span>
      </div>
      <span id="statusPill" class="status-pill">STANDBY</span>
      <button class="nav-btn" onclick="replayFppTour()">↺ Replay FPP Wave</button>
      <button class="nav-btn" onclick="sfxClick(); document.getElementById('sopDlg').showModal()">Capture SOP</button>
      <a class="nav-btn primary" href="http://localhost:5173" target="_blank" onclick="sfxChime()">Open 3D Viewer ↗</a>
    </div>
  </header>

  <main>
    <!-- 4 EXACT LANDING SLOTS FOR THE FLIP-ANIMATED CARDS -->
    <section class="dock-row">
      <div class="dock-slot pre-land" data-dock="0">
        <div class="ds-k">01 // GPU NEURAL CORE</div>
        <div id="d0v" class="ds-v">0%</div>
        <div id="d0s" class="ds-s">Detecting RTX...</div>
        <div class="ds-bar"><i id="d0b"></i></div>
      </div>
      <div class="dock-slot pre-land" data-dock="1">
        <div class="ds-k">02 // VOLUMETRIC VRAM</div>
        <div id="d1v" class="ds-v">0.0 GB</div>
        <div id="d1s" class="ds-s">of 24.0 GB</div>
        <div class="ds-bar"><i id="d1b"></i></div>
      </div>
      <div class="dock-slot pre-land" data-dock="2">
        <div class="ds-k">03 // THERMAL & PHYSICS</div>
        <div id="d2v" class="ds-v">--°C</div>
        <div id="d2s" class="ds-s">CUDA MCMC Ready</div>
        <div class="ds-bar"><i id="d2b"></i></div>
      </div>
      <div class="dock-slot pre-land" data-dock="3">
        <div class="ds-k">04 // SPATIAL LIBRARY</div>
        <div id="d3v" class="ds-v">0</div>
        <div id="d3s" class="ds-s">Scanning venues...</div>
        <div class="ds-bar"><i id="d3b"></i></div>
      </div>
    </section>

    <!-- LEFT: INGEST & RECONSTRUCTION -->
    <section class="card" style="transition-delay:0.06s">
      <div class="card-head">
        <h2 class="card-title">Spatial Ingest <em>& Synthesis</em></h2>
        <span class="chip-meta">LICHTFELD CUDA • MIP • PPISP</span>
      </div>

      <div class="mode-tabs">
        <div class="mode-tab active" data-mode="indoor" onclick="pickMode(this)">Indoor Room</div>
        <div class="mode-tab" data-mode="multistory" onclick="pickMode(this)">Multi-Story</div>
        <div class="mode-tab" data-mode="garden" onclick="pickMode(this)">Garden / Patio</div>
        <div class="mode-tab" data-mode="waterfront" onclick="pickMode(this)">Water / Pond</div>
      </div>

      <div class="g2">
        <div><label class="lbl">Target Venue ID</label><input id="room" type="text" value="my_space_v6" /></div>
        <div><label class="lbl">Max MCMC Splats</label><input id="splats" type="number" value="5000000" step="500000" /></div>
      </div>

      <label class="lbl">4K Smartphone Video (Auto HDR → BT.709 Hable)</label>
      <div id="drop" class="drop" onclick="sfxClick(); document.getElementById('fileIn').click()">
        <strong id="dropLabel">Drop .mp4 / .mov here or click to browse</strong>
        <small id="uploadStat">Leave empty if COLMAP images are already staged under pipeline/work/&lt;room&gt;</small>
        <input id="fileIn" type="file" accept="video/*" style="display:none" onchange="uploadFile(this.files[0])" />
      </div>
      <input id="videoPath" type="text" style="margin-top:8px" placeholder="Or paste local video path (pipeline\raw_videos\tour.mp4)" />

      <div class="g2">
        <div><label class="lbl">Training Steps</label><input id="steps" type="number" value="35000" step="5000" /></div>
        <div style="display:flex;align-items:flex-end;padding-bottom:6px">
          <div class="checks" style="margin:0">
            <label><input id="seedPlanes" type="checkbox" checked /> Ceiling/Floor Seed</label>
            <label><input id="smartIngest" type="checkbox" checked /> HDR Smart Extract</label>
            <label><input id="liveWindow" type="checkbox" /> Live 3D GUI</label>
          </div>
        </div>
      </div>

      <div class="actions">
        <button class="btn-act solar" onclick="sfxChime(); runPipeline()">▶ Ignite ULTRA Run</button>
        <button class="btn-act orchid" onclick="sfxClick(); optimizeVenue()">⚡ Optimize 60 FPS</button>
        <button class="btn-act" onclick="sfxClick(); runAudit()">✓ Run Full Audit</button>
      </div>
    </section>

    <!-- RIGHT: TELEMETRY & 9-STAGE PIPELINE -->
    <section class="card" style="transition-delay:0.14s">
      <div class="card-head">
        <h2 class="card-title">Pipeline Telemetry <em>Live</em></h2>
        <span id="stagePct" class="chip-meta">0%</span>
      </div>

      <div class="stages">
        <div class="st-pill" data-s="1">1.ING</div>
        <div class="st-pill" data-s="2">2.SFM</div>
        <div class="st-pill" data-s="3">3.REG</div>
        <div class="st-pill" data-s="4">4.CAL</div>
        <div class="st-pill" data-s="5">5.UND</div>
        <div class="st-pill" data-s="6">6.3DGS</div>
        <div class="st-pill" data-s="7">7.CLN</div>
        <div class="st-pill" data-s="8">8.SOG</div>
        <div class="st-pill" data-s="9">9.POI</div>
      </div>

      <div class="meter"><i id="progFill"></i></div>
      <div id="stageLabel" style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:var(--amber);margin-bottom:10px">Engine ready — select a spatial workflow.</div>
      <div id="console" class="console">NAMMASPACE v6 VOLUMETRIC SHELL READY.
Tip: Click "Wave Preview" on any venue below to load its real 3D geometry into the live flowing color-wave canvas.</div>
    </section>

    <!-- BOTTOM: DEPLOYED SPATIAL WORLDS -->
    <section class="card" style="grid-column:1/-1; transition-delay:0.22s">
      <div class="card-head">
        <h2 class="card-title">Deployed Worlds <em>& Water Barriers</em></h2>
        <span id="activeModelMeta" class="chip-meta">THREE.JS • SOG v2 • RECAST WASM</span>
      </div>
      <div id="venuesGrid" class="venues"></div>
    </section>
  </main>
</div>

<dialog id="sopDlg">
  <h2 class="card-title" style="margin-bottom:12px">Smartphone Capture SOP <em>Zero-Hole 3DGS</em></h2>
  <ol style="line-height:1.7;font-size:13px;padding-left:18px;color:#d6cec2">
    <li><b>Lock Exposure & Focus:</b> Long-press a neutral wall before recording (4K 30/60fps, 1x lens).</li>
    <li><b>Smooth Glide (~0.5 m/s):</b> Pause briefly at corners to minimize rolling-shutter skew.</li>
    <li><b>3-Pass Coverage:</b> Eye-level loop + <b>45° upward ceiling sweep</b> + <b>45° downward floor sweep</b>.</li>
    <li><b>Multi-Story Stairs:</b> Walk steadily keeping treads and landings clearly framed.</li>
    <li><b>Pools, Ponds & Rivers:</b> Circle the edge looking slightly down, then tag coordinates via <b>+ Water</b>.</li>
  </ol>
  <button class="btn-act solar" onclick="sfxClick(); document.getElementById('sopDlg').close()">Close Protocol</button>
</dialog>

<dialog id="waterDlg">
  <h2 class="card-title" style="margin-bottom:8px">Water Barrier <em><span id="wzRoom"></span></em></h2>
  <p style="font-size:12px;color:var(--stone);margin:0 0 12px">Blocks pools, ponds, or riverbanks in <code>nav_grid.json</code> while preserving reflective water visuals.</p>
  <label class="lbl">Zone Name</label><input id="wzName" type="text" value="Lily Pond" />
  <div class="g4">
    <div><label class="lbl">Min X</label><input id="wzMinX" type="number" step="0.1" value="-2.0" /></div>
    <div><label class="lbl">Max X</label><input id="wzMaxX" type="number" step="0.1" value="2.0" /></div>
    <div><label class="lbl">Min Z</label><input id="wzMinZ" type="number" step="0.1" value="-2.0" /></div>
    <div><label class="lbl">Max Z</label><input id="wzMaxZ" type="number" step="0.1" value="2.0" /></div>
  </div>
  <div class="actions">
    <button class="btn-act solar" onclick="sfxChime(); saveWaterZone()">Save & Rebake NavGrid</button>
    <button class="btn-act" onclick="sfxClick(); document.getElementById('waterDlg').close()">Cancel</button>
  </div>
</dialog>

<script>
/* ============================================================================
   1. LUSH ARCHITECTURAL HALL AMBIENT AUDIO ENGINE (CONVOLVER REVERB + PADS)
   ============================================================================ */
let actx = null, master = null, reverb = null, filter = null, bgmOn = false, chordTimer = null, isJobActive = false;
const CHORDS = [
  [174.61, 220.00, 261.63, 329.63, 392.00], // Fmaj9
  [146.83, 174.61, 220.00, 261.63, 329.63], // Dm9
  [116.54, 174.61, 220.00, 293.66, 349.23], // Bbmaj7
  [130.81, 196.00, 220.00, 293.66, 349.23], // C6sus4
];

function createHallIR(ctx, seconds = 2.8, decay = 2.6) {
  const len = Math.floor(ctx.sampleRate * seconds);
  const buf = ctx.createBuffer(2, len, ctx.sampleRate);
  for (let c = 0; c < 2; c++) {
    const ch = buf.getChannelData(c);
    for (let i = 0; i < len; i++) {
      ch[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, decay);
    }
  }
  return buf;
}

function initAudio() {
  if (actx) return;
  const AC = window.AudioContext || window.webkitAudioContext;
  actx = new AC();
  master = actx.createGain(); master.gain.value = 0.26;
  filter = actx.createBiquadFilter(); filter.type = "lowpass"; filter.frequency.value = 1100; filter.Q.value = 1.4;
  reverb = actx.createConvolver(); reverb.buffer = createHallIR(actx);
  const wet = actx.createGain(); wet.gain.value = 0.55;
  const dry = actx.createGain(); dry.gain.value = 0.65;
  filter.connect(dry); dry.connect(master);
  filter.connect(reverb); reverb.connect(wet); wet.connect(master);
  master.connect(actx.destination);
}

function playPadChord(notes, dur = 4.6) {
  if (!actx || !bgmOn) return;
  const now = actx.currentTime;
  filter.frequency.setTargetAtTime(isJobActive ? 2200 : 1250, now, 0.8);
  notes.forEach((f, idx) => {
    const osc = actx.createOscillator(), g = actx.createGain();
    osc.type = idx === 0 ? "triangle" : "sine";
    osc.frequency.setValueAtTime(f * (1 + (idx % 2 ? 0.002 : -0.002)), now);
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(idx === 0 ? 0.14 : 0.065, now + 1.1);
    g.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(g); g.connect(filter);
    osc.start(now); osc.stop(now + dur + 0.1);
  });
}

function startBGM() {
  initAudio();
  if (actx.state === "suspended") actx.resume();
  if (bgmOn) return;
  bgmOn = true;
  document.getElementById("audioLbl").textContent = "AMBIENT LIVE";
  let ci = 0;
  playPadChord(CHORDS[ci++ % CHORDS.length], 4.8);
  chordTimer = setInterval(() => {
    if (bgmOn) playPadChord(CHORDS[ci++ % CHORDS.length], 4.8);
  }, 4200);
}

function stopBGM() {
  bgmOn = false;
  document.getElementById("audioLbl").textContent = "AMBIENT OFF";
  if (chordTimer) { clearInterval(chordTimer); chordTimer = null; }
}
function toggleAudio() { if (bgmOn) stopBGM(); else { startBGM(); sfxClick(); } }

function playBell(freq, dur = 0.65, vol = 0.09) {
  if (!actx || !bgmOn) return;
  const now = actx.currentTime;
  const o = actx.createOscillator(), g = actx.createGain();
  o.type = "sine"; o.frequency.setValueAtTime(freq, now);
  g.gain.setValueAtTime(0.0001, now);
  g.gain.linearRampToValueAtTime(vol, now + 0.02);
  g.gain.exponentialRampToValueAtTime(0.0001, now + dur);
  o.connect(g); g.connect(reverb);
  o.start(now); o.stop(now + dur + 0.05);
}
function sfxClick() { playBell(587.33, 0.14, 0.06); }
function sfxChime() { [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => setTimeout(() => playBell(f, 0.9, 0.075), i * 85)); }

const eqBars = document.querySelectorAll(".eq span");
setInterval(() => {
  eqBars.forEach((b, i) => {
    b.style.height = bgmOn ? Math.max(3, Math.round(5 + 8 * Math.abs(Math.sin(Date.now() * 0.0045 + i * 1.1)))) + "px" : "3px";
  });
}, 90);

/* ============================================================================
   2. WEBGL2 3D REAL-MODEL COLOR-WAVE SHADER + FPP SPLINE CAMERA + FLIP DOCK
   ============================================================================ */
const canvas = document.getElementById("glCanvas");
const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
let W = 0, H = 0, mouseX = 0, mouseY = 0;

function onResize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = Math.floor(W * dpr); canvas.height = Math.floor(H * dpr);
  if (gl) gl.viewport(0, 0, canvas.width, canvas.height);
}
window.addEventListener("resize", onResize);
window.addEventListener("mousemove", e => { mouseX = (e.clientX / W - 0.5) * 2; mouseY = (e.clientY / H - 0.5) * 2; });
onResize();

// Minimal 4x4 matrix math for true 3D FPP perspective & 3D->2D callout projection
function mat4Persp(fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function mat4LookAt(eye, tgt, up) {
  let zx = eye[0]-tgt[0], zy = eye[1]-tgt[1], zz = eye[2]-tgt[2];
  let zl = Math.hypot(zx,zy,zz) || 1; zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx,xy,xz) || 1; xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
  ]);
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  }
  return o;
}
function project3D(p, vp) {
  const x = vp[0]*p[0] + vp[4]*p[1] + vp[8]*p[2] + vp[12];
  const y = vp[1]*p[0] + vp[5]*p[1] + vp[9]*p[2] + vp[13];
  const z = vp[2]*p[0] + vp[6]*p[1] + vp[10]*p[2] + vp[14];
  const w = vp[3]*p[0] + vp[7]*p[1] + vp[11]*p[2] + vp[15];
  if (w <= 0.1) return null;
  return { x: (x / w * 0.5 + 0.5) * W, y: (-y / w * 0.5 + 0.5) * H, z: z / w };
}

// Compile WebGL2 Gaussian Color-Wave Shaders
let prog = null, vbo = null, ptCount = 0;
let uVP = null, uTime = null, uIntensity = null, uPointScale = null;

if (gl) {
  const VS = `#version 300 es
  precision highp float;
  layout(location=0) in vec3 aPos;
  uniform mat4 uVP;
  uniform float uTime;
  uniform float uIntensity;
  uniform float uPointScale;
  out vec3 vColor;
  out float vAlpha;

  void main() {
    // Flowing organic multi-axis color wave sweeping dynamically through the 3D model
    vec3 dir = normalize(vec3(cos(uTime * 0.35), 0.25 * sin(uTime * 0.5), sin(uTime * 0.35)));
    float flow = dot(aPos, dir) * 0.58 - uTime * 2.15 + sin(aPos.x * 0.65 + aPos.z * 0.55 + uTime * 0.9) * 1.15;
    float wave = 0.5 + 0.5 * sin(flow);
    float crest = pow(wave, 4.5);

    // Second counter-flowing aurora ribbon
    float flow2 = length(aPos.xz) * 0.72 - uTime * 1.65 + cos(aPos.y * 1.2 - uTime * 0.7) * 0.6;
    float ribbon = pow(0.5 + 0.5 * sin(flow2), 5.0);

    // Subtle physical ripple along the color wave crest
    vec3 p = aPos;
    p.y += (crest * 0.16 + ribbon * 0.10) * sin(uTime * 2.0 + aPos.x * 0.9) * uIntensity;
    p.xz += normalize(aPos.xz + vec2(0.001)) * crest * 0.06 * uIntensity;

    // Solar Aurora Palette: Warm Obsidian Base -> Twilight Orchid -> Solar Coral -> Molten Amber -> Champagne Crest
    vec3 cBase   = vec3(0.18, 0.14, 0.28);
    vec3 cOrchid = vec3(0.61, 0.36, 0.90);
    vec3 cCoral  = vec3(1.00, 0.30, 0.43);
    vec3 cAmber  = vec3(1.00, 0.70, 0.28);
    vec3 cGold   = vec3(1.00, 0.95, 0.84);

    vec3 col = mix(cBase, cOrchid, smoothstep(0.15, 0.65, wave));
    col = mix(col, cCoral, smoothstep(0.45, 0.85, wave));
    col = mix(col, cAmber, crest);
    col = mix(col, cGold, ribbon * 0.85);
    vColor = col * (0.72 + 1.35 * max(crest, ribbon) * uIntensity);

    vec4 clip = uVP * vec4(p, 1.0);
    gl_Position = clip;
    float dist = max(clip.w, 0.35);
    gl_PointSize = clamp((uPointScale * (1.0 + 1.55 * max(crest, ribbon))) / dist, 1.5, 22.0);
    vAlpha = clamp((0.28 + 0.72 * max(crest, ribbon)) * smoothstep(22.0, 2.0, dist), 0.08, 0.96);
  }`;

  const FS = `#version 300 es
  precision highp float;
  in vec3 vColor;
  in float vAlpha;
  out vec4 fragColor;
  void main() {
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d);
    if (r2 > 0.25) discard;
    // Soft Gaussian splat falloff
    float g = exp(-r2 * 15.0);
    fragColor = vec4(vColor, g * vAlpha);
  }`;

  function compile(type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
    return s;
  }
  prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  uVP = gl.getUniformLocation(prog, "uVP");
  uTime = gl.getUniformLocation(prog, "uTime");
  uIntensity = gl.getUniformLocation(prog, "uIntensity");
  uPointScale = gl.getUniformLocation(prog, "uPointScale");
  vbo = gl.createBuffer();
}

async function loadVenueCloud(roomId = "") {
  try {
    const url = roomId ? `/api/preview_cloud?room=${encodeURIComponent(roomId)}` : "/api/preview_cloud";
    const d = await fetch(url).then(r => r.json());
    if (gl && d.points && d.points.length) {
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d.points), gl.STATIC_DRAW);
      ptCount = d.count;
      document.getElementById("cloudTag").textContent = `REAL 3D MODEL LOADED // ${d.venue} (${ptCount.toLocaleString()} SURFACE SPLATS)`;
      document.getElementById("activeModelMeta").textContent = `ACTIVE WAVE MODEL: ${d.venue} (${ptCount.toLocaleString()} PTS)`;
    }
  } catch (e) { console.error(e); }
}
loadVenueCloud();

// FPP Camera Flight State Machine: "gate" -> "fpp" -> "docking" -> "hud"
let camMode = "gate", fppStart = 0;
const FPP_DURATION = 8.4; // seconds of cinematic FPP color-wave flythrough
const ANCHORS = [
  { pos: [-2.2, 0.5, -1.4], revealAt: 0.10, off: [-190, -105], chimed: false },
  { pos: [ 2.1, 0.8, -0.8], revealAt: 0.30, off: [  65, -110], chimed: false },
  { pos: [-1.4,-0.3,  2.0], revealAt: 0.52, off: [-185,   25], chimed: false },
  { pos: [ 1.8, 0.2,  1.6], revealAt: 0.72, off: [  55,   20], chimed: false },
];

const FLIGHT_CAPTIONS = [
  "FPP CAMERA // ENTERING VOLUMETRIC SPACE WITH COLOR WAVE",
  "SCANNING ARCHITECTURAL GEOMETRY & 3D GAUSSIAN FIELD",
  "SWEEPING FLOOR, CEILINGS & MULTI-STORY NAVMESH",
  "CONVERGING TELEMETRY — PREPARING WORKSPACE DOCK"
];

function startFppExperience(withAudio) {
  if (withAudio) startBGM();
  sfxChime();
  document.getElementById("gateCard").classList.add("away");
  document.getElementById("flightBar").classList.add("active");
  document.getElementById("leaderSvg").style.opacity = "1";
  ANCHORS.forEach((a, i) => {
    a.chimed = false;
    const el = document.getElementById("fly" + i);
    el.classList.remove("docking", "shown");
    el.style.width = "255px"; el.style.height = ""; el.style.opacity = "";
  });
  camMode = "fpp";
  fppStart = performance.now();
}

function skipStraightToHud() {
  document.getElementById("introStage").classList.add("done");
  document.getElementById("flightBar").classList.remove("active");
  document.getElementById("leaderSvg").style.opacity = "0";
  document.querySelectorAll(".fly-card").forEach(el => { el.classList.remove("shown", "docking"); el.style.opacity = "0"; });
  const shell = document.getElementById("appShell");
  shell.classList.add("visible", "cards-in");
  document.querySelectorAll(".dock-slot").forEach(s => s.classList.remove("pre-land"));
  camMode = "hud";
}

function finishFppAndDock() {
  if (camMode === "docking" || camMode === "hud") return;
  camMode = "docking";
  document.getElementById("flightBar").classList.remove("active");
  document.getElementById("leaderSvg").style.opacity = "0";
  document.getElementById("introStage").classList.add("done");

  // Make appShell measurable so we can read exact (left, top, width, height) of the 4 dashboard slots
  const shell = document.getElementById("appShell");
  shell.classList.add("visible");
  const slots = [0, 1, 2, 3].map(i => document.querySelector(`.dock-slot[data-dock="${i}"]`));
  slots.forEach(s => s.classList.add("pre-land"));

  // Force layout read, then FLIP-animate all 4 floating model callouts directly into their exact webpage slots!
  requestAnimationFrame(() => {
    sfxChime();
    slots.forEach((slot, i) => {
      const rect = slot.getBoundingClientRect();
      const fc = document.getElementById("fly" + i);
      fc.classList.add("shown", "docking");
      fc.style.left = rect.left + "px";
      fc.style.top = rect.top + "px";
      fc.style.width = rect.width + "px";
      fc.style.height = rect.height + "px";
    });
    setTimeout(() => {
      slots.forEach(s => { s.classList.remove("pre-land"); s.classList.add("landed"); });
      document.querySelectorAll(".fly-card").forEach(fc => { fc.style.opacity = "0"; });
      shell.classList.add("cards-in");
      setTimeout(() => {
        document.querySelectorAll(".fly-card").forEach(fc => fc.classList.remove("shown", "docking"));
        camMode = "hud";
      }, 450);
    }, 1020);
  });
}

function replayFppTour() {
  const shell = document.getElementById("appShell");
  shell.classList.remove("visible", "cards-in");
  document.querySelectorAll(".dock-slot").forEach(s => { s.classList.add("pre-land"); s.classList.remove("landed"); });
  document.getElementById("introStage").classList.remove("done");
  document.getElementById("gateCard").classList.add("away");
  startFppExperience(bgmOn);
}

// Compute smooth FPP drone spline path inside and around the real 3D model
function getCameraPose(sec) {
  if (camMode === "fpp") {
    const p = Math.min(1, (performance.now() - fppStart) / (FPP_DURATION * 1000));
    const a = p * Math.PI * 1.85 - 0.9;
    // Glides from outside entryway -> dives INSIDE the model -> weaves through rooms -> rises to hero vista
    const r = 6.2 - 3.6 * Math.sin(p * Math.PI) + 0.8 * Math.cos(p * Math.PI * 2);
    const eye = [
      Math.cos(a) * r,
      -0.45 + 1.35 * Math.sin(p * Math.PI * 1.4) + 0.15 * Math.sin(sec * 2.4),
      Math.sin(a) * r
    ];
    const lookA = a + 0.55;
    const tgt = [
      Math.cos(lookA) * (r * 0.25),
      -0.15 + 0.45 * Math.cos(p * Math.PI),
      Math.sin(lookA) * (r * 0.25)
    ];
    const bank = Math.sin(p * Math.PI * 2) * 0.12;
    return { eye, tgt, up: [Math.sin(bank), Math.cos(bank), 0], progress: p };
  }
  if (camMode === "gate") {
    const a = sec * 0.22;
    return { eye: [Math.cos(a)*6.8, 0.8 + Math.sin(sec*0.4)*0.5, Math.sin(a)*6.8], tgt: [0, -0.1, 0], up: [0, 1, 0], progress: 0 };
  }
  // Calm ambient background orbit in HUD mode (subtle mouse parallax, accelerates slightly during GPU jobs)
  const a = sec * (isJobActive ? 0.28 : 0.11) + mouseX * 0.35;
  return {
    eye: [Math.cos(a) * 7.6, 1.4 - mouseY * 0.75, Math.sin(a) * 7.6],
    tgt: [0, -0.25, 0], up: [0, 1, 0], progress: 1
  };
}

function renderLoop(now) {
  const sec = now * 0.001;
  if (gl && prog && ptCount > 0) {
    gl.clearColor(0.027, 0.024, 0.039, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.disable(gl.DEPTH_TEST);

    const pose = getCameraPose(sec);
    const proj = mat4Persp(camMode === "fpp" ? 1.02 : 0.85, W / Math.max(H, 1), 0.1, 80.0);
    const view = mat4LookAt(pose.eye, pose.tgt, pose.up);
    const vp = mat4Mul(proj, view);

    gl.useProgram(prog);
    gl.uniformMatrix4fv(uVP, false, vp);
    gl.uniform1f(uTime, sec * (isJobActive ? 1.45 : 1.0));
    gl.uniform1f(uIntensity, camMode === "hud" ? (isJobActive ? 0.95 : 0.55) : 1.15);
    gl.uniform1f(uPointScale, (camMode === "hud" ? 13.5 : 19.0) * Math.min(window.devicePixelRatio || 1, 1.5));

    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.POINTS, 0, ptCount);

    // Update FPP Progress + 3D-Projected Floating Callouts & Leader Lines
    if (camMode === "fpp") {
      const p = pose.progress;
      document.getElementById("flightProg").style.width = Math.round(p * 100) + "%";
      document.getElementById("flightLabel").textContent = FLIGHT_CAPTIONS[Math.min(3, Math.floor(p * 4))];
      let lines = "";
      ANCHORS.forEach((a, i) => {
        const fc = document.getElementById("fly" + i);
        if (p >= a.revealAt) {
          if (!a.chimed) { a.chimed = true; playBell([523.25, 659.25, 783.99, 987.77][i], 0.75, 0.08); }
          fc.classList.add("shown");
          const sp = project3D(a.pos, vp);
          const ax = sp ? Math.max(80, Math.min(W - 80, sp.x)) : W * (0.2 + i * 0.2);
          const ay = sp ? Math.max(90, Math.min(H - 130, sp.y)) : H * 0.45;
          const cx = Math.max(24, Math.min(W - 280, ax + a.off[0]));
          const cy = Math.max(28, Math.min(H - 180, ay + a.off[1]));
          fc.style.left = cx + "px";
          fc.style.top = cy + "px";
          lines += `<line x1="${ax}" y1="${ay}" x2="${cx + 125}" y2="${cy + 42}" stroke="rgba(255,179,71,0.55)" stroke-width="1.2" stroke-dasharray="4 4"/>`
                 + `<circle cx="${ax}" cy="${ay}" r="4.5" fill="#ffb347" stroke="#ff4d6d" stroke-width="2"/>`;
        }
      });
      document.getElementById("leaderSvg").innerHTML = lines;
      if (p >= 1) finishFppAndDock();
    }
  }
  requestAnimationFrame(renderLoop);
}
requestAnimationFrame(renderLoop);

/* ============================================================================
   3. STUDIO API & LIVE TELEMETRY SYNC
   ============================================================================ */
let lastRc = null;
function pickMode(el) {
  sfxClick();
  document.querySelectorAll(".mode-tab").forEach(t => t.classList.remove("active"));
  el.classList.add("active");
  const m = el.dataset.mode;
  document.getElementById("seedPlanes").checked = (m === "indoor" || m === "multistory");
}

const dz = document.getElementById("drop");
dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("drag"); if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); });

async function uploadFile(file) {
  if (!file) return;
  document.getElementById("dropLabel").textContent = `Streaming ${file.name} (${(file.size/1e6).toFixed(1)} MB)...`;
  try {
    const r = await fetch(`/api/upload?filename=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    document.getElementById("videoPath").value = d.path;
    document.getElementById("dropLabel").textContent = `Ready: ${file.name}`;
    document.getElementById("uploadStat").textContent = d.path;
    sfxChime();
  } catch (e) {
    document.getElementById("dropLabel").textContent = "Upload Failed";
    document.getElementById("uploadStat").textContent = e.message;
  }
}

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body) });
  return r.json();
}
async function runPipeline() {
  const res = await post("/api/run", {
    room: document.getElementById("room").value.trim(),
    splats: Number(document.getElementById("splats").value),
    steps: Number(document.getElementById("steps").value),
    video: document.getElementById("videoPath").value.trim(),
    seed_planes: document.getElementById("seedPlanes").checked,
    smart_ingest: document.getElementById("smartIngest").checked,
    live_window: document.getElementById("liveWindow").checked,
  });
  if (res.error) alert(res.error);
}
async function optimizeVenue(roomOverride) {
  const room = roomOverride || document.getElementById("room").value.trim();
  const res = await post("/api/optimize", { room });
  if (res.error) alert(res.error);
}
async function runAudit() {
  const res = await post("/api/audit", {});
  if (res.error) alert(res.error);
}
function openWaterDlg(room) {
  sfxClick();
  document.getElementById("wzRoom").textContent = room;
  document.getElementById("waterDlg").showModal();
}
async function saveWaterZone() {
  const room = document.getElementById("wzRoom").textContent;
  const res = await post("/api/water_zone", {
    room, name: document.getElementById("wzName").value.trim() || "Water Zone",
    min_x: Number(document.getElementById("wzMinX").value), max_x: Number(document.getElementById("wzMaxX").value),
    min_z: Number(document.getElementById("wzMinZ").value), max_z: Number(document.getElementById("wzMaxZ").value),
  });
  document.getElementById("waterDlg").close();
  if (res.error) alert(res.error);
}

async function refresh() {
  try {
    const [st, gpu, vs] = await Promise.all([
      fetch("/api/status").then(r => r.json()),
      fetch("/api/gpu").then(r => r.json()),
      fetch("/api/venues").then(r => r.json()),
    ]);

    if (isJobActive && !st.running && st.rc === 0 && lastRc !== 0) sfxChime();
    isJobActive = !!st.running;
    lastRc = st.rc;

    const pill = document.getElementById("statusPill");
    pill.textContent = st.running ? `LIVE: ${st.title}` : (st.rc === 0 ? "LAST RUN: PASS" : (st.rc ? `EXIT ${st.rc}` : "STANDBY"));
    pill.className = st.running ? "status-pill live" : "status-pill";

    const pct = st.running ? Math.max(8, Math.min(98, Math.round((st.stage / 9) * 100))) : (st.rc === 0 ? 100 : 0);
    document.getElementById("stagePct").textContent = pct + "%";
    document.getElementById("progFill").style.width = pct + "%";
    document.getElementById("stageLabel").textContent = st.stage_label || "Engine ready.";

    document.querySelectorAll(".st-pill").forEach(n => {
      const s = Number(n.dataset.s);
      n.className = "st-pill" + (st.rc === 0 || s < st.stage ? " done" : (st.running && s === st.stage ? " active" : ""));
    });
    const c = document.getElementById("console");
    if (st.logs.length) { c.textContent = st.logs.join("\n"); c.scrollTop = c.scrollHeight; }

    // Sync BOTH the 4 floating FPP callout cards AND the 4 docked dashboard tiles
    const readyCnt = vs.filter(v => v.glb_mb <= 2.4 && v.fast_mb).length;
    document.getElementById("d0v").textContent = document.getElementById("fly0v").textContent = gpu.util + "%";
    document.getElementById("d0s").textContent = document.getElementById("fly0s").textContent = gpu.name;
    document.getElementById("d0b").style.width = Math.min(100, gpu.util) + "%";

    document.getElementById("d1v").textContent = document.getElementById("fly1v").textContent = gpu.vram_used + " GB";
    document.getElementById("d1s").textContent = document.getElementById("fly1s").textContent = `of ${gpu.vram_total} GB VRAM`;
    document.getElementById("d1b").style.width = Math.min(100, (gpu.vram_used / Math.max(gpu.vram_total, 1)) * 100) + "%";

    document.getElementById("d2v").textContent = document.getElementById("fly2v").textContent = gpu.temp + "°C";
    document.getElementById("d2s").textContent = document.getElementById("fly2s").textContent = "58K Physics • CUDA MCMC";
    document.getElementById("d2b").style.width = Math.min(100, (gpu.temp / 90) * 100) + "%";

    document.getElementById("d3v").textContent = document.getElementById("fly3v").textContent = `${vs.length} Worlds`;
    document.getElementById("d3s").textContent = document.getElementById("fly3s").textContent = `${readyCnt} at 60 FPS Ready`;
    document.getElementById("d3b").style.width = (vs.length ? (readyCnt / vs.length) * 100 : 0) + "%";

    document.getElementById("venuesGrid").innerHTML = vs.map(v => {
      const ok = v.glb_mb <= 2.4 && v.fast_mb;
      return `
      <div class="v-card">
        <div class="v-top">
          <div class="v-name">${v.id.replaceAll("_", " ")}</div>
          <span class="v-badge ${ok ? "ok" : "warn"}">${ok ? "60 FPS READY" : "NEEDS OPT"}</span>
        </div>
        <div class="v-stats">
          <div class="v-s"><small>SH3 ULTRA</small><b>${v.sog_mb} MB</b></div>
          <div class="v-s"><small>SH2 FAST</small><b>${v.fast_mb ? v.fast_mb + " MB" : "—"}</b></div>
          <div class="v-s"><small>PHYSICS</small><b>${v.glb_mb} MB</b></div>
          <div class="v-s"><small>WALKABLE</small><b>${v.walk_pct}%</b></div>
          <div class="v-s"><small>AI POIS</small><b>${v.pois}</b></div>
          <div class="v-s"><small>WATER</small><b>${v.water_cnt || 0} Zones</b></div>
        </div>
        <div class="actions" style="margin-top:0">
          <a class="btn-act sm solar" href="http://localhost:5173" target="_blank" onclick="sfxChime()">Enter 3D ↗</a>
          <button class="btn-act sm orchid" onclick="sfxClick(); loadVenueCloud('${v.id}'); replayFppTour()">Wave Fly</button>
          <button class="btn-act sm" onclick="sfxClick(); optimizeVenue('${v.id}')">⚡ 60 FPS</button>
          <button class="btn-act sm" onclick="openWaterDlg('${v.id}')">+ Water</button>
        </div>
      </div>`;
    }).join("") || "<div style='color:var(--stone);font-size:13px'>No deployed venues yet.</div>";
  } catch (_) {}
}
setInterval(refresh, 1800);
refresh();
</script>
</body>
</html>
"""


def start_bg_job(title: str, commands: list[list[str]]):
    with JOB_LOCK:
        if JOB_STATE["running"]:
            return False, f"Already running: {JOB_STATE['title']}"
        JOB_STATE.update({
            "running": True, "title": title, "stage": 1,
            "stage_label": f"Initiating {title}...", "logs": [], "rc": None, "started_at": time.time(),
        })

    def worker():
        rc = 0
        try:
            for cmd in commands:
                with JOB_LOCK:
                    JOB_STATE["logs"].append(f"$ {' '.join(cmd)}")
                proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                assert proc.stdout is not None
                for line in proc.stdout:
                    s = line.rstrip()
                    m = STAGE_RE.search(s)
                    with JOB_LOCK:
                        if m:
                            JOB_STATE["stage"] = int(m.group(1))
                            JOB_STATE["stage_label"] = f"Stage {m.group(1)}/9 — {m.group(2).strip()}"
                        JOB_STATE["logs"].append(s)
                        if len(JOB_STATE["logs"]) > 500:
                            JOB_STATE["logs"] = JOB_STATE["logs"][-500:]
                rc = proc.wait()
                if rc != 0:
                    break
        except Exception as e:
            with JOB_LOCK:
                JOB_STATE["logs"].append(f"[ERROR] {e}")
            rc = 1
        with JOB_LOCK:
            JOB_STATE["running"] = False
            JOB_STATE["rc"] = rc
            JOB_STATE["stage"] = 9 if rc == 0 else JOB_STATE["stage"]
            JOB_STATE["stage_label"] = "Spatial synthesis completed." if rc == 0 else f"Stopped (exit {rc})"
            JOB_STATE["logs"].append(f"\n[FINISHED rc={rc}]")

    threading.Thread(target=worker, daemon=True).start()
    return True, "Started"


class StudioHandler(BaseHTTPRequestHandler):
    def _json(self, code: int, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/status":
            with JOB_LOCK:
                self._json(200, dict(JOB_STATE))
        elif path == "/api/gpu":
            self._json(200, read_gpu_stats())
        elif path == "/api/venues":
            self._json(200, list_venues_data())
        elif path == "/api/preview_cloud":
            qs = parse_qs(parsed.query)
            room = (qs.get("room") or [""])[0].strip()
            room = "".join(c for c in room if c.isalnum() or c in "_-")
            self._json(200, load_preview_cloud(room or None))
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/upload":
            qs = parse_qs(parsed.query)
            raw_name = (qs.get("filename") or ["upload.mp4"])[0]
            safe = "".join(c for c in Path(raw_name).name if c.isalnum() or c in "._-") or "upload.mp4"
            dst = RAW_VIDEOS / safe
            remaining = int(self.headers.get("Content-Length", "0"))
            with open(dst, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            return self._json(200, {"ok": True, "path": str(dst)})

        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        room = "".join(c for c in str(body.get("room", "")) if c.isalnum() or c in "_-")

        if path == "/api/run":
            if not room:
                return self._json(400, {"error": "Invalid room ID"})
            cmds = []
            video = str(body.get("video", "")).strip()
            smart = bool(body.get("smart_ingest", True)) and (SCRIPTS / "smart_video_ingest.py").exists()
            if video and smart:
                cmds.append([sys.executable, str(SCRIPTS / "smart_video_ingest.py"), video, str(ROOT / "pipeline" / "work" / room / "images"), "--target", "420", "--max-width", "2048"])
            run_cmd = [
                sys.executable, str(ROOT / "pipeline" / "run_namma.py"),
                "--room", room, "--profile", "ultra", "--trainer", "auto",
                "--people-mode", "skip", "--max-res", "2048",
                "--max-splats", str(int(body.get("splats", 5000000))),
                "--steps", str(int(body.get("steps", 35000))), "--all-frames",
            ]
            if video and not smart:
                run_cmd += ["--video", video]
            if body.get("seed_planes") and "--seed-planes" in (ROOT / "pipeline" / "run_namma.py").read_text(encoding="utf-8"):
                run_cmd.append("--seed-planes")
            if not body.get("live_window"):
                run_cmd.append("--skip-viewer")
            cmds.append(run_cmd)
            cmds.append([sys.executable, str(SCRIPTS / "optimize_venue_runtime.py"), "--room", room, "--target-faces", "58000", "--fast-tier"])
            ok, msg = start_bg_job(f"ULTRA {room}", cmds)
            return self._json(200 if ok else 409, {"ok": ok, "error": None if ok else msg})

        elif path == "/api/optimize":
            if not room:
                return self._json(400, {"error": "Invalid room ID"})
            ok, msg = start_bg_job(
                f"Optimize {room}",
                [[sys.executable, str(SCRIPTS / "optimize_venue_runtime.py"), "--room", room, "--target-faces", "58000", "--fast-tier"]],
            )
            return self._json(200 if ok else 409, {"ok": ok, "error": None if ok else msg})

        elif path == "/api/water_zone":
            vj_p = VENUES / room / "venue.json"
            if not vj_p.exists():
                return self._json(404, {"error": f"venue.json not found for {room}"})
            vj = json.loads(vj_p.read_text(encoding="utf-8-sig"))
            zones = list(vj.get("water_zones") or [])
            zones.append({
                "name": str(body.get("name", "Water Zone")),
                "min_x": float(body["min_x"]), "max_x": float(body["max_x"]),
                "min_z": float(body["min_z"]), "max_z": float(body["max_z"]),
            })
            vj["water_zones"] = zones
            vj_p.write_text(json.dumps(vj, indent=2), encoding="utf-8")
            ok, msg = start_bg_job(
                f"Rebake NavGrid {room}",
                [[sys.executable, str(SCRIPTS / "optimize_venue_runtime.py"), "--room", room, "--target-faces", "58000"]],
            )
            return self._json(200 if ok else 409, {"ok": ok, "error": None if ok else msg})

        elif path == "/api/audit":
            ok, msg = start_bg_job("Audit Venues", [[sys.executable, str(SCRIPTS / "audit_venues.py")]])
            return self._json(200 if ok else 409, {"ok": ok, "error": None if ok else msg})

        self.send_error(404)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", 8765), StudioHandler)
    print("[NAMMASPACE v6] Volumetric Spatial Studio live at http://127.0.0.1:8765")
    srv.serve_forever()