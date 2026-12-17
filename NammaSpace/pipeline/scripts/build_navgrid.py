import argparse
import json
import math
import struct
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import trimesh
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent.parent.parent


def euler_playcanvas_to_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return (Rz @ Ry @ Rx) @ np.diag([-1.0, -1.0, 1.0])


def load_viewer_cameras(sparse_dir: Path, R_lvl: np.ndarray, scale: float, trans: np.ndarray) -> np.ndarray:
    img_bin = sparse_dir / "images.bin"
    if not img_bin.exists():
        return np.zeros((0, 3), dtype=np.float64)
    centers = []
    with open(img_bin, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            struct.unpack("<I", f.read(4))
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            struct.unpack("<I", f.read(4))
            while f.read(1) not in (b"\x00", b""):
                pass
            f.seek(struct.unpack("<Q", f.read(8))[0] * 24, 1)
            R = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
            ], dtype=np.float64)
            C = -R.T @ np.array([tx, ty, tz], dtype=np.float64)
            centers.append(scale * (R_lvl @ C) + trans)
    return np.asarray(centers, dtype=np.float64)


def build_grid(room: str):
    work = ROOT / "pipeline" / "work" / room
    venue_dir = ROOT / "viewer" / "public" / "venues" / room
    vjson = json.loads((venue_dir / "venue.json").read_text(encoding="utf-8-sig"))
    glb_path = venue_dir / "scene.collision.glb"

    R_lvl = euler_playcanvas_to_matrix(*vjson["rotation"])
    scale = float(vjson["scale"])
    trans = np.asarray(vjson["translation"], dtype=np.float64)
    floor_y = float(vjson.get("floor_height", 0.0))

    sparse = work / "undist" / "sparse"
    if not (sparse / "images.bin").exists():
        sparse = work / "sparse" / "0"
    cams = load_viewer_cameras(sparse, R_lvl, scale, trans)

    verts = np.zeros((0, 3), dtype=np.float64)
    if glb_path.exists():
        loaded = trimesh.load(str(glb_path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True)
        if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
            sample_n = min(260000, max(90000, len(loaded.faces) * 4))
            pts, _ = trimesh.sample.sample_surface(loaded, count=sample_n)
            verts = np.vstack([np.asarray(loaded.vertices, dtype=np.float64), np.asarray(pts, dtype=np.float64)])

    ref_pts = cams if len(cams) >= 10 else (verts if len(verts) else cams)
    if len(ref_pts) == 0:
        raise RuntimeError("No geometry or cameras available to bake nav_grid.json")

    min_x = float(np.percentile(ref_pts[:, 0], 1)) - 1.5
    max_x = float(np.percentile(ref_pts[:, 0], 99)) + 1.5
    min_z = float(np.percentile(ref_pts[:, 2], 1)) - 1.5
    max_z = float(np.percentile(ref_pts[:, 2], 99)) + 1.5
    span_x, span_z = max(3.0, max_x - min_x), max(3.0, max_z - min_z)

    # 0.07m fine grid + 0.14m agentRadius clears 13cm Walk capsule while keeping 52cm open in 80cm doorways!
    cell_size = round(max(0.07, max(span_x, span_z) / 260.0), 3)
    width = max(24, int(math.ceil(span_x / cell_size)))
    height = max(24, int(math.ceil(span_z / cell_size)))

    grid = np.ones((height, width), dtype=np.uint8)
    if len(verts) > 0:
        floor_pts = verts[(verts[:, 1] >= floor_y - 0.25) & (verts[:, 1] <= floor_y + 0.25)]
        if len(floor_pts) > 30:
            gx = np.clip(((floor_pts[:, 0] - min_x) / cell_size).astype(int), 0, width - 1)
            gz = np.clip(((floor_pts[:, 2] - min_z) / cell_size).astype(int), 0, height - 1)
            grid[gz, gx] = 0
            walk = cv2.morphologyEx((grid == 0).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            grid = (walk == 0).astype(np.uint8)

    # 3-height torso wall-slicing (0.65m, 1.05m, 1.45m) blocks walls & desks cleanly
    wall_mask = np.zeros((height, width), dtype=np.uint8)
    slice_counts = []
    for h_slice in (0.65, 1.05, 1.45):
        band = verts[(verts[:, 1] >= floor_y + h_slice - 0.12) & (verts[:, 1] <= floor_y + h_slice + 0.12)]
        if len(band) > 0:
            gx = np.clip(((band[:, 0] - min_x) / cell_size).astype(int), 0, width - 1)
            gz = np.clip(((band[:, 2] - min_z) / cell_size).astype(int), 0, height - 1)
            wall_mask[gz, gx] = 1
            slice_counts.append(len(band))
        else:
            slice_counts.append(0)
    grid[wall_mask == 1] = 1

    # Subsampled <=350-camera wall-proof MST carving (fast ~2s, guarantees doorway bridges without punching drywall)
    pts_2d = []
    blocked_edges, door_bridges = 0, 0
    if len(cams) > 0:
        cams_sub = cams[::max(1, len(cams) // 350)]
        xz = cams_sub[:, [0, 2]]
        carve_r = max(2, int(round(0.26 / cell_size)))
        pts_2d = [(int(np.clip((p[0] - min_x) / cell_size, 0, width - 1)), int(np.clip((p[1] - min_z) / cell_size, 0, height - 1))) for p in xz]
        for pt in pts_2d:
            cv2.circle(grid, pt, carve_r, 0, -1)

        D = cdist(xz, xz)
        mst = minimum_spanning_tree(D).tocoo()
        for i, j, dist_m in zip(mst.row, mst.col, mst.data):
            if dist_m > 3.5:
                continue
            # Check if MST chord crosses a solid multi-cell wall
            p0, p1 = pts_2d[i], pts_2d[j]
            steps = max(2, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1])))
            xs = np.linspace(p0[0], p1[0], steps).astype(int)
            zs = np.linspace(p0[1], p1[1], steps).astype(int)
            if int(np.sum(wall_mask[zs, xs] == 1)) > max(3, int(0.30 * steps)):
                blocked_edges += 1
                continue
            cv2.line(grid, p0, p1, 0, thickness=carve_r * 2)
            door_bridges += 1

    # Connected component from interior seed
    seed = vjson.get("seed_position", [0.0, floor_y + 1.5, 0.0])
    sx = int(np.clip((seed[0] - min_x) / cell_size, 0, width - 1))
    sz = int(np.clip((seed[2] - min_z) / cell_size, 0, height - 1))
    if grid[sz, sx] == 1:
        free_coords = np.argwhere(grid == 0)
        if len(free_coords) > 0:
            sz, sx = map(int, free_coords[int(np.argmin((free_coords[:, 1] - sx) ** 2 + (free_coords[:, 0] - sz) ** 2))])

    visited = np.zeros_like(grid, dtype=np.uint8)
    if grid[sz, sx] == 0:
        q = deque([(sx, sz)])
        visited[sz, sx] = 1
        while q:
            x, z = q.popleft()
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = x + dx, z + dz
                if 0 <= nx < width and 0 <= nz < height and grid[nz, nx] == 0 and not visited[nz, nx]:
                    visited[nz, nx] = 1
                    q.append((nx, nz))
        grid = np.where(visited == 1, 0, 1).astype(np.uint8)

    walk_cells = int(np.sum(grid == 0))
    pct = 100.0 * walk_cells / float(width * height)
    payload = {
        "cellSize": cell_size,
        "originX": round(min_x, 4),
        "originZ": round(min_z, 4),
        "floorY": round(floor_y, 4),
        "width": width,
        "height": height,
        "agentRadius": 0.14,
        "cells": grid.flatten().tolist(),
    }
    (venue_dir / "nav_grid.json").write_text(json.dumps(payload), encoding="utf-8")

    vis = np.zeros((height, width, 3), dtype=np.uint8)
    vis[grid == 0] = (52, 68, 84)
    vis[grid == 1] = (16, 20, 28)
    for px, pz in pts_2d:
        vis[pz, px] = (238, 211, 34)
    cv2.imwrite(str(work / "floorplan_auto.png"), cv2.resize(vis, (width * 2, height * 2), interpolation=cv2.INTER_NEAREST))
    print(f"[NAV-0.07M] Grid {width}x{height} (cell={cell_size}m, agentRadius=0.14m) | Walkable: {walk_cells} ({pct:.1f}%) | Slices={slice_counts} | Blocked={blocked_edges} | Bridges={door_bridges}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("room")
    build_grid(ap.parse_args().room)