import argparse, json, math, random, struct, sys, urllib.request
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent.parent
ASSET_CACHE = ROOT / "pipeline" / "assets_cc0"
OUT_WORK = ROOT / "pipeline" / "work" / "villa_2story_water"


def fetch_polyhaven(asset_id: str, kind: str, target_dir: Path) -> dict[str, Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    try:
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{asset_id}", headers={"User-Agent": "NammaSpace/6.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        if kind == "hdri":
            dst = target_dir / f"{asset_id}_2k.exr"
            if not dst.exists():
                urllib.request.urlretrieve(data["hdri"]["2k"]["exr"]["url"], dst)
            out["hdri"] = dst
        elif kind == "model":
            # Free CC0 GLTF/GLB 3D furniture & plant models from Poly Haven
            if "gltf" in data and "2k" in data["gltf"]:
                gltf_info = data["gltf"]["2k"]["gltf"]
                dst = target_dir / f"{asset_id}.gltf"
                if not dst.exists():
                    urllib.request.urlretrieve(gltf_info["url"], dst)
                    for rel, meta in (gltf_info.get("include") or {}).items():
                        sub = target_dir / rel
                        sub.parent.mkdir(parents=True, exist_ok=True)
                        if not sub.exists():
                            urllib.request.urlretrieve(meta["url"], sub)
                out["gltf"] = dst
        else:
            for ch in ("Diffuse", "Rough"):
                if ch in data and "2k" in data[ch]:
                    fmt = "jpg" if "jpg" in data[ch]["2k"] else next(iter(data[ch]["2k"].keys()))
                    dst = target_dir / f"{asset_id}_{ch}.{fmt}"
                    if not dst.exists():
                        urllib.request.urlretrieve(data[ch]["2k"][fmt]["url"], dst)
                    out[ch] = dst
    except Exception as e:
        print(f"[CC0-FALLBACK] {asset_id}: {e}")
    return out


def place_gltf(asset_id: str, loc, rot_z=0.0, scale=1.0) -> bool:
    info = fetch_polyhaven(asset_id, "model", ASSET_CACHE / "models" / asset_id)
    if "gltf" not in info:
        return False
    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=str(info["gltf"]))
        added = [o for o in bpy.data.objects if o not in before]
        roots = [o for o in added if o.parent is None]
        for r in roots:
            r.location = (r.location.x + loc[0], r.location.y + loc[1], r.location.z + loc[2])
            r.rotation_euler.z += rot_z
            r.scale = (r.scale.x * scale, r.scale.y * scale, r.scale.z * scale)
        return len(added) > 0
    except Exception as e:
        print(f"[GLTF-SKIP] {asset_id}: {e}")
        return False


def make_mat(name, rgb, rough=0.45, metal=0.0, maps=None, uv_scale=1.0, emit=None, trans=0.0, ior=1.45, bump=0.0):
    m = bpy.data.materials.new(name=name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "IOR" in bsdf.inputs: bsdf.inputs["IOR"].default_value = ior
    if trans > 0 and "Transmission Weight" in bsdf.inputs: bsdf.inputs["Transmission Weight"].default_value = trans
    if emit is not None:
        if "Emission Color" in bsdf.inputs: bsdf.inputs["Emission Color"].default_value = (*emit[0], 1.0)
        if "Emission Strength" in bsdf.inputs: bsdf.inputs["Emission Strength"].default_value = emit[1]
    if maps:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        if "Diffuse" in maps:
            im = nt.nodes.new("ShaderNodeTexImage")
            im.image = bpy.data.images.load(str(maps["Diffuse"]), check_existing=True)
            im.projection = "BOX"; im.projection_blend = 0.2
            nt.links.new(mp.outputs["Vector"], im.inputs["Vector"]); nt.links.new(im.outputs["Color"], bsdf.inputs["Base Color"])
        if "Rough" in maps:
            im = nt.nodes.new("ShaderNodeTexImage")
            im.image = bpy.data.images.load(str(maps["Rough"]), check_existing=True)
            im.image.colorspace_settings.name = "Non-Color"
            im.projection = "BOX"; im.projection_blend = 0.2
            nt.links.new(mp.outputs["Vector"], im.inputs["Vector"]); nt.links.new(im.outputs["Color"], bsdf.inputs["Roughness"])
    elif bump > 0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 18.0 * uv_scale; ns.inputs["Detail"].default_value = 6.0
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump; bp.inputs["Distance"].default_value = 0.015
        nt.links.new(tc.outputs["Object"], ns.inputs["Vector"]); nt.links.new(ns.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def box(name, loc, size, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object; o.name = name; o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    return o


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for b in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = b; prefs.get_devices()
                if any(d.type != "CPU" for d in prefs.devices):
                    for d in prefs.devices: d.use = (d.type != "CPU")
                    sc.cycles.device = "GPU"; print(f"[CYCLES] GPU active ({b})"); break
            except Exception:
                continue
    except Exception:
        pass

    oak_m = fetch_polyhaven("herringbone_parquet", "tex", ASSET_CACHE / "oak")
    pla_m = fetch_polyhaven("plastered_wall_02", "tex", ASSET_CACHE / "plaster")
    sto_m = fetch_polyhaven("limestone_tiles", "tex", ASSET_CACHE / "stone")
    sla_m = fetch_polyhaven("dark_brick_wall", "tex", ASSET_CACHE / "slate")
    grs_m = fetch_polyhaven("coast_sand_rocks_02", "tex", ASSET_CACHE / "garden")
    hdr_m = fetch_polyhaven("kloofendal_48d_partly_cloudy_puresky", "hdri", ASSET_CACHE / "hdri")

    w = bpy.data.worlds.new("SkyWorld"); sc.world = w; w.use_nodes = True
    wnt = w.node_tree; wnt.nodes.clear()
    wo, wb = wnt.nodes.new("ShaderNodeOutputWorld"), wnt.nodes.new("ShaderNodeBackground")
    if "hdri" in hdr_m:
        env = wnt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(str(hdr_m["hdri"]))
        wnt.links.new(env.outputs["Color"], wb.inputs["Color"]); wb.inputs["Strength"].default_value = 1.15
    else:
        wb.inputs["Color"].default_value = (0.55, 0.72, 0.95, 1.0); wb.inputs["Strength"].default_value = 1.2
    wnt.links.new(wb.outputs["Background"], wo.inputs["Surface"])

    m_oak = make_mat("OakFloor", (0.52, 0.36, 0.21), 0.48, maps=oak_m, uv_scale=0.35)
    m_plaster = make_mat("Plaster", (0.86, 0.84, 0.79), 0.75, maps=pla_m, uv_scale=0.35, bump=0.06)
    m_ceil = make_mat("MatteCeiling", (0.93, 0.92, 0.90), 0.82, uv_scale=1.2, bump=0.05)
    m_stone = make_mat("PatioStone", (0.76, 0.73, 0.67), 0.62, maps=sto_m, uv_scale=0.30)
    m_slate = make_mat("SlateWall", (0.14, 0.15, 0.16), 0.68, maps=sla_m, uv_scale=0.45)
    m_frame = make_mat("DarkFrame", (0.05, 0.05, 0.06), 0.35, metal=0.85)
    m_glass = make_mat("Glass", (0.92, 0.97, 0.98), 0.04, trans=0.90, ior=1.50)
    m_led = make_mat("WarmLED", (1.0, 0.92, 0.78), 0.2, emit=((1.0, 0.91, 0.76), 7.0))
    m_sofa = make_mat("Fabric", (0.84, 0.80, 0.74), 0.88, uv_scale=2.5, bump=0.12)
    m_rug = make_mat("Rug", (0.72, 0.68, 0.62), 0.95, uv_scale=3.0, bump=0.18)
    m_leaf = make_mat("Foliage", (0.12, 0.28, 0.10), 0.62, uv_scale=1.8, bump=0.20)
    m_lawn = make_mat("Lawn", (0.18, 0.34, 0.13), 0.88, maps=grs_m, uv_scale=0.45)
    m_ptile = make_mat("PoolTile", (0.10, 0.42, 0.52), 0.32, uv_scale=2.0, bump=0.08)
    m_pbed = make_mat("PondBed", (0.16, 0.18, 0.12), 0.78, uv_scale=2.2, bump=0.25)
    m_pool = make_mat("PoolWater", (0.55, 0.86, 0.92), 0.08, trans=0.80, ior=1.333, uv_scale=0.5, bump=0.06)
    m_pond = make_mat("PondWater", (0.30, 0.48, 0.36), 0.10, trans=0.72, ior=1.333, uv_scale=0.7, bump=0.08)

    # Floors, Patio, Garden
    box("Floor1_Oak", (0.0, -0.5, -0.10), (13.0, 9.0, 0.20), m_oak)
    box("Patio_Deck", (0.0, 7.2, -0.12), (14.6, 6.6, 0.24), m_stone)
    box("Lawn_L", (-7.6, 7.5, -0.18), (4.2, 16.0, 0.20), m_lawn)
    box("Lawn_R", (7.6, 7.5, -0.18), (4.2, 16.0, 0.20), m_lawn)
    box("Lawn_B", (0.0, 13.6, -0.18), (19.4, 5.2, 0.20), m_lawn)

    # Walls & Wide Open Sliding Glass Doors
    box("Wall_N", (0.0, -5.0, 3.1), (13.2, 0.30, 6.4), m_plaster)
    box("Wall_W", (-6.5, -0.5, 3.1), (0.30, 9.2, 6.4), m_plaster)
    box("Wall_E", (6.5, -0.5, 3.1), (0.30, 9.2, 6.4), m_plaster)
    box("Front_W", (-5.25, 4.0, 3.1), (2.5, 0.30, 6.4), m_plaster)
    box("Front_E", (5.25, 4.0, 3.1), (2.5, 0.30, 6.4), m_plaster)
    box("Front_Beam", (0.0, 4.0, 3.05), (8.2, 0.30, 0.45), m_plaster)
    box("Door_Track", (0.0, 4.0, 2.80), (8.0, 0.14, 0.08), m_frame)
    box("Door_Glass_L", (-3.1, 4.0, 1.40), (1.8, 0.04, 2.75), m_glass)
    box("Door_Glass_R", (3.1, 4.0, 1.40), (1.8, 0.04, 2.75), m_glass)

    # Floor 2 Gallery, Suites & Cantilevered Glass Balcony
    box("F2_Gallery", (0.0, -3.0, 3.10), (13.0, 4.0, 0.24), m_oak)
    box("F2_West", (-4.8, 1.5, 3.10), (3.4, 5.0, 0.24), m_oak)
    box("F2_East", (5.1, 1.5, 3.10), (2.8, 5.0, 0.24), m_oak)
    box("F2_Balcony", (0.0, 5.1, 3.10), (12.8, 2.4, 0.22), m_stone)
    box("Balcony_Rail_F", (0.0, 6.22, 3.72), (12.6, 0.04, 1.05), m_glass)
    box("Balcony_Rail_W", (-6.3, 5.1, 3.72), (0.04, 2.24, 1.05), m_glass)
    box("Balcony_Rail_E", (6.3, 5.1, 3.72), (0.04, 2.24, 1.05), m_glass)
    box("Balcony_Cap", (0.0, 6.22, 4.26), (12.68, 0.07, 0.05), m_oak)
    box("Atrium_Glass", (0.3, -1.0, 3.72), (6.6, 0.04, 1.02), m_glass)
    box("Atrium_Cap", (0.3, -1.0, 4.24), (6.65, 0.07, 0.05), m_oak)
    box("F2_Glass_L", (-3.8, 4.0, 4.65), (3.4, 0.05, 2.90), m_glass)
    box("F2_Glass_R", (3.8, 4.0, 4.65), (3.4, 0.05, 2.90), m_glass)

    # Solid Ceilings + Warm LED Coves
    box("Roof_Ceiling", (0.0, 0.5, 6.25), (14.4, 12.2, 0.30), m_ceil)
    box("LED_Cove_N", (0.0, -4.4, 6.08), (11.6, 0.14, 0.04), m_led)
    box("LED_Cove_S", (0.0, 3.5, 6.08), (11.6, 0.14, 0.04), m_led)
    box("LED_Cove_L1", (0.0, -3.0, 2.96), (11.2, 0.12, 0.03), m_led)

    # 16-Step Oak & Glass Staircase
    for i in range(16):
        box(f"Stair_{i+1:02d}", (-2.35, 2.0 - i * 0.28, (i + 1) * 0.20 - 0.04), (1.35, 0.32, 0.08), m_oak)
    box("Stair_Glass", (-1.66, -0.2, 2.15), (0.04, 4.8, 1.35), m_glass)

    # Interiors: real CC0 Poly Haven 3D furniture & plants with graceful fallback
    box("Fireplace", (5.95, 0.2, 3.1), (0.85, 2.4, 6.1), m_slate)
    box("Fire_Glow", (5.50, 0.2, 0.65), (0.12, 1.2, 0.35), m_led)
    box("Rug", (1.3, 0.6, 0.015), (4.2, 3.2, 0.03), m_rug)
    if not place_gltf("sofa_03", (1.3, -0.6, 0.02), rot_z=0.0, scale=1.15):
        box("Sofa_Base", (1.3, -0.6, 0.24), (3.2, 1.0, 0.44), m_sofa)
        box("Sofa_Back", (1.3, -1.0, 0.60), (3.2, 0.22, 0.52), m_sofa)
    if not place_gltf("CoffeeTable_01", (1.5, 0.85, 0.02), rot_z=0.0, scale=1.1):
        box("Coffee_Table", (1.5, 0.85, 0.22), (1.4, 0.8, 0.38), m_oak)
    place_gltf("ArmChair_01", (3.6, 0.8, 0.02), rot_z=-1.2, scale=1.05)
    place_gltf("potted_plant_04", (4.8, 2.6, 0.02), rot_z=0.4, scale=1.35)
    place_gltf("potted_plant_04", (-4.8, 5.2, 3.22), rot_z=1.1, scale=1.25)
    box("Kitchen_Island", (2.8, -3.3, 0.46), (3.2, 1.1, 0.92), m_stone)
    box("Kitchen_Cab", (2.8, -4.65, 1.35), (4.6, 0.65, 2.70), m_oak)
    box("Patio_Table", (3.2, 6.2, 0.38), (2.2, 1.05, 0.74), m_oak)
    box("Master_Bed_F2", (-4.8, 0.5, 3.45), (2.1, 2.3, 0.52), m_sofa)

    # Infinity Pool + Stone Koi Pond
    box("Pool_Floor", (3.35, 10.2, -0.85), (5.7, 4.0, 0.16), m_ptile)
    box("Pool_Rim_N", (3.35, 8.12, -0.02), (6.1, 0.24, 0.12), m_stone)
    box("Pool_Rim_S", (3.35, 12.28, -0.02), (6.1, 0.24, 0.12), m_stone)
    box("Pool_Rim_W", (0.42, 10.2, -0.02), (0.24, 4.4, 0.12), m_stone)
    box("Pool_Rim_E", (6.28, 10.2, -0.02), (0.24, 4.4, 0.12), m_stone)
    box("Pool_Water", (3.35, 10.2, -0.08), (5.68, 3.98, 0.04), m_pool)

    box("Pond_Bed", (-3.3, 10.2, -0.55), (5.0, 3.6, 0.14), m_pbed)
    box("Pond_Water", (-3.3, 10.2, -0.10), (4.9, 3.5, 0.04), m_pond)
    rng = random.Random(42)
    for k in range(28):
        a = 2 * math.pi * k / 28
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rng.uniform(0.18, 0.34),
            location=(-3.3 + 2.55 * math.cos(a) + rng.uniform(-0.15, 0.15), 10.2 + 1.85 * math.sin(a) + rng.uniform(-0.15, 0.15), -0.05))
        rk = bpy.context.active_object; rk.scale = (1.2, 0.9, 0.55); rk.data.materials.append(m_stone)

    # Garden Perimeter Walls & Greenery
    box("Garden_S", (0.0, 15.8, 1.15), (19.4, 0.28, 2.5), m_plaster)
    box("Garden_W", (-9.6, 5.5, 1.15), (0.28, 21.0, 2.5), m_plaster)
    box("Garden_E", (9.6, 5.5, 1.15), (0.28, 21.0, 2.5), m_plaster)
    for tx, ty, rad, h in [(-8.0, 9.5, 1.4, 4.2), (-7.8, 13.8, 1.6, 4.8), (8.2, 9.2, 1.3, 3.9), (8.0, 14.0, 1.7, 5.1)]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.16, depth=h * 0.65, location=(tx, ty, h * 0.32))
        bpy.context.active_object.data.materials.append(m_oak)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=rad, location=(tx, ty, h * 0.72))
        bpy.context.active_object.data.materials.append(m_leaf)

    for nm, loc, en, sz in [("Fill_L1", (1.2, 0.5, 5.6), 420.0, 4.0), ("Fill_Kit", (2.5, -3.2, 2.85), 240.0, 2.5), ("Fill_F2", (-1.5, -2.5, 5.8), 280.0, 3.0)]:
        ld = bpy.data.lights.new(nm, type="AREA"); ld.energy = en; ld.size = sz; ld.color = (1.0, 0.95, 0.88)
        lo = bpy.data.objects.new(nm, ld); lo.location = loc; sc.collection.objects.link(lo)


def get_cameras(preview: bool):
    if preview:
        return [
            (Vector((-1.5, 11.5, 2.4)), Vector((0.5, 1.5, 2.4))),
            (Vector((4.8, 3.2, 1.65)), Vector((-1.5, -0.5, 1.8))),
            (Vector((0.8, 0.8, 1.55)), Vector((0.8, 0.4, 5.6))),
            (Vector((-2.35, 1.8, 1.85)), Vector((-2.35, -2.6, 3.6))),
            (Vector((0.2, 5.2, 4.65)), Vector((1.5, 10.2, 0.5))),
            (Vector((-3.0, 7.2, 1.75)), Vector((-1.0, 10.2, -0.1))),
        ]
    poses = []
    def ring(cx, cy, cz, r, n, dzs):
        for i in range(n):
            a = 2 * math.pi * i / n
            p = Vector((cx + r * math.cos(a), cy + r * math.sin(a), cz))
            for dz in dzs:
                poses.append((p, Vector((cx - 0.6 * math.cos(a), cy - 0.6 * math.sin(a), cz + dz))))
    ring(1.2, 0.5, 1.55, 2.8, 20, [0.0, 1.4, -0.9])
    ring(2.2, -3.0, 1.55, 1.8, 16, [0.0, 0.9, -0.8])
    ring(-4.2, -1.8, 1.55, 1.4, 12, [0.0, 0.9, -0.7])
    for i in range(16):
        sy, sz = 2.0 - i * 0.28, (i + 1) * 0.20 + 1.45
        poses.append((Vector((-2.35, sy, sz)), Vector((-2.35, sy - 1.8, sz + 0.2))))
        poses.append((Vector((-2.35, sy, sz)), Vector((1.5, 0.2, sz - 0.5))))
    ring(0.5, -2.8, 4.65, 2.0, 16, [0.0, 0.9, -0.8])
    ring(-4.6, 1.2, 4.65, 1.3, 12, [0.0, 0.7, -0.7])
    for x in (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0):
        poses.append((Vector((x, 5.1, 4.65)), Vector((x * 0.5, 10.2, 0.4))))
        poses.append((Vector((x, 5.1, 4.65)), Vector((x * 0.7, 0.5, 4.5))))
    ring(0.0, 7.2, 1.65, 4.8, 24, [0.3, -0.6, 1.4])
    ring(3.35, 10.2, 1.85, 3.6, 18, [-1.4, 0.2])
    ring(-3.3, 10.2, 1.85, 3.2, 18, [-1.3, 0.3])
    ring(0.0, 11.8, 3.2, 6.8, 18, [-0.8])
    return poses


def write_colmap(work_dir: Path, w: int, h: int, f_px: float, recs: list):
    sp = work_dir / "sparse" / "0"; sp.mkdir(parents=True, exist_ok=True)
    with open(sp / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<IiQQ4d", 1, 1, w, h, f_px, f_px, w / 2.0, h / 2.0))
    flip = Matrix.Diagonal((1.0, -1.0, -1.0))
    with open(sp / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(recs)))
        for idx, fn, mw in recs:
            R = (mw.to_3x3() @ flip).transposed()
            t = -(R @ mw.translation); q = R.to_quaternion()
            f.write(struct.pack("<I4d3dI", idx, q.w, q.x, q.y, q.z, t.x, t.y, t.z, 1))
            f.write(fn.encode("utf-8") + b"\x00" + struct.pack("<Q", 0))
    rng, pts = random.Random(1337), []
    deps = bpy.context.evaluated_depsgraph_get()
    for o in bpy.context.scene.objects:
        if o.type != "MESH": continue
        eo = o.evaluated_get(deps); me = eo.to_mesh(); me.calc_loop_triangles(); mw = o.matrix_world
        col = (205, 205, 205)
        if o.data.materials and o.data.materials[0] and o.data.materials[0].use_nodes:
            for nd in o.data.materials[0].node_tree.nodes:
                if nd.type == "BSDF_PRINCIPLED":
                    c = nd.inputs["Base Color"].default_value; col = (int(c[0]*255), int(c[1]*255), int(c[2]*255)); break
        for tri in me.loop_triangles:
            v0, v1, v2 = [mw @ me.vertices[vi].co for vi in tri.vertices]
            area = 0.5 * ((v1 - v0).cross(v2 - v0)).length
            for _ in range(max(2, min(400, int(area * 24)))):
                u, v = rng.random(), rng.random()
                if u + v > 1.0: u, v = 1.0 - u, 1.0 - v
                p = v0 + u * (v1 - v0) + v * (v2 - v0)
                pts.append((p.x, p.y, p.z, col[0], col[1], col[2]))
        eo.to_mesh_clear()
    if len(pts) > 95000: pts = rng.sample(pts, 95000)
    with open(sp / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for idx, (x, y, z, r, g, b) in enumerate(pts, 1):
            f.write(struct.pack("<Q3d3BdQ", idx, x, y, z, r, g, b, 0.0, 0))
    print(f"[COLMAP] Exact 0.00px poses ({len(recs)} cams) + {len(pts):,} surface seed pts -> {sp}")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--samples", type=int, default=48)
    args = ap.parse_args(argv)

    build_scene()
    sc = bpy.context.scene
    w, h = (1280, 720) if args.preview else (1600, 1066)
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.image_settings.file_format = "PNG" if args.preview else "JPEG"
    sc.render.image_settings.quality = 94
    sc.cycles.samples = 32 if args.preview else args.samples
    sc.cycles.max_bounces = 6

    cd = bpy.data.cameras.new("Cam"); cd.lens = 24.0; cd.sensor_width = 36.0
    co = bpy.data.objects.new("Cam", cd); sc.collection.objects.link(co); sc.camera = co
    out_dir = (ROOT / "_dataset_previews" / "villa_2story_water_preview") if args.preview else (OUT_WORK / "images")
    out_dir.mkdir(parents=True, exist_ok=True)

    poses = get_cameras(args.preview); recs = []; ext = "png" if args.preview else "jpg"
    for i, (pos, tgt) in enumerate(poses, 1):
        co.location = pos
        co.rotation_euler = (tgt - pos).normalized().to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        fn = f"frame_{i:04d}.{ext}"
        sc.render.filepath = str(out_dir / fn)
        bpy.ops.render.render(write_still=True)
        recs.append((i, fn, co.matrix_world.copy()))
        if i == 1 or i % 20 == 0 or i == len(poses):
            print(f"[RENDER] {i}/{len(poses)} -> {fn}", flush=True)

    if args.preview:
        cards = "".join(f"<div style='background:#111827;padding:10px;border-radius:10px'><div style='color:#38bdf8;font-size:12px;margin-bottom:6px'>{fn}</div><img src='{fn}' style='width:100%;border-radius:6px'></div>" for _, fn, _ in recs)
        (out_dir / "preview.html").write_text(f"<!doctype html><html><body style='background:#05070c;color:#fff;font-family:system-ui;padding:20px'><h2>Blender 5.1 — 2-Story Villa + Balcony + Pool & Pond Preview</h2><div style='display:grid;grid-template-columns:repeat(3,1fr);gap:14px'>{cards}</div></body></html>", encoding="utf-8")
        print(f"[PREVIEW READY] {out_dir / 'preview.html'}")
    else:
        write_colmap(OUT_WORK, w, h, w * (cd.lens / cd.sensor_width), recs)
        print(f"[DONE] Dataset staged at {OUT_WORK}")


if __name__ == "__main__":
    main()