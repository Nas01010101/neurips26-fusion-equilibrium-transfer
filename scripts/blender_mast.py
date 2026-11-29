# Builds the MAST hardware for the zoom page (docs/zoom.html) in Blender and exports it as glTF binary,
# stored base64 in docs/figures/mast_glb.json because the artifact host does not serve .glb files.
# Run headless:  Blender -b --python scripts/blender_mast.py -- [preview.png]
#
# Sources (numbered as on the zoom page):
#   [1] Gryaznevich 2005: vessel 4.0 m across, 4.4 m tall, PF coils inside it.
#   [2] McClements & Hole 2012: N = 12 rectangular TF coils, outer legs at R = 2.09 m.
#   [6] Morris 1998 (Europhysics News 29, 233): centre rod of 24 wedge-shaped conductors.
#   [7] Sykes et al. 1999 (IAEA FEC, OV4/1): PF coils sit in conducting coil cases inside the vessel.
#   Coil boxes: docs/figures/shot_replay.json (the challenge's conductor boxes). Column face R = 0.20 m
#   (src/fusion_eq/mast.py, WALL_R).
# Drawn, not from drawings: case wall 6 mm, conductor pitch 12.5 mm, tile size, limb and arm
# cross-sections, rod radius, crown height, vessel wall thickness. No ports are drawn.
#
# Axes: the page puts (R, Z, phi) at three.js (R cos phi, Z, R sin phi). The glTF exporter maps Blender
# (x, y, z) to (x, z, -y), so Blender gets (R cos phi, -R sin phi, Z).
import base64
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures", "mast_glb.json")
GLB = os.path.join(os.environ.get("TMPDIR", "/tmp"), "mast.glb")
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = ARGS[0] if ARGS else None
TEX_DIR = os.path.join(os.environ.get("TMPDIR", "/tmp"), "mast_tex")
SPAN = 1.5 * math.pi
PITCH, CASE = 0.0125, 0.006  # drawn conductor pitch and case wall, metres
COLUMN = (0.182, 0.20, 1.62)  # tile back, tile face, half height
VESSEL = (2.0, 2.02, 2.2)  # wall inner, outer, half height
RL, RC = 2.09, 0.19  # return-limb radius [2], crown radius (drawn)


def P(R, Z, phi):
    return (R * math.cos(phi), -R * math.sin(phi), Z)


# ---------------------------------------------------------------- textures and materials
def normal_tex(name, kind, size=256, strength=2.0, seed=1):
    """Tileable normal map: brushed steel (streaks along u) or grain (graphite, cast copper)."""
    rng = np.random.default_rng(seed)
    h = rng.random((size, size))
    if kind == "brushed":
        k = 48
        c = np.cumsum(np.concatenate([h, h[:, :k]], 1), 1)
        h = (c[:, k:] - c[:, :-k]) / k + 0.35 * rng.random((size, 1))
    else:
        for ax in (0, 1):
            h = (h + np.roll(h, 1, ax) + np.roll(h, -1, ax)) / 3
    h = (h - h.min()) / (np.ptp(h) + 1e-9)
    dx, dy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
    n = np.stack([-strength * dx, -strength * dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rgba = np.concatenate([(n + 1) / 2, np.ones((size, size, 1))], -1).astype(np.float32)
    img = bpy.data.images.new(name, size, size)
    img.pixels.foreach_set(rgba.ravel())
    os.makedirs(TEX_DIR, exist_ok=True)
    img.filepath_raw = os.path.join(TEX_DIR, name + ".png")
    img.file_format = "PNG"
    img.save()
    img.colorspace_settings.name = "Non-Color"
    return img


def material(name, color, metal, rough, nmap=None, nstrength=0.6):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.use_nodes: m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if nmap is not None:
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = nmap
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = nstrength
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    return m


# ---------------------------------------------------------------- geometry builders
class Part:
    """Vertices, faces and per-corner UVs for one exported object (one material)."""

    def __init__(self, name, mat):
        self.name, self.mat, self.v, self.f, self.uv = name, mat, [], [], []

    def face(self, idx, uvs):
        self.f.append(idx); self.uv.append(uvs)

    def revolve(self, prof, phi0=0.0, phi1=SPAN, uv_scale=1.0, caps=True):
        """Sweep a closed (R, Z) loop over phi0..phi1 and close both cut ends."""
        m, base = len(prof), len(self.v)
        rmax = max(r for r, _ in prof)
        # facet angle from a 0.8 mm chord tolerance; smooth shading hides the rest
        n = max(2, math.ceil((phi1 - phi0) / (2 * math.acos(1 - 0.0008 / max(rmax, 0.01)))))
        for i in range(n + 1):
            phi = phi0 + (phi1 - phi0) * i / n
            self.v += [P(r, z, phi) for r, z in prof]
        s = [0.0]
        for k in range(m):
            (r0, z0), (r1, z1) = prof[k], prof[(k + 1) % m]
            s.append(s[-1] + math.hypot(r1 - r0, z1 - z0))
        for i in range(n):
            u0 = rmax * (phi0 + (phi1 - phi0) * i / n) / uv_scale
            u1 = rmax * (phi0 + (phi1 - phi0) * (i + 1) / n) / uv_scale
            for k in range(m):
                a, b = base + i * m + k, base + i * m + (k + 1) % m
                self.face([a, b, b + m, a + m], [(u0, s[k] / uv_scale), (u0, s[k + 1] / uv_scale),
                                                  (u1, s[k + 1] / uv_scale), (u1, s[k] / uv_scale)])
        if caps:
            for i in (0, n):
                idx = [base + i * m + k for k in range(m)]
                self.face(idx, [(r / uv_scale, z / uv_scale) for r, z in prof])

    def box(self, c, axes, half, uv_scale=1.0):
        """Box at centre c with orthonormal axes (u, v, n) and half sizes."""
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corners.append(tuple(c[j] + sx * half[0] * axes[0][j] + sy * half[1] * axes[1][j]
                                         + sz * half[2] * axes[2][j] for j in range(3)))
        base = len(self.v); self.v += corners
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for q in quads:
            self.face([base + j for j in q], [(0, 0), (1 / uv_scale, 0), (1 / uv_scale, 1 / uv_scale), (0, 1 / uv_scale)])

    def quad(self, c, eu, ev, hu, hv):
        """Flat rectangle at c spanning +-hu along eu and +-hv along ev."""
        base = len(self.v)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            self.v.append(tuple(c[j] + su * hu * eu[j] + sv * hv * ev[j] for j in range(3)))
        self.face([base, base + 1, base + 2, base + 3], [(0, 0), (1, 0), (1, 1), (0, 1)])

    def build(self, coll, sharp_deg=40):
        me = bpy.data.meshes.new(self.name)
        me.from_pydata(self.v, [], self.f)
        lay = me.uv_layers.new(name="UVMap")
        uv = [c for f in self.uv for c in f]
        lay.data.foreach_set("uv", [x for c in uv for x in c])
        bm = bmesh.new(); bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me); bm.free()
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(sharp_deg))
        me.materials.append(self.mat)
        ob = bpy.data.objects.new(self.name, me)
        coll.objects.link(ob)
        return ob


def rrect(r0, z0, r1, z1, rad, seg=3):
    """Rounded rectangle in (R, Z), counter-clockwise."""
    pts = []
    for cr, cz, a0 in ((r1 - rad, z0 + rad, -90), (r1 - rad, z1 - rad, 0), (r0 + rad, z1 - rad, 90), (r0 + rad, z0 + rad, 180)):
        for j in range(seg + 1):
            a = math.radians(a0 + 90 * j / seg)
            pts.append((cr + rad * math.cos(a), cz + rad * math.sin(a)))
    return pts


def cut_frames():
    """(phi, radial axis, vertical axis, outward normal) for both cut planes."""
    out = []
    for phi, sgn in ((0.0, -1), (SPAN, 1)):
        eR = (math.cos(phi), -math.sin(phi), 0.0)
        ephi = (-math.sin(phi), -math.cos(phi), 0.0)
        out.append((phi, eR, (0.0, 0.0, 1.0), tuple(sgn * x for x in ephi)))
    return out


def conductor_face(pad, cu, box, pitch=PITCH):
    """Cut end of a wound coil: an epoxy pad with a copper conductor in each cell."""
    r0, z0, r1, z1 = box
    nr, nz = max(1, round((r1 - r0) / pitch)), max(1, round((z1 - z0) / pitch))
    dr, dz = (r1 - r0) / nr, (z1 - z0) / nz
    for phi, eR, eZ, n in cut_frames():
        at = lambda R, Z, t: tuple(R * eR[j] + Z * eZ[j] + t * n[j] for j in range(3))
        pad.quad(at((r0 + r1) / 2, (z0 + z1) / 2, 0.0006), eR, eZ, (r1 - r0) / 2, (z1 - z0) / 2)
        for i in range(nr):
            for k in range(nz):
                cu.quad(at(r0 + (i + 0.5) * dr, z0 + (k + 0.5) * dz, 0.0012), eR, eZ, dr / 2 - 0.0013, dz / 2 - 0.0013)


# ---------------------------------------------------------------- the machine
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coll = bpy.context.scene.collection
    brushed, grain = normal_tex("brushed", "brushed", seed=3), normal_tex("grain", "grain", strength=4.0, seed=4)
    M = dict(
        steel=material("stainless", (0.55, 0.56, 0.57), 1.0, 0.34, brushed, 0.35),
        case=material("coil_case", (0.60, 0.60, 0.61), 1.0, 0.28, brushed, 0.25),
        copper=material("copper", (0.93, 0.56, 0.40), 1.0, 0.30, grain, 0.15),
        limb=material("copper_bar", (0.80, 0.46, 0.30), 1.0, 0.40, grain, 0.2),
        epoxy=material("glass_epoxy", (0.40, 0.25, 0.07), 0.0, 0.45),
        wrap=material("solenoid_wrap", (0.10, 0.085, 0.06), 0.0, 0.55, grain, 0.3),
        graphite=material("graphite", (0.040, 0.040, 0.044), 0.0, 0.78, grain, 0.8),
    )
    D = json.load(open(os.path.join(ROOT, "docs", "figures", "shot_replay.json")))
    parts = []

    # PF coils in steel cases [7]; each cut end shows the conductor pack.
    pad, cu = Part("pf_cut_epoxy", M["epoxy"]), Part("pf_cut_copper", M["copper"])
    for name, b in D["coils"].items():
        if name == "sol":
            continue
        r0, z0, r1, z1 = b
        p = Part("coil_" + name, M["case"])
        p.revolve(rrect(r0 - CASE, z0 - CASE, r1 + CASE, z1 + CASE, 0.008, 2), uv_scale=0.4)
        parts.append(p)
        conductor_face(pad, cu, b)
    # Solenoid: epoxy-impregnated winding on the rod, no case.
    r0, z0, r1, z1 = D["coils"]["sol"]
    sol = Part("solenoid", M["wrap"]); sol.revolve(rrect(r0, z0, r1, z1, 0.004), uv_scale=0.3)
    conductor_face(pad, cu, D["coils"]["sol"])
    parts += [sol, pad, cu]

    # Centre rod: 24 copper wedges [6], 18 of them inside the drawn span; crowns at both ends.
    rod = Part("centre_rod", M["copper"])
    for k in range(24):
        a, b = k * 2 * math.pi / 24 + 0.006, (k + 1) * 2 * math.pi / 24 - 0.006
        if b <= SPAN + 1e-9:
            rod.revolve(rrect(0.02, -2.30, 0.105, 2.30, 0.003), a, b, uv_scale=0.2)
    for s in (1, -1):
        z = sorted((s * 2.24, s * 2.50))
        rod.revolve(rrect(0.0, z[0], RC, z[1], 0.01), uv_scale=0.3)
    parts.append(rod)

    # Centre tube (stainless, vacuum boundary) and the graphite armour tiles on it.
    tube = Part("centre_tube", M["steel"])
    tube.revolve(rrect(0.170, -VESSEL[2], COLUMN[0], VESSEL[2], 0.002), uv_scale=0.4)
    tiles = Part("column_tiles", M["graphite"])
    rows, cols, gap = 16, 24, 0.0025
    for i in range(rows):
        z0 = -COLUMN[2] + 2 * COLUMN[2] * i / rows
        for k in range(cols):
            a = k * 2 * math.pi / cols + gap / COLUMN[1]
            b = (k + 1) * 2 * math.pi / cols - gap / COLUMN[1]
            if b <= SPAN + 1e-9:
                tiles.revolve(rrect(COLUMN[0], z0 + gap, COLUMN[1], z0 + 2 * COLUMN[2] / rows - gap, 0.002, 1), a, b, uv_scale=0.1)
    parts += [tube, tiles]

    # Vessel wall and end plates [1], cut open over the same span.
    wall = Part("vessel_wall", M["steel"])
    wall.revolve(rrect(VESSEL[0], -VESSEL[2], VESSEL[1], VESSEL[2], 0.004), uv_scale=0.6)
    plates = Part("vessel_plates", M["steel"])
    for s in (1, -1):
        z = sorted((s * VESSEL[2], s * (VESSEL[2] + 0.03)))
        plates.revolve(rrect(COLUMN[0], z[0], VESSEL[1], z[1], 0.004), uv_scale=0.6)
    parts += [wall, plates]

    # TF return limbs [2]: vertical leg at R = 2.09 m and radial arms over the end plates to the crowns.
    limbs = Part("tf_limbs", M["limb"])
    for k in range(12):
        phi = (k + 0.5) * math.pi / 6
        if phi > SPAN:
            continue
        eR, ephi = (math.cos(phi), -math.sin(phi), 0.0), (-math.sin(phi), -math.cos(phi), 0.0)
        ax = (eR, ephi, (0.0, 0.0, 1.0))
        limbs.box(P(RL, 0.0, phi), ax, (0.05, 0.08, 2.50), 0.3)
        for s in (1, -1):
            limbs.box(P((RL + RC) / 2, s * 2.44, phi), ax, ((RL - RC) / 2 + 0.05, 0.08, 0.06), 0.3)
    parts.append(limbs)

    return {p.name: p.build(coll) for p in parts}


def preview(path):
    sc = bpy.context.scene
    world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.03, 0.035, 0.045, 1); bg.inputs["Strength"].default_value = 1.0
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam)
    cam.location = (6.2, 6.2, 3.0)
    cam.rotation_euler = (math.radians(70), 0, math.radians(135))
    cam.data.lens = 32
    sc.camera = cam
    for loc, e in (((5, 2, 7), 600), ((-3, 6, 2), 250), ((2, 3, 0.3), 120)):
        l = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA")); l.data.energy = e; l.data.size = 3
        l.location = loc; sc.collection.objects.link(l)
        d = [-x for x in loc]
        l.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0, math.atan2(d[1], d[0]) + math.pi / 2)
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = 48, True
    sc.render.resolution_x, sc.render.resolution_y = 1280, 800
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    obs = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=GLB, export_format="GLB", export_yup=True, export_apply=True,
                              export_cameras=False, export_lights=False)
    with open(GLB, "rb") as f, open(OUT, "w") as g:
        json.dump({"glb": base64.b64encode(f.read()).decode()}, g)
    nv = sum(len(o.data.vertices) for o in obs.values())
    for k, o in sorted(obs.items(), key=lambda kv: -len(kv[1].data.vertices))[:6]:
        print(f"  {k}: {len(o.data.vertices)} vertices")
    print(f"wrote {OUT}: {os.path.getsize(OUT) / 1e6:.2f} MB, {len(obs)} objects, {nv} vertices")
    if PREVIEW:
        preview(PREVIEW)
        print("preview", PREVIEW)
