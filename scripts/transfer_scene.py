"""Render both machines on a common metre scale with Blender.

blender -b -P scripts/transfer_scene.py -- /path/to/frames [frame numbers, starting at 0]
Then run scripts/transfer_media.py on the same directory.
"""
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import blender_mast as hardware
from transfer_frames import discharges, mast_slice

FIG = ROOT / "docs/figures"
PHI = np.linspace(0, 1.5 * math.pi, 145)
RIGHT = Vector((-0.77, 0.638, 0)).normalized()
TARGET = RIGHT * 3.85
SOURCE = RIGHT * -3.65


def material(name, rgb, opacity=1.0, emission=0.0, edge=False):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Metallic"].default_value = 0.48 if opacity == 1 else 0.06
    bsdf.inputs["Roughness"].default_value = 0.50 if opacity == 1 else 0.18
    bsdf.inputs["Emission Color"].default_value = (*rgb, 1)
    bsdf.inputs["Emission Strength"].default_value = emission
    bsdf.inputs["Alpha"].default_value = opacity
    if edge:
        # At grazing angles a longer path through the luminous edge makes the rim brighter.
        fresnel = nodes.new("ShaderNodeFresnel")
        mix = nodes.new("ShaderNodeMath")
        mix.operation = "MULTIPLY_ADD"
        mix.inputs[1].default_value = 0.71
        mix.inputs[2].default_value = opacity
        links.new(fresnel.outputs[0], mix.inputs[0])
        links.new(mix.outputs[0], bsdf.inputs["Alpha"])
    return m


def mesh(name, vertices, faces, mat, centre):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.materials.append(mat)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = centre
    return obj


def xyz(r, z, phi):
    return np.stack(np.broadcast_arrays(r * np.cos(phi), -r * np.sin(phi), z), axis=-1)


def stroke(name, paths, width, mat, centre):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.resolution_u = 1
    data.bevel_resolution = 1
    data.bevel_depth = width
    for path in paths:
        spline = data.splines.new("POLY")
        spline.points.add(len(path) - 1)
        coords = np.column_stack((path, np.ones(len(path))))
        spline.points.foreach_set("co", coords.ravel())
    data.materials.append(mat)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = centre
    return obj


def plasma(frame, centre, colors, phase):
    contours = np.asarray(frame["c"]).reshape(len(frame["c"]), -1, 2)
    edge = contours[-1]
    count = len(edge)
    r, z = edge.T
    # Close the mesh at the toroidal seam. Rotation is visible in the travelling
    # surface texture; the axisymmetric equilibrium itself has no preferred azimuth.
    sweep = np.linspace(0, math.tau, len(PHI)-1, endpoint=False)
    grid = xyz(r, z, sweep[:, None])
    faces = [(i*count+j, i*count+(j+1)%count,
              ((i+1)%len(sweep))*count+(j+1)%count, ((i+1)%len(sweep))*count+j)
             for i in range(len(sweep)) for j in range(count)]
    shell = mesh("Plasma boundary", grid.reshape(-1, 3), faces, colors[0], centre)
    shell.data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    # Fine streaks modulate the surface colour between the brighter filament curves.
    for m in colors[3:]:
        shell.data.materials.append(m)
    phi, theta = np.meshgrid(sweep, 2*math.pi*np.arange(count)/count, indexing="ij")
    azimuth = phi - phase
    swirl = 8*theta - 3*azimuth + 1.35*np.sin(2*azimuth + 2*theta) + 0.6*np.cos(5*theta-azimuth)
    value = (0.35*np.sin(swirl) + 0.15*np.sin(2*swirl + 0.8*np.cos(theta)) +
             0.32*np.cos(azimuth-0.5*np.sin(theta)) + 0.15*np.cos(theta-0.6))
    tone = np.clip(np.rint((value+1)*5), 0, 10).astype('i')
    shell.data.polygons.foreach_set("material_index", 1+tone.ravel())
    objects = [shell]
    inner = contours[1]
    core = mesh("Luminous inner flux surface", xyz(*inner.T, sweep[:,None]).reshape(-1,3),
                faces, colors[1], centre)
    core.data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    objects.append(core)
    # Half a poloidal turn per toroidal turn joins each strand to its opposite
    # partner at the seam. The angular drift illustrates rotation, not velocity data.
    closed_sweep = np.r_[sweep, math.tau]
    paths, highlights = [], []
    for k in range(42):
        turns = k/42 + (closed_sweep-phase)/(2*math.tau)
        t = count*(turns + 0.012*np.sin(3*closed_sweep+math.tau*turns-phase))
        j = np.floor(t).astype(int)
        rz = edge[j%count] + (t-j)[:,None]*(edge[(j+1)%count]-edge[j%count])
        rz = frame["axis"] + (rz-frame["axis"])*1.006
        path = xyz(*rz.T, closed_sweep)
        paths.append(path)
        if k % 3 == 0:
            angle = closed_sweep - phase - 0.09*k
            visible = np.flatnonzero(np.cos(angle) > 0.82)
            for run in np.split(visible, np.where(np.diff(visible) != 1)[0]+1):
                if len(run) > 1:
                    highlights.append(path[run])
    objects.append(stroke("Surface filaments", paths, 0.004, colors[2], centre))
    objects.append(stroke("Circulating highlights", highlights, 0.014, colors[0], centre))
    # Keep illustration colours on the flux surfaces and the hardware finish neutral.
    for obj in objects:
        obj.visible_diffuse = False
        obj.visible_glossy = False
    return objects


def scene():
    machines = json.loads((FIG/"machines3d.json").read_text())["machines"]
    source, frames = discharges()
    parts = hardware.build()
    steel = material("Brushed steel", (0.76, 0.76, 0.76))
    graphite = material("Graphite", (0.16, 0.16, 0.16))
    winding = material("Grey winding", (0.48, 0.48, 0.48))
    for name, part in parts.items():
        part.location = TARGET
        m = steel
        if name in {"tf_limbs", "centre_rod", "pf_cut_copper"}:
            m = winding
        elif name in {"solenoid", "pf_cut_epoxy", "column_tiles"}:
            m = graphite
        part.data.materials[0] = m
    # DIII-D uses the conductor polygons from the training shot. Retain their original skew.
    seams = []
    for poly in machines[0]["coils"]:
        rz = np.array(poly).reshape(-1,2)
        coil = hardware.Part("DIII-D poloidal-field coil", winding)
        coil.revolve(rz.tolist())
        coil.build(bpy.context.scene.collection).location = SOURCE
        for a,b in zip(rz, np.roll(rz,-1,axis=0)):
            seams.append(xyz(*a, PHI))
            if abs(a[1]-b[1]) > 0.07:
                for t in (0.25,0.50,0.75):
                    seams.append(xyz(*(a+(b-a)*t), PHI))
    stroke("Winding divisions", seams, 0.004, graphite, SOURCE)

    def palette(name, shell, rim, fibre):
        tones = np.linspace(np.array(shell)*0.63, 0.22*np.array(shell)+0.78*np.array(fibre), 11)
        return [material(name+" highlight", 0.55*np.array(fibre)+0.45, 0.90, 2.8),
                material(name+" core", rim, 0.48, 0.9, True),
                material(name+" filament", fibre, 0.65, 1.2),
                *[material(name+f" streak {i}", c, 0.11 + i*0.020, 0.55+i*0.095, True)
                  for i,c in enumerate(tones)]]
    blue = palette("DIII-D", (0.012,0.18,0.72), (0.015,0.22,0.96), (0.12,0.66,1.0))
    violet = palette("MAST", (0.70,0.015,0.22), (0.89,0.012,0.31), (1.0,0.23,0.48))
    sc = bpy.context.scene
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    cam.location = (6.38,7.70,3.1)
    cam.rotation_euler = (-cam.location).to_track_quat("-Z","Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 14.50
    sc.camera = cam
    sc.render.engine = "CYCLES"
    device = os.getenv("TWINEQ_CYCLES_DEVICE")
    if device:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.refresh_devices()
        for d in prefs.devices:
            d.use = d.type == device
        if not any(d.use for d in prefs.devices):
            raise RuntimeError(f"No {device} render device available")
        sc.cycles.device = "GPU"
    sc.cycles.samples = 10
    sc.render.use_persistent_data = True
    sc.cycles.transparent_max_bounces = 16
    sc.cycles.use_denoising = True
    sc.world = bpy.data.worlds.new("White studio")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.85, 0.85, 0.85, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.38
    for pos, power, size in [((1,4,9),1700,6), ((-4,-5,5),2100,5), ((8,-1,1),850,4)]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.shape, lamp.data.size = power, "DISK", size
        lamp.rotation_euler = (-lamp.location).to_track_quat("-Z","Y").to_euler()
    sc.view_settings.view_transform = "AgX"
    sc.render.resolution_x, sc.render.resolution_y = 1500, 630
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    return sc, source, frames, blue, violet


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--")+1:]
    folder = Path(args[0])
    folder.mkdir(parents=True, exist_ok=True)
    sc, source, frames, blue, violet = scene()
    for index in map(int, args[1:] or range(len(source))):
        target = mast_slice(frames, index)
        cycle = math.tau * index / (len(source)-1)
        objs = plasma(source[index], SOURCE, blue, 2*cycle)
        objs += plasma(target, TARGET, violet, 3*cycle)
        sc.render.filepath = str(folder/f"machine-{index:03}.png")
        bpy.ops.render.render(write_still=True)
        for obj in objs:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            else:
                bpy.data.curves.remove(data)
