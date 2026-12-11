"""
blender_synth.py —— 用 Blender 批量渲染「蓝色场地 + 5cm 木块」合成数据集

为什么用合成数据：
    木块是单一物体，实拍 200 张要摆半天；合成能覆盖光照/角度/遮挡/数量，
    和实拍混着训，泛化明显更好。难点是"域差"——所以这里做了随机光照、
    随机相机位姿、曝光漂移，并输出 JPEG 压缩，尽量贴近真实相机。

用法：
    blender -b -P blender_synth.py -- --out ../dataset/synth --count 500
    blender -b -P blender_synth.py -- --out ../dataset/synth --count 50 --res 640 480 --samples 16

参数：
    --out       输出目录（下面建 images/ 和 labels/）
    --count     渲染张数
    --res       分辨率，默认 640 480
    --samples   采样数，EEVEE 里是 TAA，Cycles 里是 path tracing，默认 12
    --fov       水平视场角（度），默认 65，按你 OV3660 镜头实际值调
    --field-x / --field-y   蓝底尺寸（米），默认 0.60 x 0.40
    --seed      随机种子
"""

import bpy
import math
import os
import random
import sys
from mathutils import Vector, Euler
from bpy_extras.object_utils import world_to_camera_view

# ------------------------------------------------------------------ 参数
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []


def arg(name, default, n=1, cast=str):
    if name in argv:
        i = argv.index(name)
        vals = argv[i + 1: i + 1 + n]
        return cast(vals[0]) if n == 1 else [cast(v) for v in vals]
    return default


OUT = arg("--out", "../dataset/synth")
COUNT = arg("--count", 200, cast=int)
RES = arg("--res", [640, 480], n=2, cast=int)
SAMPLES = arg("--samples", 12, cast=int)
SEED = arg("--seed", 7, cast=int)
FOV = arg("--fov", 65.0, cast=float)
FIELD_X = arg("--field-x", 0.60, cast=float)
FIELD_Y = arg("--field-y", 0.40, cast=float)
BLOCK = 0.05                      # 木块边长 5cm

random.seed(SEED)
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)

# ------------------------------------------------------------------ 清场
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def pick_engine():
    for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            scene.render.engine = name
            return name
        except TypeError:
            continue
    return scene.render.engine


ENGINE = pick_engine()
scene.render.resolution_x, scene.render.resolution_y = RES
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 85

if ENGINE.startswith("BLENDER_EEVEE"):
    try:
        scene.eevee.taa_render_samples = SAMPLES
    except AttributeError:
        pass
elif ENGINE == "CYCLES":
    scene.cycles.samples = SAMPLES
    scene.cycles.device = "CPU"

try:
    scene.view_settings.view_transform = "AgX"   # 更像真实相机的高光滚降
except TypeError:
    pass

# ------------------------------------------------------------------ 材质
def node_mat(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    return mat, nt, bsdf


def blue_mat():
    mat, nt, bsdf = node_mat("mat_blue")
    bsdf.inputs["Base Color"].default_value = (0.02, 0.10, 0.45, 1)
    bsdf.inputs["Roughness"].default_value = 0.55
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 90.0
    noise.inputs["Detail"].default_value = 2.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.015, 0.08, 0.38, 1)
    ramp.color_ramp.elements[1].color = (0.03, 0.13, 0.52, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def wood_mat():
    mat, nt, bsdf = node_mat("mat_wood")
    # 木色偏黄褐、明度压暗，避免高光下变成"白块"
    s = random.uniform(0.40, 0.70)
    v = random.uniform(0.16, 0.42)
    bsdf.inputs["Base Color"].default_value = (v, v * (1 - 0.45 * s), v * (1 - 0.80 * s), 1)
    bsdf.inputs["Roughness"].default_value = random.uniform(0.5, 0.85)

    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = random.uniform(8, 22)
    tex.inputs["Detail"].default_value = 6.0
    tex.inputs["Distortion"].default_value = 1.2
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].position = 0.65
    base = bsdf.inputs["Base Color"].default_value
    ramp.color_ramp.elements[0].color = (base[0] * 0.72, base[1] * 0.70, base[2] * 0.66, 1)
    ramp.color_ramp.elements[1].color = (min(base[0] * 1.18, 1), min(base[1] * 1.14, 1),
                                         min(base[2] * 1.10, 1), 1)
    nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


# ------------------------------------------------------------------ 场地与桌面
mat_blue = blue_mat()
mat_table, nt_t, bsdf_t = node_mat("mat_table")
bsdf_t.inputs["Base Color"].default_value = (0.16, 0.16, 0.18, 1)
bsdf_t.inputs["Roughness"].default_value = 0.8

bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0, 0, -0.002))
table = bpy.context.active_object
table.data.materials.append(mat_table)

bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0))
field = bpy.context.active_object
field.scale = (FIELD_X, FIELD_Y, 1)
field.data.materials.append(mat_blue)

# ------------------------------------------------------------------ 光照
world = bpy.data.worlds.new("W")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Strength"].default_value = 0.3
bg.inputs["Color"].default_value = (0.6, 0.65, 0.7, 1)

key = bpy.data.objects.new("key", bpy.data.lights.new("key", "SUN"))
scene.collection.objects.link(key)
key.data.angle = math.radians(8)

fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "AREA"))
scene.collection.objects.link(fill)
fill.data.size = 0.6

# ------------------------------------------------------------------ 相机
cam_data = bpy.data.cameras.new("cam")
cam_data.sensor_width = 3.6
cam_data.lens = (cam_data.sensor_width / 2) / math.tan(math.radians(FOV) / 2)
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam


def randomize_lights():
    """每帧换一套光照：太阳方向/色温/强度、补光位置、环境光。"""
    key.data.energy = random.uniform(0.9, 2.4)
    key.data.color = (random.uniform(0.90, 1.0), random.uniform(0.92, 1.0), random.uniform(0.82, 1.0))
    key.rotation_euler = Euler((math.radians(random.uniform(20, 60)),
                                math.radians(random.uniform(-25, 25)),
                                math.radians(random.uniform(0, 360))))
    fill.data.energy = random.uniform(4, 14)
    fill.location = (random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5), random.uniform(0.5, 1.1))
    bg.inputs["Strength"].default_value = random.uniform(0.08, 0.32)


# ------------------------------------------------------------------ 木块
def add_block(x, y, yaw):
    bpy.ops.mesh.primitive_cube_add(size=BLOCK, location=(x, y, BLOCK / 2))
    ob = bpy.context.active_object
    ob.rotation_euler = Euler((0, 0, yaw))
    ob.data.materials.append(wood_mat())
    ob.name = "block"
    return ob


# ------------------------------------------------------------------ 投影取框
def project_bbox(obj, cam_ob):
    xs, ys = [], []
    for c in obj.bound_box:
        co = world_to_camera_view(scene, cam_ob, obj.matrix_world @ Vector(c))
        if co.z <= 0:
            return None
        xs.append(co.x)
        ys.append(co.y)
    x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
    y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
    if x2 - x1 < 0.01 or y2 - y1 < 0.01:
        return None
    return x1, y1, x2, y2


def place_camera():
    """相机在场地正上方偏前，俯角 50~80 度，位置/朝向都带抖动。"""
    tilt = math.radians(random.uniform(50, 80))
    dist = random.uniform(0.45, 0.80)
    yaw = math.radians(random.uniform(-12, 12))
    h = dist * math.cos(tilt)
    d = dist * math.sin(tilt)
    cam.location = (random.uniform(-0.06, 0.06) + d * math.sin(yaw),
                    -d * math.cos(yaw) + random.uniform(-0.05, 0.05),
                    h + random.uniform(0.02, 0.08))
    target = Vector((random.uniform(-0.05, 0.05), random.uniform(-0.05, 0.05), 0))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


# ------------------------------------------------------------------ 主循环
kept = 0
attempts = 0
while kept < COUNT and attempts < COUNT * 20:
    attempts += 1

    # 清掉上一轮木块（连带 mesh 数据）
    for ob in list(bpy.data.objects):
        if ob.name.startswith("block"):
            mesh = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if mesh and mesh.users == 0:
                bpy.data.meshes.remove(mesh)

    n_blocks = random.choice([0, 1, 1, 2, 2, 3, 3, 4, 5, 6])
    placed = []
    tries = 0
    while len(placed) < n_blocks and tries < 40:
        tries += 1
        x = random.uniform(-FIELD_X / 2 + BLOCK, FIELD_X / 2 - BLOCK)
        y = random.uniform(-FIELD_Y / 2 + BLOCK, FIELD_Y / 2 - BLOCK)
        if all(math.hypot(x - px, y - py) > BLOCK * 1.15 for px, py in placed):
            add_block(x, y, random.uniform(0, math.pi / 2))
            placed.append((x, y))

    place_camera()
    randomize_lights()
    scene.view_settings.exposure = random.uniform(-0.9, 0.4)

    bpy.context.view_layer.update()
    labels = []
    for ob in [o for o in bpy.data.objects if o.name.startswith("block")]:
        bb = project_bbox(ob, cam)
        if bb:
            x1, y1, x2, y2 = bb
            labels.append((0, (x1 + x2) / 2, 1 - (y1 + y2) / 2, x2 - x1, y2 - y1))

    if n_blocks > 0 and not labels:
        continue                      # 相机没拍到木块，重来

    name = f"img_{kept:05d}"
    scene.render.filepath = os.path.join(OUT, "images", name + ".jpg")
    bpy.ops.render.render(write_still=True)

    with open(os.path.join(OUT, "labels", name + ".txt"), "w", encoding="utf-8") as fh:
        for cls, cx, cy, w, h in labels:
            fh.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    kept += 1
    if kept % 10 == 0 or kept == 1:
        print(f"[synth] {kept}/{COUNT} ({ENGINE})", flush=True)

print(f"[synth] 完成 {kept} 张 → {OUT}")
