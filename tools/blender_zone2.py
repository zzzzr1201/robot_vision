"""
blender_zone2.py —— 用 Blender 渲染「区域二场地（红/蓝两块色垫）」拟真合成数据集

为什么要 Blender（而不是继续用 pc\\synth_zone2.py）
--------------------------------------------------
synth_zone2.py 是**平面单应**：把一张俯视贴图 warpPerspective 到画面上。它没有材质、
没有光照、没有阴影、没有布面纹理。实测后果：旧模型（只用它训练）在真实照片上的
**蓝类原始分数只有 0.014**（见 runs\\channel_check\\），红类是 0.516。

这份脚本真的搭一个 3D 场景：
  * 场地：1500×1500 mm，白入口区 + 两块 750×750 色垫 + 20 mm 深灰胶带 + 场外水泥地
  * 材质：布面（Noise 褶皱 + Voronoi 织纹 → ColorRamp/Bump + 粗糙度），不是纯色平涂
  * 光照：一盏顶灯（位置/尺寸/强度/**色温 3000~7000 K** 随机）+ 补光 + 环境光，**带阴影**
  * 相机：针孔，水平 FOV 65°（OV3660），640×480，位姿随机
  * 标注：**解析投影**（不是读渲染结果）。世界坐标 → 相机坐标 → 像素，先用
          Sutherland–Hodgman 把地面矩形按"相机前方"半空间裁一遍（所以近边跑到相机
          背后也算得对），再按画面矩形裁一遍，取轴对齐外接框。同时把**裁剪后的可见
          多边形**写进 poses.jsonl，后处理脚本可以把它画到图上人工复核。

位姿采样：分层（regime）而不是纯均匀
------------------------------------
纯均匀（俯角 0~70° 均布）实测只有 **1.25%** 的采样能看见色垫：俯角 2° + 高度 100 mm
时地面只占画面下方 20 行。所以按"能不能看见目标"分层，**每层的 h/pitch/yaw 都在
题目要求的 [80,500] / [0,70] / [±45] 区间内**，只是各层权重不同：

| regime | 权重 | 高度 mm | 俯角 ° | 相机位置 | 覆盖的难例 |
|---|---|---|---|---|---|
| `near`   | 0.30 | 80~300  | 35~70 | 判别区内 / 压着色垫 | 色垫占画面 80%+、只看到一块 |
| `mid`    | 0.26 | 150~500 | 18~55 | 入口区 y∈[300,750] | 两块都在画面里、被边缘裁掉 |
| `far`    | 0.16 | 200~500 | 8~32  | 入口区 y∈[40,400] | 全场远景、两块都小 |
| `oblique`| 0.18 | 120~500 | 12~60 | 整场随机、yaw ±45 | 斜视、单块、被裁 |
| `graze`  | 0.10 | 80~250  | 0~16  | 整场随机 | 极低俯角（掠射），大多会被过滤 |

用法
----
    blender -b -P tools\\blender_zone2.py -- --out D:\\robot_vision\\runs\\zone2_blender --count 2000

输出（给 pc\\blender_post.py 做后处理）：
    <out>\\rgb\\z2_000000.png      渲染原图（640×480 PNG）
    <out>\\labels\\z2_000000.txt   YOLO 标注（归一化 cx cy w h）
    <out>\\poses.jsonl            位姿/光照/色垫基色/可见多边形（写报告 + 复核用）

不做的事
--------
JPEG / 噪点 / 运动模糊 / 摩尔纹 / 色温后处理都放在 pc\\blender_post.py 用 cv2 做：
Blender 自带的 Python 没有 cv2，而硬约束要求"图片保存用 cv2.imencode(...)[1].tofile()"。
"""

import json
import math
import os
import random
import sys
import time

import bpy
from mathutils import Euler, Matrix, Vector

# ------------------------------------------------------------------ 参数
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []


def arg(name, default, n=1, cast=str):
    if name in argv:
        i = argv.index(name)
        vals = argv[i:i + 1 + n]
        return cast(vals[1]) if n == 1 else [cast(v) for v in vals[1:]]
    return default


OUT = os.path.abspath(arg("--out", "runs\\zone2_blender_raw"))
COUNT = arg("--count", 100, cast=int)
RES = arg("--res", [640, 480], n=2, cast=int)
SAMPLES = arg("--samples", 12, cast=int)
SEED = arg("--seed", 0, cast=int)
FOV_H = arg("--fov", 65.0, cast=float)
RAYTRACE = arg("--raytrace", 0, cast=int)
EMPTY_FRAC = arg("--empty-frac", 0.10, cast=float)

# ---------------------------------------------------------------- 场地（规则 V1.3 图 2，单位 mm）
FIELD = 1500.0
SPLIT_Y = 750.0
PAD_W = 750.0
TAPE = 20.0
START_FRAME = 350.0
START_EDGE_GAP = 75.0

MM = 0.001
RES_X, RES_Y = RES

random.seed(SEED)

RGB_DIR = os.path.join(OUT, "rgb")
LBL_DIR = os.path.join(OUT, "labels")
os.makedirs(RGB_DIR, exist_ok=True)
os.makedirs(LBL_DIR, exist_ok=True)

# ---------------------------------------------------------------- 清场 + 渲染设置
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def pick_engine():
    for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            scene.render.engine = name
            return name
        except (TypeError, ValueError):
            continue
    return scene.render.engine


ENGINE = pick_engine()
scene.render.resolution_x = RES_X
scene.render.resolution_y = RES_Y
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "8"
scene.render.film_transparent = False
scene.render.use_persistent_data = True

if ENGINE.startswith("BLENDER_EEVEE"):
    for attr, val in (("taa_render_samples", SAMPLES),
                      ("use_shadows", True),
                      ("use_raytracing", bool(RAYTRACE)),
                      ("use_gtao", False)):
        try:
            setattr(scene.eevee, attr, val)
        except Exception:
            pass
elif ENGINE == "CYCLES":
    scene.cycles.samples = SAMPLES
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False


# ---------------------------------------------------------------- 颜色工具
def srgb_to_linear(c):
    out = []
    for v in c:
        v = float(v) / 255.0
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return out


def hsv_to_rgb255(h_deg, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb((h_deg % 360.0) / 360.0, s, v)
    return [r * 255.0, g * 255.0, b * 255.0]


BLUE_HUE = 214.0        # 蓝家族中心色相（度）
RED_HUE = 0.0           # 红家族中心色相（跨 0°）


def sample_pad_color(family):
    """族内采样：色相只 ±8°，（s,v）宽区间覆盖"饱和深色 → 被灯打白的浅色"。"""
    if family == "blue":
        h = BLUE_HUE + random.uniform(-8, 8)
        s = random.uniform(0.20, 0.92)
    else:
        h = RED_HUE + random.uniform(-8, 8)
        s = random.uniform(0.32, 0.95)
    v = random.uniform(0.48, 0.98)
    return hsv_to_rgb255(h, s, v), h, s, v


# ---------------------------------------------------------------- 材质
def new_mat(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    return mat, nt, bsdf


def set_in(bsdf, names, value):
    for nm in names:
        if nm in bsdf.inputs:
            try:
                bsdf.inputs[nm].default_value = value
                return True
            except Exception:
                pass
    return False


class ClothMat:
    """布面材质。整个运行期只建两个（蓝一个、红一个），每张图只 retint。

    节点：TexCoord(Object) → Noise(褶皱 12~34 mm) → ColorRamp → Base Color
          TexCoord(Object) → Voronoi(织纹 1.4~3.2 mm) → Bump → Normal
    """

    def __init__(self, name, weave_mm, wrinkle_mm):
        self.mat, self.nt, self.bsdf = new_mat(name)
        set_in(self.bsdf, ["Metallic"], 0.0)
        tex = self.nt.nodes.new("ShaderNodeTexCoord")
        nz = self.nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 1.0 / (wrinkle_mm * MM)
        nz.inputs["Detail"].default_value = 6.0
        nz.inputs["Roughness"].default_value = 0.65
        if "Distortion" in nz.inputs:
            nz.inputs["Distortion"].default_value = 0.6
        self.nt.links.new(tex.outputs["Object"], nz.inputs["Vector"])

        ramp = self.nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.30
        ramp.color_ramp.elements[1].position = 0.72
        self.nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        self.nt.links.new(ramp.outputs["Color"], self.bsdf.inputs["Base Color"])

        vo = self.nt.nodes.new("ShaderNodeTexVoronoi")
        vo.feature = "F1"
        vo.inputs["Scale"].default_value = 1.0 / (weave_mm * MM)
        if "Randomness" in vo.inputs:
            vo.inputs["Randomness"].default_value = 0.9
        self.nt.links.new(tex.outputs["Object"], vo.inputs["Vector"])
        b1 = self.nt.nodes.new("ShaderNodeBump")
        b1.inputs["Distance"].default_value = 0.0012
        self.nt.links.new(vo.outputs["Distance"], b1.inputs["Height"])
        b2 = self.nt.nodes.new("ShaderNodeBump")
        b2.inputs["Distance"].default_value = 0.004
        self.nt.links.new(nz.outputs["Fac"], b2.inputs["Height"])
        self.nt.links.new(b1.outputs["Normal"], b2.inputs["Normal"])
        self.nt.links.new(b2.outputs["Normal"], self.bsdf.inputs["Normal"])
        self.nz, self.ramp, self.b1, self.b2 = nz, ramp, b1, b2

    def retint(self, rgb255, weave_mm=None, wrinkle_mm=None):
        if weave_mm:
            for n in self.nt.nodes:
                if n.type == "TEX_VORONOI":
                    n.inputs["Scale"].default_value = 1.0 / (weave_mm * MM)
        if wrinkle_mm:
            self.nz.inputs["Scale"].default_value = 1.0 / (wrinkle_mm * MM)
        lin = srgb_to_linear(rgb255)
        k0 = random.uniform(0.70, 0.88)
        k1 = random.uniform(1.08, 1.32)
        e = self.ramp.color_ramp.elements
        e[0].color = (min(1, lin[0] * k0), min(1, lin[1] * k0), min(1, lin[2] * k0), 1)
        e[1].color = (min(1, lin[0] * k1), min(1, lin[1] * k1), min(1, lin[2] * k1), 1)
        set_in(self.bsdf, ["Roughness"], random.uniform(0.72, 0.95))
        set_in(self.bsdf, ["Specular IOR Level", "Specular"], random.uniform(0.15, 0.40))
        self.b1.inputs["Strength"].default_value = random.uniform(0.20, 0.60)
        self.b2.inputs["Strength"].default_value = random.uniform(0.12, 0.42)


def flat_material(name, rgb255, rough=(0.75, 0.95)):
    mat, _nt, bsdf = new_mat(name)
    lin = srgb_to_linear(rgb255)
    set_in(bsdf, ["Base Color"], (lin[0], lin[1], lin[2], 1.0))
    set_in(bsdf, ["Roughness"], random.uniform(*rough))
    set_in(bsdf, ["Metallic"], 0.0)
    return mat


# ---------------------------------------------------------------- 几何
def add_plane(name, x0, x1, y0, y1, z, mat):
    me = bpy.data.meshes.new(name)
    verts = [(x0 * MM, y0 * MM, z * MM), (x1 * MM, y0 * MM, z * MM),
             (x1 * MM, y1 * MM, z * MM), (x0 * MM, y1 * MM, z * MM)]
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    me.update()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


mat_floor = flat_material("mat_floor", (56, 56, 60), rough=(0.85, 0.98))
add_plane("floor", -3500, 5000, -3500, 5000, -3.0, mat_floor)

mat_entry = ClothMat("mat_entry", weave_mm=2.2, wrinkle_mm=26.0)
mat_entry.retint([232, 230, 224])
add_plane("entry", 0, FIELD, 0, SPLIT_Y, 0.0, mat_entry.mat)

mat_blue = ClothMat("mat_blue", weave_mm=2.2, wrinkle_mm=22.0)
mat_red = ClothMat("mat_red", weave_mm=2.2, wrinkle_mm=22.0)
pad_left = add_plane("pad_left", 0, PAD_W, SPLIT_Y, FIELD, 0.2, mat_red.mat)
pad_right = add_plane("pad_right", PAD_W, FIELD, SPLIT_Y, FIELD, 0.2, mat_blue.mat)

mat_tape = flat_material("mat_tape", (92, 90, 86), rough=(0.55, 0.85))
for (x0, x1, y0, y1) in [
        (FIELD / 2 - TAPE / 2, FIELD / 2 + TAPE / 2, SPLIT_Y, FIELD),
        (0, FIELD, SPLIT_Y - TAPE / 2, SPLIT_Y + TAPE / 2),
        (0, TAPE, 0, FIELD), (FIELD - TAPE, FIELD, 0, FIELD),
        (0, FIELD, 0, TAPE), (0, FIELD, FIELD - TAPE, FIELD)]:
    add_plane("tape", x0, x1, y0, y1, 0.45, mat_tape)


def set_colors(red_left, blue_info, red_info):
    left = mat_red if red_left else mat_blue
    right = mat_blue if red_left else mat_red
    pad_left.data.materials[0] = left.mat
    pad_right.data.materials[0] = right.mat
    mat_blue.retint(blue_info[0], weave_mm=random.uniform(1.4, 3.2),
                    wrinkle_mm=random.uniform(12, 34))
    mat_red.retint(red_info[0], weave_mm=random.uniform(1.4, 3.2),
                   wrinkle_mm=random.uniform(12, 34))


# ---------------------------------------------------------------- 光照
world = bpy.data.worlds.new("W")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]

ceil = bpy.data.objects.new("ceil", bpy.data.lights.new("ceil", "AREA"))
scene.collection.objects.link(ceil)
fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "AREA"))
scene.collection.objects.link(fill)


def kelvin_to_rgb(k):
    """色温 → RGB（Tanner Helland 近似），再归一化到"只变色不改亮度"。"""
    t = k / 100.0
    if t <= 66:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60) ** -0.0755148492)
        b = 255.0
    col = [max(0.0, min(255.0, v)) / 255.0 for v in (r, g, b)]
    m = sum(col) / 3.0
    return [min(1.0, c / m) for c in col], k


def randomize_lights():
    col, k = kelvin_to_rgb(random.uniform(3000, 7000))
    ceil.data.shape = "RECTANGLE"
    ceil.data.size = random.uniform(0.35, 1.8)
    ceil.data.size_y = random.uniform(0.35, 1.8)
    ceil.data.color = col
    ceil.data.energy = random.uniform(25, 170)
    ceil.location = (random.uniform(-0.6, 2.1), random.uniform(-0.6, 2.1),
                     random.uniform(1.1, 3.2))
    ceil.rotation_euler = Euler((math.radians(random.uniform(-20, 20)),
                                 math.radians(random.uniform(-20, 20)), 0.0))
    fill.data.size = random.uniform(0.4, 1.2)
    fill.data.color = kelvin_to_rgb(random.uniform(3500, 7500))[0]
    fill.data.energy = random.uniform(2, 45)
    fill.location = (random.uniform(-1.0, 2.6), random.uniform(-1.0, 2.6),
                     random.uniform(0.5, 2.4))
    bg.inputs["Strength"].default_value = random.uniform(0.02, 0.32)
    amb = random.uniform(0.75, 1.05)
    bg.inputs["Color"].default_value = (0.62 * amb, 0.66 * amb, 0.72 * amb, 1.0)
    scene.view_settings.exposure = random.uniform(-1.2, 0.7)
    try:
        scene.view_settings.view_transform = random.choice(["Standard", "AgX", "AgX"])
    except TypeError:
        pass
    return k


# ---------------------------------------------------------------- 相机
cam_data = bpy.data.cameras.new("cam")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = 3.6
cam_data.lens = (cam_data.sensor_width / 2.0) / math.tan(math.radians(FOV_H) / 2.0)
cam_data.clip_start = 0.005
cam_data.clip_end = 40.0
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

F_PX = (RES_X / 2.0) / math.tan(math.radians(FOV_H) / 2.0)

REGIMES = [
    # name,     weight, h_mm,          pitch_deg,  位置策略
    ("near",    0.30, (80, 300),  (35, 70), "onpad"),
    ("mid",     0.26, (150, 500), (18, 55), "entrance_mid"),
    ("far",     0.16, (200, 500), (8, 32),  "entrance_far"),
    ("oblique", 0.18, (120, 500), (12, 60), "anywhere"),
    ("graze",   0.10, (80, 250),  (0, 16),  "anywhere"),
]
REGIME_NAMES = [r[0] for r in REGIMES]
REGIME_W = [r[1] for r in REGIMES]


def sample_pose():
    name, _w, h_rng, p_rng, where = random.choices(REGIMES, weights=REGIME_W, k=1)[0]
    h = random.uniform(*h_rng)
    pitch = random.uniform(*p_rng)
    yaw = random.uniform(-45.0, 45.0)
    roll = random.uniform(-15.0, 15.0)
    if where == "onpad":
        cx = random.uniform(40.0, FIELD - 40.0)
        cy = random.uniform(SPLIT_Y - 60.0, FIELD - 40.0)
    elif where == "entrance_mid":
        cx = random.uniform(60.0, FIELD - 60.0)
        cy = random.uniform(300.0, SPLIT_Y)
    elif where == "entrance_far":
        cx = random.uniform(60.0, FIELD - 60.0)
        cy = random.uniform(40.0, 400.0)
    elif where == "anywhere":
        cx = random.uniform(40.0, FIELD - 40.0)
        cy = random.uniform(40.0, FIELD - 40.0)
    else:
        cx = FIELD / 2 + random.uniform(-START_FRAME / 2, START_FRAME / 2)
        cy = START_EDGE_GAP + START_FRAME / 2 + random.uniform(-40, 40)
    return dict(regime=name, x=cx, y=cy, h=h, pitch=pitch, yaw=yaw, roll=roll)


def place_camera(pose):
    yv = math.radians(pose["yaw"])
    pv = math.radians(pose["pitch"])
    rv = math.radians(pose["roll"])
    fwd = Vector((math.sin(yv) * math.cos(pv), math.cos(yv) * math.cos(pv), -math.sin(pv)))
    right = Vector((math.cos(yv), -math.sin(yv), 0.0))
    up = (fwd.cross(right) * -1.0).normalized()
    right, up = (right * math.cos(rv) + up * math.sin(rv),
                 up * math.cos(rv) - right * math.sin(rv))
    cam.location = Vector((pose["x"] * MM, pose["y"] * MM, pose["h"] * MM))
    m = Matrix.Identity(3)
    for i in range(3):                       # 列 = 相机三轴在世界系下的方向
        m[i][0] = right[i]
        m[i][1] = up[i]
        m[i][2] = (-fwd)[i]
    cam.rotation_euler = m.to_euler()
    bpy.context.view_layer.update()

    # 投影用的一组基（从 matrix_world 里取回来，保证和真正渲染的位姿一致）：
    #   col0 = 右, col1 = 上, col2 = 后;  前 = -col2
    global CAM_C, CAM_R, CAM_U, CAM_F
    M = cam.matrix_world
    CAM_C = M.translation.copy()
    CAM_R = Vector((M[0][0], M[1][0], M[2][0])).normalized()
    CAM_U = Vector((M[0][1], M[1][1], M[2][1])).normalized()
    CAM_F = -Vector((M[0][2], M[1][2], M[2][2])).normalized()


# ---------------------------------------------------------------- 解析投影取框
# 相机基：CAM_C 光心、CAM_R 右、CAM_U 上、CAM_F 前（都来自 cam.matrix_world）
CAM_C = Vector((0, 0, 0))
CAM_R = Vector((1, 0, 0))
CAM_U = Vector((0, 1, 0))
CAM_F = Vector((0, 0, -1))


def clip_polygon_near(quad_mm, eps=1e-6):
    """按"相机前方 depth > eps"半空间裁凸多边形（Sutherland–Hodgman）。"""
    pts = []
    for p in quad_mm:
        d = Vector((p[0] * MM, p[1] * MM, 0.0)) - CAM_C
        pts.append((d.dot(CAM_R), d.dot(CAM_U), d.dot(CAM_F)))
    out = []
    n = len(pts)
    for i in range(n):
        cur, nxt = pts[i], pts[(i + 1) % n]
        ci, ni = cur[2] > eps, nxt[2] > eps
        if ci:
            out.append(cur)
        if ci != ni:
            t = (eps - cur[2]) / (nxt[2] - cur[2])
            out.append(tuple(cur[k] + (nxt[k] - cur[k]) * t for k in range(3)))
    return out


def project_pts(pts):
    """(右, 上, 前) → 像素（图像 v 轴向下）。"""
    out = []
    for (x, y, z) in pts:
        if z <= 1e-9:
            continue
        out.append((F_PX * (x / z) + RES_X / 2.0,
                    RES_Y / 2.0 - F_PX * (y / z)))
    return out


def clip_poly_rect(poly, w, h):
    def seg(a, b, t):
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    def clip(pts, axis, bound, ge):
        out = []
        n = len(pts)
        for i in range(n):
            cur, nxt = pts[i], pts[(i + 1) % n]
            ci = (cur[axis] >= bound) if ge else (cur[axis] <= bound)
            ni = (nxt[axis] >= bound) if ge else (nxt[axis] <= bound)
            if ci:
                out.append(cur)
            if ci != ni:
                out.append(seg(cur, nxt, (bound - cur[axis]) / (nxt[axis] - cur[axis])))
        return out

    pts = list(poly)
    for axis, bound, ge in ((0, 0.0, True), (0, float(w), False),
                            (1, 0.0, True), (1, float(h), False)):
        if not pts:
            break
        pts = clip(pts, axis, bound, ge)
    return pts


def pad_polys(red_left):
    """返回 [(cls, visible_poly_px)]；cls 0=blue 1=red。"""
    rects = ([(1, 0, SPLIT_Y, PAD_W, FIELD), (0, PAD_W, SPLIT_Y, FIELD, FIELD)]
             if red_left else
             [(0, 0, SPLIT_Y, PAD_W, FIELD), (1, PAD_W, SPLIT_Y, FIELD, FIELD)])
    out = []
    for cls, x0, y0, x1, y1 in rects:
        quad = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        near = clip_polygon_near(quad)
        if len(near) < 3:
            continue
        px = project_pts(near)
        if len(px) < 3:
            continue
        vis = clip_poly_rect(px, RES_X - 1, RES_Y - 1)
        if len(vis) < 3:
            continue
        out.append((cls, vis))
    return out


MIN_SIDE_PX = 18.0
MIN_AREA_FRAC = 0.006


def poly_to_box(vis):
    xs = [p[0] for p in vis]
    ys = [p[1] for p in vis]
    bx0, bx1 = max(0.0, min(xs)), min(RES_X - 1.0, max(xs))
    by0, by1 = max(0.0, min(ys)), min(RES_Y - 1.0, max(ys))
    if bx1 - bx0 < MIN_SIDE_PX or by1 - by0 < MIN_SIDE_PX:
        return None
    a = 0.0
    for i in range(len(vis)):
        x1_, y1_ = vis[i]
        x2_, y2_ = vis[(i + 1) % len(vis)]
        a += x1_ * y2_ - x2_ * y1_
    a = abs(a) / 2.0 / (RES_X * RES_Y)
    if a < MIN_AREA_FRAC:
        return None
    return bx0, by0, bx1, by1, a


# ---------------------------------------------------------------- 主循环
RED_LEFT = [True]
kept = 0
attempts = 0
t_sum = 0.0
T0 = time.time()
stat = {"regime": {k: 0 for k in REGIME_NAMES}, "n_cls": [0, 0],
        "n_pads": {}, "area_max": 0.0, "area_hist": [0] * 6,
        "h_min": 1e9, "h_max": -1e9, "pitch_min": 1e9, "pitch_max": -1e9,
        "yaw_min": 1e9, "yaw_max": -1e9, "roll_min": 1e9, "roll_max": -1e9}
meta_fh = open(os.path.join(OUT, "poses.jsonl"), "w", encoding="utf-8")

print(f"[z2] engine={ENGINE} res={RES_X}x{RES_Y} samples={SAMPLES} count={COUNT} "
      f"out={OUT}", flush=True)

while kept < COUNT and attempts < COUNT * 60:
    attempts += 1
    empty = random.random() < EMPTY_FRAC
    if empty:
        # 硬负样本：相机在入口区看白地，色垫被染成近白 —— 场景里**没有红/蓝**
        # （专门用来压 "看到偏粉/偏青就报框" 的假阳，实测 camera_proof.jpg 就吃过这个亏）
        pose = dict(regime="empty", x=random.uniform(60.0, FIELD - 60.0),
                    y=random.uniform(80.0, 700.0), h=random.uniform(100.0, 450.0),
                    pitch=random.uniform(25.0, 70.0), yaw=random.uniform(-45.0, 45.0),
                    roll=random.uniform(-15.0, 15.0))
        place_camera(pose)
        boxes, vis_list = [], []
        grey = [random.uniform(205, 240)] * 3
        blue_info = (grey, 0.0, 0.02, 0.9)
        red_info = (grey, 0.0, 0.02, 0.9)
    else:
        pose = sample_pose()
        place_camera(pose)
        polys = pad_polys(RED_LEFT[0])
        boxes, vis_list = [], []
        for cls, vis in polys:
            b = poly_to_box(vis)
            if b:
                boxes.append((cls,) + b[:4])
                vis_list.append((cls, [(round(p[0], 1), round(p[1], 1)) for p in vis],
                                 round(b[4], 4)))
        if not boxes:
            continue
        blue_info = sample_pad_color("blue")
        red_info = sample_pad_color("red")
    set_colors(RED_LEFT[0], blue_info, red_info)
    k_temp = randomize_lights()
    bpy.context.view_layer.update()

    # ---- 自检（只第一次）：把我方解析投影和 Blender 自己的 world_to_camera_view 对齐 ----
    if kept == 0:
        from bpy_extras.object_utils import world_to_camera_view as w2cv
        for cls, x0, y0, x1, y1 in ([(1, 0, SPLIT_Y, PAD_W, FIELD), (0, PAD_W, SPLIT_Y, FIELD, FIELD)]
                                    if RED_LEFT[0] else
                                    [(0, 0, SPLIT_Y, PAD_W, FIELD), (1, PAD_W, SPLIT_Y, FIELD, FIELD)]):
            for (qx, qy) in ((x0, y0), (x1, y1)):
                co = w2cv(scene, cam, Vector((qx * MM, qy * MM, 0.0)))
                d = Vector((qx * MM, qy * MM, 0.0)) - CAM_C
                z = d.dot(CAM_F)
                u = F_PX * (d.dot(CAM_R) / z) + RES_X / 2.0
                v = RES_Y / 2.0 - F_PX * (d.dot(CAM_U) / z)
                print(f"[chk] cls={cls} corner=({qx:.0f},{qy:.0f}) "
                      f"blender=({co.x * RES_X:.1f},{ (1 - co.y) * RES_Y:.1f},depth={co.z:.4f}) "
                      f"mine=({u:.1f},{v:.1f})", flush=True)

    name = f"z2_{kept:06d}"
    scene.render.filepath = os.path.join(RGB_DIR, name + ".png")
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    t_sum += time.time() - t0

    with open(os.path.join(LBL_DIR, name + ".txt"), "w", encoding="utf-8") as fh:
        for cls, x0, y0, x1, y1 in boxes:
            fh.write(f"{cls} {(x0 + x1) / 2 / RES_X:.6f} {(y0 + y1) / 2 / RES_Y:.6f} "
                     f"{(x1 - x0) / RES_X:.6f} {(y1 - y0) / RES_Y:.6f}\n")

    rec = dict(name=name, regime=pose["regime"],
               x=round(pose["x"], 1), y=round(pose["y"], 1), h=round(pose["h"], 1),
               pitch=round(pose["pitch"], 2), yaw=round(pose["yaw"], 2),
               roll=round(pose["roll"], 2), red_left=RED_LEFT[0],
               lamp_k=round(k_temp, 0),
               exposure=round(float(scene.view_settings.exposure), 3),
               blue_rgb=[round(v, 1) for v in blue_info[0]],
               red_rgb=[round(v, 1) for v in red_info[0]],
               blue_hsv=[round(blue_info[1], 1), round(blue_info[2], 3), round(blue_info[3], 3)],
               red_hsv=[round(red_info[1], 1), round(red_info[2], 3), round(red_info[3], 3)],
               cls=[b[0] for b in boxes],
               box=[[round(v, 1) for v in b[1:]] for b in boxes],
               vis=vis_list)
    meta_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    meta_fh.flush()

    stat["regime"][pose["regime"]] = stat["regime"].get(pose["regime"], 0) + 1
    stat["n_pads"][str(len(boxes))] = stat["n_pads"].get(str(len(boxes)), 0) + 1
    for cls in rec["cls"]:
        stat["n_cls"][cls] += 1
    amax = max([v[2] for v in vis_list], default=0.0)
    stat["area_max"] = max(stat["area_max"], amax)
    stat["area_hist"][min(5, int(amax / 0.2))] += 1
    for key in ("h", "pitch", "yaw", "roll"):
        stat[f"{key}_min"] = min(stat[f"{key}_min"], pose[key])
        stat[f"{key}_max"] = max(stat[f"{key}_max"], pose[key])

    RED_LEFT[0] = not RED_LEFT[0]
    kept += 1
    if kept % 20 == 0 or kept == 1:
        el = time.time() - T0
        print(f"[z2] {kept}/{COUNT}  {t_sum / kept * 1000:.0f} ms/张  "
              f"已用 {el / 60:.1f} min  预计还要 {el / kept * (COUNT - kept) / 60:.1f} min",
              flush=True)

meta_fh.close()
avg = t_sum / max(1, kept)
print(f"[z2] 完成 {kept} 张（尝试 {attempts} 次）→ {OUT}", flush=True)
print(f"[z2] 单张渲染 {avg * 1000:.0f} ms，总渲染 {t_sum / 60:.1f} min", flush=True)
with open(os.path.join(OUT, "gen_stat.json"), "w", encoding="utf-8") as fh:
    json.dump({"count": kept, "attempts": attempts, "ms_per_img": round(avg * 1000, 1),
               "render_min": round(t_sum / 60, 2), "stat": stat,
               "samples": SAMPLES, "res": [RES_X, RES_Y], "engine": ENGINE,
               "seed": SEED, "fov_h_deg": FOV_H}, fh, ensure_ascii=False, indent=2)
print("[z2] gen_stat.json 写好", flush=True)
