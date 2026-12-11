"""按真实相机几何渲染 zone2 场地画面，用于喂板端模型做验证。

相机参数与固件严格一致（zone2_nav.ino 152-158 行）：
    CAM_HEIGHT_MM = 250、CAM_PITCH_DEG = 20、CAM_FOV_H_DEG = 65、320x240

世界模型（方案 v1 量出的场地）：
    1500x1500 mm；y<750 是白色入口区，y>=750 是判别区，
    判别区左半(x<750)红、右半(x>=750)蓝。场地外是灰色地面。

做法：每个像素发一条射线，和 z=0 地平面求交，交点落在哪块就取哪块的颜色。
不是手画的示意图 —— 透视、比例、地平线位置都来自上面的数。

用法：
    python sim_camera_frames.py --out runs/trailsim
"""
import argparse
import os

import numpy as np
from PIL import Image

W, H = 320, 240
CAM_H = 250.0
PITCH = np.deg2rad(20.0)
FOV_H = np.deg2rad(65.0)
FOV_V = 2.0 * np.arctan(np.tan(FOV_H / 2.0) * H / W)   # ≈ 51.1° 垂直视场

FLOOR = (232, 231, 226)     # 白色入口区
RED = (198, 44, 44)
BLUE = (42, 86, 196)
OUTSIDE = (108, 108, 108)   # 场地外的地面


def render(car_y: float, cam_x: float = 750.0, yaw_deg: float = 0.0,
           far_blue: bool = False) -> np.ndarray:
    """返回 HxWx3 uint8。

    car_y / cam_x 是相机中心在场地上的坐标；yaw_deg 是车头相对 +y 的偏角，
    正值 = 朝右转（俯视顺时针），与固件的 turnCmd 方向一致。
    far_blue=True 时在场地外正前方补一块蓝色（模拟"上方也是蓝色"的最坏情况）。
    """
    u = np.arange(W)
    v = np.arange(H)
    sx = (u + 0.5) / W - 0.5
    sy = (v + 0.5) / H - 0.5

    xc = (sx * 2.0 * np.tan(FOV_H / 2.0))[None, :] * np.ones((H, 1))
    yc = (-sy * 2.0 * np.tan(FOV_V / 2.0))[:, None] * np.ones((1, W))

    fwd = np.array([0.0, np.cos(PITCH), -np.sin(PITCH)])   # 光轴：向前 + 下俯
    right = np.array([1.0, 0.0, 0.0])
    up = np.cross(right, fwd)                              # 相机自身的"上"

    rx0 = xc * right[0] + yc * up[0] + fwd[0]
    ry0 = xc * right[1] + yc * up[1] + fwd[1]
    rz0 = xc * right[2] + yc * up[2] + fwd[2]

    # 车头偏角：绕 z 轴，正值朝右
    a = np.deg2rad(-yaw_deg)
    rx = np.cos(a) * rx0 - np.sin(a) * ry0
    ry = np.sin(a) * rx0 + np.cos(a) * ry0
    rz = rz0

    # 射线与 z=0：相机高 CAM_H，t = -CAM_H / rz（rz 必须向下）
    safe = rz.copy()
    safe[safe > -1e-4] = -1e-4
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -CAM_H / safe
    t[t > 1e7] = 1e7                 # 贴近地平线的像素按无穷远处理

    wx = cam_x + t * rx
    wy = car_y + t * ry

    img = np.zeros((H, W, 3), np.uint8)
    inside = (wx >= 0) & (wx < 1500) & (wy >= 0) & (wy < 1500) & (t < 1e6)
    img[~inside] = OUTSIDE

    white = inside & (wy < 750)
    red = inside & (wy >= 750) & (wx < 750)
    blue = inside & (wy >= 750) & (wx >= 750)
    img[white] = FLOOR
    img[red] = RED
    img[blue] = BLUE

    if far_blue:
        fb = (~inside) & (wy >= 1650) & (wy < 2350) & (wx >= 250) & (wx < 1250)
        img[fb] = BLUE

    # 距离衰减：越远越暗一点，避免纯色块过于"平"
    shade = 1.0 - 0.30 * np.clip((t - 600.0) / 2600.0, 0.0, 1.0)
    img = np.clip(img.astype(np.float32) * shade[:, :, None], 0, 255)

    # 一点传感器噪声
    rng = np.random.default_rng(int(car_y))
    img += rng.normal(0.0, 3.5, img.shape)

    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"E:\robot_vision\runs\trailsim")
    ap.add_argument("--ys", default="300,600,850,1000,1200")
    ap.add_argument("--track", action="store_true",
                    help="生成一条带转向的进场轨迹（先对准蓝区中心再直行进区）")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.track:
        # 起点 (750,300) 车头朝 +y → 蓝区中心 (1125,1125) 方向 24.4°
        # 先边转边走对准，再顺着该方向直行进区
        track = [
            (750, 300, 0.0),
            (790, 400, 10.0),
            (832, 482, 18.0),
            (880, 570, 23.0),
            (915, 664, 24.4),
            (975, 800, 24.4),
            (1039, 937, 24.4),
            (1080, 1028, 24.4),
        ]
        for i, (x, y, yaw) in enumerate(track):
            img = render(y, cam_x=x, yaw_deg=yaw)
            path = os.path.join(args.out, f"trk_{i:02d}.jpg")
            Image.fromarray(img).save(path, quality=88)
            print(f"{path}  x={x:.0f} y={y:.0f} yaw={yaw:.1f}")
        return

    ys = [float(s) for s in args.ys.split(",")]
    for y in ys:
        img = render(y)
        path = os.path.join(args.out, f"cam_y{int(y):04d}.jpg")
        Image.fromarray(img).save(path, quality=88)
        print(f"{path}  {os.path.getsize(path)} bytes  (car_y={y:.0f})")


if __name__ == "__main__":
    main()
