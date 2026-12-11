"""把"进场"过程渲染成回放视频。

左半：相机第一视角（按固件相机参数逐像素渲染），叠加模型实测检测框。
右半：场地俯视图 + 车的位置 + 轨迹。
检测框来自 2026-11-29 板端实测的 9 帧（tools/push_image.ps1 跑出来的），
帧间按路程线性插值 —— 画面里的框位置是真值，不是画的示意。

用法：python render_track_video.py
输出：runs/trailsim/track_replay.mp4
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_camera_frames import render

OUT_W, OUT_H = 1280, 720
FPS = 20
DUR = 13.0
S_MAX = 900.0
SPEED = 90.0
T_MOVE = S_MAX / SPEED          # 10 s 到达
T_DONE = T_MOVE + 2.2           # 再 2.2 s 判停稳

X0, Y0 = 750.0, 300.0
DIR = np.deg2rad(24.4)
SIN, COS = np.sin(DIR), np.cos(DIR)

# 板端实测（s, [(cls, conf, x0, y0, x1, y1), ...]，320x240 像素坐标）
FRAMES = [
    (0.0,   [(1, 0.977, 0.0, 79.3, 161.7, 158.8), (0, 0.911, 159.0, 81.9, 318.0, 156.1)]),
    (110.0, [(1, 0.961, 2.7, 87.2, 114.0, 203.8), (0, 0.911, 95.4, 84.6, 318.0, 195.9)]),
    (200.0, [(0, 0.944, 34.5, 81.9, 315.4, 239.0), (1, 0.894, 5.3, 97.8, 58.3, 235.6)]),
    (296.0, [(0, 0.977, 0.0, 92.5, 318.0, 239.0), (1, 0.464, 2.7, 105.8, 18.6, 185.3)]),
    (400.0, [(0, 0.961, 0.0, 97.8, 318.0, 235.6)]),
    (550.0, [(0, 0.961, 0.0, 105.8, 318.0, 238.3)]),
    (700.0, [(0, 0.961, 2.7, 113.7, 315.4, 239.0)]),
    (800.0, [(0, 0.944, 0.0, 137.6, 318.0, 238.3)]),
    (900.0, [(0, 0.944, 0.0, 156.1, 318.0, 239.0)]),
]

FONT = r"C:\Windows\Fonts\msyh.ttc"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except Exception:
        return ImageFont.load_default()


def car_state(s):
    """路程 s → (cam_x, cam_y, yaw_deg)"""
    x = X0 + SIN * s
    y = Y0 + COS * s
    yaw = 24.4 * min(1.0, s / 150.0)
    return x, y, yaw


def boxes_at(s):
    """按路程插值出该处的检测框。返回 [(cls, conf, x0, y0, x1, y1), ...]"""
    out = []
    for cls in (0, 1):
        pts = [(fs, b) for fs, b in FRAMES for b in b if b[0] == cls]
        if not pts:
            continue
        if s <= pts[0][0]:
            b = pts[0][1]
            out.append(b)
            continue
        if s >= pts[-1][0]:
            if cls == 1:
                continue          # 红区出画后不再画
            b = pts[-1][1]
            out.append(b)
            continue
        for i in range(len(pts) - 1):
            s0, b0 = pts[i]
            s1, b1 = pts[i + 1]
            if s0 <= s <= s1:
                k = (s - s0) / max(1e-6, (s1 - s0))
                out.append((cls, b0[1] * (1 - k) + b1[1] * k,
                            *[(b0[j] * (1 - k) + b1[j] * k) for j in range(2, 6)]))
                break
    return out


def est_y(top):
    k = (240.0 / 320.0) * 2.0 * np.tan(np.deg2rad(65.0 / 2.0))
    u = (top - 0.5) * k
    th = np.arctan(u) + np.deg2rad(20.0)
    if th <= 0.05:
        return -1.0e6
    return 1500.0 - 250.0 / np.tan(th)


def draw_top_view(pos, yaw_deg, s_now):
    img = Image.new("RGB", (400, 400), (24, 24, 28))
    d = ImageDraw.Draw(img)
    sc = 400.0 / 1500.0

    def pt(x, y):
        return (x * sc, 400.0 - y * sc)

    d.rectangle([pt(0, 750), pt(1500, 0)], fill=(232, 231, 226))      # 白
    d.rectangle([pt(0, 1500), pt(750, 750)], fill=(198, 44, 44))      # 红
    d.rectangle([pt(750, 1500), pt(1500, 750)], fill=(42, 86, 196))   # 蓝
    d.rectangle([0, 0, 399, 399], outline=(90, 90, 96), width=2)

    # 轨迹：已走实线，未走虚线
    for s in range(0, int(S_MAX) + 1, 20):
        x = X0 + SIN * s
        y = Y0 + COS * s
        p = pt(x, y)
        if s <= s_now:
            d.ellipse([p[0] - 1.5, p[1] - 1.5, p[0] + 1.5, p[1] + 1.5], fill=(250, 200, 40))
        else:
            d.ellipse([p[0] - 1, p[1] - 1, p[0] + 1, p[1] + 1], fill=(120, 110, 70))

    # 车：沿朝向的矩形 + 车头箭头
    fx, fy = np.sin(np.deg2rad(yaw_deg)), np.cos(np.deg2rad(yaw_deg))
    px, py = np.cos(np.deg2rad(yaw_deg)), -np.sin(np.deg2rad(yaw_deg))
    cx, cy = pos
    L, Wd = 160.0, 125.0
    corners = [
        (cx + fx * L + px * Wd, cy + fy * L + py * Wd),
        (cx + fx * L - px * Wd, cy + fy * L - py * Wd),
        (cx - fx * L - px * Wd, cy - fy * L - py * Wd),
        (cx - fx * L + px * Wd, cy - fy * L + py * Wd),
    ]
    d.polygon([pt(*c) for c in corners], fill=(60, 66, 78), outline=(200, 210, 220))
    head = pt(cx + fx * (L + 30), cy + fy * (L + 30))
    d.line([pt(cx, cy), head], fill=(250, 200, 40), width=2)

    d.text((8, 8), "场地俯视图 1.5 x 1.5 m", font=font(14), fill=(200, 205, 215))
    return img


def main():
    out_dir = r"E:\robot_vision\runs\trailsim"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "track_replay.mp4")

    import imageio.v2 as imageio
    writer = imageio.get_writer(out_path, fps=FPS, codec="libx264", quality=7,
                                macro_block_size=8)
    n_frames = int(DUR * FPS)

    for fi in range(n_frames):
        t = fi / FPS
        s = SPEED * t if t < T_MOVE else S_MAX
        x, y, yaw = car_state(s)

        cam = Image.fromarray(render(y, cam_x=x, yaw_deg=yaw))
        cam = cam.resize((640, 480), Image.NEAREST)

        boxes = boxes_at(s)
        sel = None
        for b in boxes:
            if b[0] == 0:
                sel = b
                break

        # 状态机时间线
        if t < 6.0:
            state, scol = "SNAP · 找蓝区", (120, 200, 255)
        elif t < T_MOVE:
            state, scol = "ACT · 直行进区", (120, 255, 160)
        elif t < T_DONE:
            state, scol = "CONFIRM · 进区确认", (255, 210, 90)
        else:
            state, scol = "DONE · 停稳 2 秒", (120, 255, 160)

        canvas = Image.new("RGB", (OUT_W, OUT_H), (16, 16, 20))
        d = ImageDraw.Draw(canvas)

        d.rectangle([0, 0, OUT_W, 48], fill=(28, 28, 34))
        d.text((24, 13), "女娲采石 · 区域二进场回放", font=font(20), fill=(230, 234, 240))
        d.text((980, 15), f"t = {t:5.1f} s", font=font(18), fill=(180, 186, 196))
        d.text((24, 60), "相机 320x240 · 实测模型框", font=font(14), fill=(150, 156, 166))

        # 相机画面 + 框
        cam_pos = (24, 82)
        canvas.paste(cam, cam_pos)
        cd = ImageDraw.Draw(canvas)
        for b in boxes:
            cls, conf, x0, y0, x1, y1 = b
            col = (120, 255, 160) if cls == 0 else (255, 150, 70)
            w = 3 if (cls == 0 and b is sel) else 1
            cd.rectangle([cam_pos[0] + x0 * 2, cam_pos[1] + y0 * 2,
                          cam_pos[0] + x1 * 2, cam_pos[1] + y1 * 2], outline=col, width=w)
            cd.text((cam_pos[0] + x0 * 2 + 3, cam_pos[1] + y0 * 2 + 2),
                    f"{'blue' if cls == 0 else 'red'} {conf:.2f}",
                    font=font(13), fill=col)

        # 俯视图
        tv = draw_top_view((x, y), yaw, s)
        canvas.paste(tv, (720, 82))

        # 数据区
        e = yest = area = 0.0
        conf = 0.0
        if sel is not None:
            _, conf, x0, y0, x1, y1 = sel
            e = ((x0 + x1) / 2.0 - 160.0) / 160.0
            area = (x1 - x0) * (y1 - y0) / (320.0 * 240.0)
            yest = est_y(y0 / 240.0)

        cmd = "F"
        if abs(e) > 0.30 and -1000 < yest < 2500:
            cmd = "L" if e < 0 else "R"

        lines = [
            f"x = {x:6.0f}  y = {y:6.0f}  yaw = {yaw:4.1f}°",
            f"e = {e:+.2f}    yest = {yest:+.0f} mm",
            f"area = {area:.3f}    conf = {conf:.2f}",
            f"cmd = {cmd}",
        ]
        for i, ln in enumerate(lines):
            cd.text((720, 498 + i * 26), ln, font=font(17), fill=(205, 212, 222))

        cd.text((720, 640), state, font=font(22), fill=scol)

        writer.append_data(np.asarray(canvas))

    writer.close()
    print(out_path, os.path.getsize(out_path), "bytes")


if __name__ == "__main__":
    main()
