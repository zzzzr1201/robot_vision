"""临时探针：量单帧从发出到收到回包的真实延迟。"""
import select
import socket
import sys
import time

sys.path.insert(0, ".")
from transport import split_udp
import cv2
import numpy as np

img = np.full((480, 640, 3), (60, 60, 60), np.uint8)
cv2.rectangle(img, (100, 100), (500, 400), (200, 120, 20), -1)
cv2.rectangle(img, (200, 200), (280, 280), (60, 120, 180), -1)
ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
jpeg = buf.tobytes()
print("jpeg bytes:", len(jpeg))

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 9999))
sock.setblocking(False)

for fid in range(1, 11):
    t0 = time.time()
    for pkt in split_udp(fid, 0, jpeg):
        sock.sendto(pkt, ("127.0.0.1", 9998))
    got = None
    while time.time() - t0 < 1.5:
        r, _, _ = select.select([sock], [], [], 0.002)
        if not r:
            continue
        data, _ = sock.recvfrom(4096)
        line = data.decode(errors="replace")
        if "RV" in line:
            got = (time.time() - t0) * 1000, line.strip()
            break
    print(f"fid={fid} rtt={got[0]:.1f} ms  {got[1]}" if got else f"fid={fid} 超时")
    time.sleep(0.1)
