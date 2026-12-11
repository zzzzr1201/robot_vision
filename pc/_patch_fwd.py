"""一次性补丁脚本（2026-11 已执行完，仅留档）：给 zone2_color.ino 补 struct Blob 的前置声明。

Arduino 只给函数自动生成原型，结构体的前置声明必须自己写，否则 loop() 里先用后定义会编不过。
"""
import pathlib

p = pathlib.Path(__file__).resolve().parents[1] / "esp32" / "zone2_color" / "zone2_color.ino"
s = p.read_text(encoding="utf-8")
if "struct Blob;" not in s:
    s = s.replace("int  g_frame = 0;", "int  g_frame = 0;\nstruct Blob;   /* 前置声明：Arduino 自动插的原型要用到它 */", 1)
    p.write_text(s, encoding="utf-8")
    print("forward decl inserted")
else:
    print("already")
