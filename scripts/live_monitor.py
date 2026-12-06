import threading, time, tkinter as tk
import numpy as np, rclpy
from PIL import Image, ImageTk
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as Msg

latest = {"img": None, "n": 0}
class N(Node):
    def __init__(s):
        super().__init__("monitor_view")
        s.create_subscription(Msg, "/camera_detect_image", s.cb, qos_profile_sensor_data)
    def cb(s, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        if m.encoding == "bgr8": a = a[..., ::-1]
        latest["img"] = Image.fromarray(np.ascontiguousarray(a[..., :3])).resize((960, 540)); latest["n"] += 1
rclpy.init(); node = N()
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
root = tk.Tk(); root.title("Detector monitor (/camera_detect_image)")
lab = tk.Label(root); lab.pack(); info = tk.Label(root, text="waiting..."); info.pack()
t0, n0 = time.time(), 0
def tick():
    global t0, n0
    if not rclpy.ok():
        root.destroy(); return
    if latest["img"] is not None:
        ph = ImageTk.PhotoImage(latest["img"]); lab.configure(image=ph); lab.image = ph
    dt = time.time() - t0
    if dt >= 1: info.configure(text=f"{(latest['n']-n0)/dt:.1f} fps"); t0, n0 = time.time(), latest["n"]
    root.after(50, tick)
tick(); root.mainloop()
