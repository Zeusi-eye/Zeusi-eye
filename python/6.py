import cv2
import mediapipe as mp
import numpy as np
import math
import os
import random  # 新增：用于气球的随机颜色、大小和速度
import tkinter as tk 
from PIL import Image, ImageDraw, ImageFont

# ================= 1. 获取屏幕尺寸并设置窗口 =================
def get_screen_size():
    root = tk.Tk()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.destroy()
    return sw, sh

SCREEN_W, SCREEN_H = get_screen_size()

# 逻辑计算画布大小 (保持恒定，确保粒子效果一致)
W, H = 1920, 1080

# 默认启动窗口大小 (80% 屏幕)
WIN_W = int(SCREEN_W * 0.8)
WIN_H = int(SCREEN_H * 0.8)
START_X = int(SCREEN_W * 0.1)
START_Y = int(SCREEN_H * 0.1)

# ================= 2. 配置参数 =================
NUM_PARTICLES = 30000 
PARTICLE_SIZE = 2
SPEED = 0.55      
FRICTION = 0.75   
EXPLOSION = 50    
MONSTER_TARGET_HEIGHT = int(H * 0.45) 

IMG_PATHS = {"1": "1.png", "2": "2.png", "3": "3.png", "5": "5.png", "0": "0.png"}

# ================= 3. 图像处理引擎 (去黑边+高度对齐) =================
def load_and_clean_monster(path, target_h, is_m1=False):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None: raise Exception(f"找不到文件: {path}")

    bgr = img[:, :, :3] if img.shape[2] == 4 else img
    alpha = img[:, :, 3] if img.shape[2] == 4 else np.ones(img.shape[:2], dtype=np.uint8) * 255

    # 极严去黑边
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, tight_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    combined_mask = cv2.bitwise_and(alpha, tight_mask)

    ys, xs = np.where(combined_mask > 0)
    if len(ys) > 0:
        bgr = bgr[ys.min():ys.max(), xs.min():xs.max()]
        alpha = combined_mask[ys.min():ys.max(), xs.min():xs.max()]

    if is_m1: # 1号怪兽眼部强化
        h_tmp, w_tmp = bgr.shape[:2]
        er, pr = int(w_tmp * 0.22), int(w_tmp * 0.06)
        ey, lx, rx = int(h_tmp * 0.20), int(w_tmp * 0.35), int(w_tmp * 0.68)
        for x_p in [lx, rx]:
            cv2.circle(bgr, (x_p, ey), er, (255, 255, 255), -1)
            cv2.circle(alpha, (x_p, ey), er, 255, -1)
        cv2.circle(bgr, (lx + 5, ey + 5), pr, (0, 0, 0), -1)
        cv2.circle(bgr, (rx - 5, ey + 5), pr, (0, 0, 0), -1)

    ratio = target_h / bgr.shape[0]
    nw = int(bgr.shape[1] * ratio)
    bgr = cv2.resize(bgr, (nw, target_h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (nw, target_h), interpolation=cv2.INTER_AREA)
    return bgr, alpha

def char_to_pts(bgr, alpha, ox=0, oy=0, force_split=False):
    ys, xs = np.where(alpha > 10)
    pts = np.column_stack([xs + ox, ys + oy]).astype(np.float32)
    cols = bgr[ys, xs].astype(np.float32)
    if force_split:
        for i in range(len(pts)):
            cols[i] = [60, 60, 255] if pts[i, 0] < W // 2 else [180, 105, 255]
    idx = np.random.choice(len(pts), NUM_PARTICLES, replace=True)
    return pts[idx], cols[idx]

# ================= 4. 状态生成 =================
def create_IHU():
    pil_img = Image.new("RGB", (W, H), (0, 0, 0))
    draw = ImageDraw.Draw(pil_img)
    font_path = "C:/Windows/Fonts/timesbd.ttf" if os.name == 'nt' else "/Library/Fonts/Times New Roman Bold.ttf"
    try: font = ImageFont.truetype(font_path, 450)
    except: font = ImageFont.load_default()
    draw.text((W//2 - 650, H//2 - 280), "I", font=font, fill=(255, 255, 255))
    draw.text((W//2 + 380, H//2 - 280), "U", font=font, fill=(255, 255, 255))
    canvas = np.array(pil_img)
    for t in np.linspace(0, 2*np.pi, 6000):
        x, y = 16 * np.sin(t)**3, (13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t))
        px, py = int(W//2 + x*23), int(H//2 - y*23)
        if 0 <= px < W and 0 <= py < H: cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1)
    alpha = np.zeros((H, W), dtype=np.uint8)
    alpha[cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 10] = 255
    return char_to_pts(canvas, alpha, force_split=True)

def create_520():
    h_s = int(MONSTER_TARGET_HEIGHT * 0.85)
    img5, a5 = load_and_clean_monster(IMG_PATHS["5"], h_s)
    img2, a2 = load_and_clean_monster(IMG_PATHS["2"], h_s)
    img0, a0 = load_and_clean_monster(IMG_PATHS["0"], h_s)
    canvas, mask = np.zeros((H, W, 3), dtype=np.uint8), np.zeros((H, W), dtype=np.uint8)
    gap, total_w = 50, img5.shape[1] + img2.shape[1] + img0.shape[1] + 100
    cur_x, cy = (W - total_w) // 2, H // 2
    for b, a in [(img5, a5), (img2, a2), (img0, a0)]:
        y_off = cy - b.shape[0] // 2
        canvas[y_off:y_off+b.shape[0], cur_x:cur_x+b.shape[1]] = b
        mask[y_off:y_off+b.shape[0], cur_x:cur_x+b.shape[1]] = a
        cur_x += b.shape[1] + gap
    return char_to_pts(canvas, mask)

# ================= 5. 手势识别逻辑 =================
def get_accurate_gesture(hand_landmarks):
    lm = hand_landmarks.landmark
    base_dist = math.hypot(lm[0].x - lm[5].x, lm[0].y - lm[5].y)
    tips, pips = [8, 12, 16, 20], [6, 10, 14, 18]
    fingers_up = [lm[t].y < lm[p].y for t, p in zip(tips, pips)]
    pinch_dist = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
    if pinch_dist < base_dist * 0.4: return "520"
    thumb_open = math.hypot(lm[4].x - lm[5].x, lm[4].y - lm[5].y) > base_dist * 0.6
    if fingers_up == [True, False, False, False]: return "1"
    if fingers_up == [True, True, False, False]: return "2"
    if fingers_up == [True, True, True, False]: return "3"
    if fingers_up == [True, True, True, True] and thumb_open: return "IHU"
    return None

# ================= 新增：动态气球物理类 =================
class Balloon:
    def __init__(self, w, h):
        self.x = random.randint(150, w - 150)        # 屏幕内随机水平位置
        self.y = h + random.randint(20, 100)         # 从屏幕最底下开始生成
        self.size = random.randint(25, 45)           # 气球大小随机
        self.speed = random.uniform(3.0, 7.0)        # 向上飘的速度
        self.sway_speed = random.uniform(0.02, 0.05) # 左右飘动的频率
        self.sway_amp = random.uniform(2.0, 5.0)     # 左右飘动的幅度
        self.phase = random.uniform(0, math.pi * 2)  # 飘动正弦曲线的初始相位
        
        # 预设多种明亮的色彩 (BGR格式)
        self.color = random.choice([
            (102, 102, 255), (255, 153, 204), (255, 255, 102), 
            (102, 255, 102), (51, 204, 255),  (204, 153, 255),
            (0, 165, 255),   (255, 100, 100), (150, 250, 150)
        ])
        self.string_length = random.randint(80, 150) # 丝线的长度

    def update(self):
        self.y -= self.speed                         # 向上升
        self.phase += self.sway_speed                # 推进正弦相位
        self.x += math.sin(self.phase) * self.sway_amp # 水平左右摇摆

    def draw(self, img):
        cx, cy = int(self.x), int(self.y)
        
        # 1. 绘制弯曲抖动的丝线
        string_pts = []
        for i in range(self.string_length):
            # 丝线有自己的小波动
            sx = cx + int(math.sin(self.phase * 2 + i * 0.04) * 5)
            sy = cy + self.size + i
            string_pts.append([sx, sy])
        cv2.polylines(img, [np.array(string_pts, np.int32).reshape((-1, 1, 2))], False, (200, 200, 200), 1, cv2.LINE_AA)

        # 2. 绘制气球本体 (椭圆)
        cv2.ellipse(img, (cx, cy), (int(self.size * 0.85), self.size), 0, 0, 360, self.color, -1, cv2.LINE_AA)
        
        # 3. 添加气球侧面的高光 (让它看起来像真实的橡胶气球)
        cv2.ellipse(img, (cx - int(self.size*0.35), cy - int(self.size*0.4)), 
                    (int(self.size*0.15), int(self.size*0.3)), -20, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)

        # 4. 绘制底部的打结处 (小三角形)
        pts = np.array([
            [cx, cy + self.size],
            [cx - 6, cy + self.size + 12],
            [cx + 6, cy + self.size + 12]
        ], np.int32)
        cv2.fillPoly(img, [pts], self.color, cv2.LINE_AA)

# ================= 6. 主程序运行 =================
print(f"检测到屏幕分辨率: {SCREEN_W}x{SCREEN_H}，正在初始化...")
states = {}
for k in ["1", "2", "3", "5", "0"]:
    b, a = load_and_clean_monster(IMG_PATHS[k], MONSTER_TARGET_HEIGHT, is_m1=(k=="1"))
    states[k] = char_to_pts(b, a, (W-b.shape[1])//2, (H-b.shape[0])//2)
states["520"], states["IHU"] = create_520(), create_IHU()

hands_engine = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.8)

pos = np.random.rand(NUM_PARTICLES, 2).astype(np.float32) * [W, H]
vel = np.zeros((NUM_PARTICLES, 2), dtype=np.float32)
targets, colors = states["1"]
current_state = "1"

# 新增：记录当前活跃的气球数组
active_balloons = []

# --- 窗口初始化逻辑 ---
cv2.namedWindow("Monster World", cv2.WINDOW_NORMAL) 
cv2.resizeWindow("Monster World", WIN_W, WIN_H)    
cv2.moveWindow("Monster World", START_X, START_Y)  

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.resize(cv2.flip(frame, 1), (W, H))
    display = cv2.addWeighted(cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), 0.25, np.full((H,W,3), 40, np.uint8), 0.75, 0)

    res = hands_engine.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    new_s = get_accurate_gesture(res.multi_hand_landmarks[0]) if res.multi_hand_landmarks else None

    if new_s and new_s in states and new_s != current_state:
        current_state = new_s
        targets, colors = states[new_s]
        vel += (np.random.rand(NUM_PARTICLES, 2).astype(np.float32) - 0.5) * EXPLOSION

    vel = vel * FRICTION + (targets - pos) * SPEED
    pos += vel
    p = pos.astype(np.int32)
    mask = (p[:, 0] >= 0) & (p[:, 0] < W - 2) & (p[:, 1] >= 0) & (p[:, 1] < H - 2)
    p_v, c_v = p[mask], colors[mask]
    
    # 渲染粒子
    for dx, dy in [(0,0), (1,0), (0,1), (1,1)]: display[p_v[:, 1]+dy, p_v[:, 0]+dx] = c_v

    # ================= 新增：气球生成与渲染逻辑 =================
    # 只要当前手势是 520 或 IHU，就源源不断地生成气球 (控制概率防止过多)
    if current_state in ["520", "IHU"]:
        if random.random() < 0.15: # 每帧 15% 概率生成新气球，可自行调整疏密
            active_balloons.append(Balloon(W, H))
            
    # 绘制并更新气球
    surviving_balloons = []
    for balloon in active_balloons:
        balloon.update()
        balloon.draw(display)
        # 只要气球的丝线还没完全飞出屏幕顶部，就保留它
        if balloon.y + balloon.size + balloon.string_length > 0:
            surviving_balloons.append(balloon)
    active_balloons = surviving_balloons # 清理已经飞走的，防止内存溢出
    # =========================================================

    cv2.imshow("Monster World", display)
    if cv2.waitKey(1) in [27, ord('q')]: break

cap.release()
cv2.destroyAllWindows()