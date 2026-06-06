"""
app.py — 手语造句网页应用 (Sign -> Sentence), Google 风格界面

功能:
- 实时摄像头：与 demo_webcam 相同的 MediaPipe 手部裁剪 + 抠背景 + 多帧平均
- 自动打字：稳定保持一个手势约 0.7s 自动落字；把手移出画面停顿约 1.4s = 空格
- 结果栏：大号显示正在拼写的句子
- 按钮：空格 / 退格 / 清空（空格/完成/退格/清空的手势版将在你录制数据后加入）
- ✨ AI 纠错：用 Claude 把嘈杂的字母流分词、纠正拼写、补标点 -> 干净句子
  （在界面里粘贴 Anthropic API key 即可）

用法:
    python app.py --checkpoint ./checkpoints/best_model.pth --device cuda
"""
import argparse
import time
import threading
from collections import deque

import numpy as np
import cv2
import torch
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from model.transfer import build_model
from demo_webcam import get_hand_roi, mask_background, preprocess_roi, download_model_if_needed

# ---- 全局状态 ----
MODEL = None
CLASS_NAMES = []
DEVICE = None
DETECTOR = None

# 造句参数
HOLD_SEC = 0.7        # 稳定保持多久落字
SPACE_SEC = 1.4       # 手移出画面多久算空格
CONF_TH = 0.55        # 落字置信度阈值
SMOOTH = 5            # 多帧概率平均窗口
MASK_BG = True        # 抠掉人/墙背景
PROC_W = 460          # 处理/回传用的帧宽度（降采样以降低延迟）

LOCK = threading.Lock()
STATE = {
    "sentence": "",
    "hist": deque(maxlen=SMOOTH),
    "cur": -1,           # 当前稳定预测类别
    "since": 0.0,        # 该预测开始的时间
    "committed": False,  # 是否已落字（需手势改变/离开后才能再次落同一字母）
    "last_hand": 0.0,    # 最近一次检测到手的时间
    "paused": False,     # done 手势切换：暂停/恢复自动打字
}

# 控制手势（落字时执行动作而不是打印文字）
CONTROL = {"space", "done", "backspace", "clear"}


def _apply_token(tok):
    """在持锁状态下调用：把识别到的类别变成文字或动作。"""
    if tok == "done":                       # done = 暂停/恢复录入
        STATE["paused"] = not STATE["paused"]
        return
    if STATE["paused"]:                     # 暂停时只响应 done
        return
    if tok == "space":
        if STATE["sentence"] and not STATE["sentence"].endswith(" "):
            STATE["sentence"] += " "
    elif tok == "backspace":
        STATE["sentence"] = STATE["sentence"][:-1]
    elif tok == "clear":
        STATE["sentence"] = ""
    else:                                   # 普通字母/数字
        STATE["sentence"] += tok

# ---- Claude AI 纠错的系统提示 ----
SYSTEM_PROMPT = (
    "You convert a raw fingerspelling stream from a sign-language recognizer into clean English.\n"
    "The input is mostly uppercase letters and digits, with spaces where the signer paused. "
    "It contains recognition errors: wrong, extra, or missing letters.\n"
    "Your job:\n"
    "- Segment the letters into the most likely words and sentence.\n"
    "- Fix spelling and obvious recognition typos.\n"
    "- Add minimal punctuation and natural capitalization.\n"
    "- Keep digits as numbers when clearly intended.\n"
    "- Do NOT invent information not implied by the letters. If unintelligible, give your best guess.\n"
    "Output ONLY the corrected sentence — no preamble, no quotes, no explanation."
)


def parse_args():
    p = argparse.ArgumentParser(description="Sign -> Sentence web app")
    p.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pth")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    return p.parse_args()


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    num_classes = ckpt.get("num_classes", 36)
    class_names = ckpt.get("classes", [str(i) for i in range(num_classes)])
    model = build_model(num_classes=num_classes, freeze_backbone=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[App] 模型加载成功 | {num_classes} 类")
    return model, class_names


# ---- 实时摄像头帧处理（造句核心）----
def webcam_stream(frame):
    """frame: gradio webcam 给的 numpy RGB。返回 (标注后的帧, 当前句子)。"""
    if frame is None:
        with LOCK:
            return None, STATE["sentence"]
    try:
        h0, w0 = frame.shape[:2]
        if w0 > PROC_W:                      # 降采样：减小计算量和回传体积
            frame = cv2.resize(frame, (PROC_W, int(h0 * PROC_W / w0)))
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
        res = DETECTOR.detect(mp_img)
        now = time.time()
        cur_letter, conf = None, 0.0

        with LOCK:
            if res.hand_landmarks:
                lms = res.hand_landmarks[0]
                roi, bbox = get_hand_roi(bgr, lms, pad_frac=0.15)
                if MASK_BG and roi is not None and bbox is not None:
                    roi = mask_background(bgr, lms, bbox, fill=255)
                if roi is not None and roi.shape[0] > 10 and roi.shape[1] > 10:
                    tensor = preprocess_roi(roi).to(DEVICE)
                    with torch.no_grad():
                        probs = torch.softmax(MODEL(tensor), dim=1).squeeze(0)
                    STATE["hist"].append(probs.detach().cpu())
                    avg = torch.stack(list(STATE["hist"])).mean(dim=0)
                    p, idx = torch.max(avg, dim=0)
                    conf, pred = float(p), int(idx)
                    cur_letter = CLASS_NAMES[pred] if pred < len(CLASS_NAMES) else str(pred)
                    STATE["last_hand"] = now
                    if conf >= CONF_TH:
                        if pred == STATE["cur"]:
                            if (not STATE["committed"]) and (now - STATE["since"] >= HOLD_SEC):
                                _apply_token(cur_letter)
                                STATE["committed"] = True
                        else:
                            STATE["cur"] = pred
                            STATE["since"] = now
                            STATE["committed"] = False
                    if bbox is not None:
                        x1, y1, x2, y2 = bbox
                        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 200, 0), 3)
            else:
                STATE["hist"].clear()
                STATE["cur"] = -1
                STATE["committed"] = False
                # 空格只由 "space" 手势触发，不再用离手停顿计时
            sentence = STATE["sentence"]

        # 叠加当前字母 + 进度
        if cur_letter is not None:
            held = min(1.0, (now - STATE["since"]) / HOLD_SEC) if not STATE["committed"] else 1.0
            col = (0, 200, 255) if cur_letter in CONTROL else (0, 0, 255)
            cv2.putText(bgr, f"{cur_letter.upper()}  {conf:.0%}", (12, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
            cv2.rectangle(bgr, (12, 52), (12 + int(180 * held), 64), col, -1)
            cv2.rectangle(bgr, (12, 52), (192, 64), col, 1)
        else:
            cv2.putText(bgr, "show a hand sign...", (12, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2)
        if STATE["paused"]:
            cv2.putText(bgr, "PAUSED  (sign 'done' to resume)", (12, bgr.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 200, 255), 2)

        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), sentence
    except Exception as e:  # 不要让异常打断视频流
        with LOCK:
            return frame, STATE["sentence"]


# ---- 编辑按钮 ----
def act_space():
    with LOCK:
        if STATE["sentence"] and not STATE["sentence"].endswith(" "):
            STATE["sentence"] += " "
        return STATE["sentence"]


def act_backspace():
    with LOCK:
        STATE["sentence"] = STATE["sentence"][:-1]
        return STATE["sentence"]


def act_clear():
    with LOCK:
        STATE["sentence"] = ""
        return STATE["sentence"], ""


# ---- Claude AI 纠错 ----
def ai_correct(api_key, raw):
    """用 DeepSeek（OpenAI 兼容接口）把嘈杂字母流纠正成干净句子。"""
    raw = (raw or "").strip()
    if not raw:
        return "(还没有内容)"
    if not (api_key or "").strip():
        return "⚠️ 请在上方粘贴 DeepSeek API key。"
    try:
        from openai import OpenAI
    except ImportError:
        return "⚠️ 未安装 openai：pip install openai"
    try:
        client = OpenAI(api_key=api_key.strip(), base_url="https://api.deepseek.com")
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": f"Fingerspelled stream:\n{raw}\n\nReturn only the corrected sentence."},
            ],
            temperature=0.2,
            max_tokens=512,
            stream=False,
        )
        out = (resp.choices[0].message.content or "").strip()
        return out or "(无输出)"
    except Exception as e:
        m = str(e).lower()
        if "401" in m or "authentication" in m or "invalid api key" in m or "unauthorized" in m:
            return "⚠️ DeepSeek API key 无效或未授权。"
        if "402" in m or "insufficient" in m or "balance" in m:
            return "⚠️ DeepSeek 账户余额不足。"
        return f"⚠️ {type(e).__name__}: {e}"


# 强制深色，让 Gradio 自带控件（标签/输入框）也走深色，配合下方蓝色面板
FORCE_DARK_JS = "() => { document.documentElement.classList.add('dark'); document.body.classList.add('dark'); }"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&display=swap');
.gradio-container{max-width:1040px !important;margin:auto !important;font-family:'Outfit',system-ui,sans-serif !important;}
.gradio-container, body, gradio-app{background:linear-gradient(158deg,#1f5da6 0%, #143257 42%, #0a1526 100%) !important;}
#hero{text-align:center;margin:14px 0 8px;}
#hero h1{font-size:2.7rem;font-weight:800;margin:0;background:linear-gradient(90deg,#63b3ff,#2ee6a6);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
#hero p{color:#9fb3d1 !important;margin:6px 0 0;font-size:1.05rem;}
.card{background:rgba(255,255,255,.05) !important;border:1px solid rgba(255,255,255,.10) !important;border-radius:18px !important;box-shadow:0 14px 38px rgba(0,0,0,.40) !important;padding:14px !important;backdrop-filter:blur(6px);}
#sentencebox textarea{font-size:1.9rem;font-weight:600;text-align:center;border-radius:999px;padding:18px 28px;background:rgba(9,20,38,.62) !important;color:#eef4ff !important;border:2px solid rgba(255,255,255,.12) !important;box-shadow:0 12px 32px rgba(0,0,0,.42);font-family:'Outfit';}
#sentencebox textarea::placeholder{color:#7e91b3 !important;font-weight:500;}
#sentencebox textarea:focus{border-color:#2ee6a6 !important;box-shadow:0 14px 36px rgba(46,230,166,.32) !important;outline:none;}
#corrected textarea{font-size:1.4rem;border-radius:16px;background:rgba(16,52,44,.5) !important;border:1px solid rgba(46,230,166,.30) !important;color:#c8f6e7 !important;}
#apikey input{background:rgba(9,20,38,.6) !important;color:#eef4ff !important;border:1px solid rgba(255,255,255,.14) !important;}
.btn{border-radius:13px !important;font-weight:600 !important;border:1px solid rgba(255,255,255,.14) !important;background:rgba(255,255,255,.08) !important;color:#e8eefb !important;box-shadow:0 3px 12px rgba(0,0,0,.35) !important;}
.btn-primary{background:linear-gradient(90deg,#23d27d,#13b889) !important;color:#04241a !important;border:none !important;}
footer{display:none !important;}
"""


def main():
    global MODEL, CLASS_NAMES, DEVICE, DETECTOR
    args = parse_args()
    DEVICE = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    print(f"[App] 推理设备: {DEVICE}")
    MODEL, CLASS_NAMES = load_model(args.checkpoint, DEVICE)

    base = mp_python.BaseOptions(model_asset_path=download_model_if_needed())
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base, num_hands=1,
        min_hand_detection_confidence=0.6, min_tracking_confidence=0.6,
    )
    DETECTOR = mp_vision.HandLandmarker.create_from_options(opts)

    try:
        import gradio as gr
    except ImportError:
        print("[App] 请先安装 Gradio：pip install gradio")
        return

    with gr.Blocks(title="Sign → Sentence") as demo:
        gr.HTML('<div id="hero"><h1>✋ Sign → Sentence</h1>'
                '<p>Fingerspell with your hand — it types for you, then AI cleans it up.</p></div>')

        with gr.Group(elem_classes="card"):
            with gr.Row():
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                               label="Camera", height=300)
                view = gr.Image(label="Detection", height=300)

        sentence = gr.Textbox(label="", placeholder="Your letters appear here as you sign…",
                              lines=2, elem_id="sentencebox")

        with gr.Row():
            b_space = gr.Button("␣ Space", elem_classes="btn")
            b_back = gr.Button("⌫ Backspace", elem_classes="btn")
            b_clear = gr.Button("🗑 Clear", variant="stop", elem_classes="btn")

        with gr.Accordion("✨ AI correction (turn the raw letters into a clean sentence)", open=True):
            api = gr.Textbox(label="DeepSeek API key (kept only in memory)",
                             type="password", placeholder="sk-...", elem_id="apikey")
            b_fix = gr.Button("✨ Correct with AI", variant="primary", elem_classes=["btn", "btn-primary"])
            corrected = gr.Textbox(label="Corrected", lines=2, elem_id="corrected")

        gr.Markdown(
            "**How to use:** hold a sign ~0.7s to type that letter. Your **gestures now work hands-free** — "
            "**space** = add a space · **backspace** = delete last · **clear** = wipe all · "
            "**done** = pause/resume typing. Then hit **✨ Correct with AI** for a clean sentence.\n\n"
            "*The buttons below still work too.*"
        )

        cam.stream(webcam_stream, inputs=[cam], outputs=[view, sentence],
                   stream_every=0.2, show_progress="hidden")
        b_space.click(act_space, outputs=sentence)
        b_back.click(act_backspace, outputs=sentence)
        b_clear.click(act_clear, outputs=[sentence, corrected])
        b_fix.click(ai_correct, inputs=[api, sentence], outputs=corrected)
        demo.load(js=FORCE_DARK_JS)

    demo.launch(server_port=args.port, share=args.share, show_error=True,
                theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), css=CSS)


if __name__ == "__main__":
    main()
