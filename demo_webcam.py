"""
demo_webcam.py — 实时摄像头手语识别 Demo
- OpenCV 捕获摄像头帧
- MediaPipe Tasks API (0.10.x+) 检测手部 ROI
- MobileNetV2 CNN 识别手势
- 实时叠加显示结果

用法:
    python demo_webcam.py --checkpoint ./checkpoints/best_model.pth
"""

import os
import argparse
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from model.transfer import build_model

# ImageNet 归一化参数（与训练时一致）
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 手部 21 关键点骨架连接
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def parse_args():
    parser = argparse.ArgumentParser(description="CSL 实时摄像头 Demo")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pth",
                        help="训练好的模型权重路径")
    parser.add_argument("--cam_id", type=int, default=0, help="摄像头 ID")
    parser.add_argument("--device", type=str, default="auto",
                        help="推理设备: 'auto' / 'cuda' / 'cpu'")
    parser.add_argument("--conf_threshold", type=float, default=0.6,
                        help="显示结果的置信度阈值")
    parser.add_argument("--roi_pad", type=float, default=0.15,
                        help="ROI 方形裁剪的padding比例（相对手部包围盒）")
    parser.add_argument("--smooth_window", type=int, default=7,
                        help="多帧概率平均的窗口大小（帧数）")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                        help="测试时增强：叠加水平翻转视图（--no-tta 关闭）")
    parser.add_argument("--debug", action="store_true",
                        help="保存实时裁剪图+预测到 debug_frames/ 供诊断")
    parser.add_argument("--mask_bg", action=argparse.BooleanOptionalAction, default=True,
                        help="用手部关键点抠掉背景(人/墙)，只留手部+白底，贴近训练数据（--no-mask-bg 关闭）")
    return parser.parse_args()


def download_model_if_needed():
    """下载 MediaPipe 手部模型文件"""
    model_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(model_dir, "hand_landmarker.task")

    if not os.path.exists(model_path):
        print(f"[Demo] 正在下载手部模型...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print(f"[Demo] 模型下载完成: {model_path}")
    return model_path


def load_model(checkpoint_path: str, device: torch.device):
    """加载训练好的 CNN 模型"""
    print(f"[Demo] 加载 CNN 模型: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    num_classes = checkpoint.get("num_classes", 27)
    class_names = checkpoint.get("classes", [str(i) for i in range(num_classes)])

    model = build_model(num_classes=num_classes, freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"[Demo] CNN 加载成功 | {num_classes} 类 | Val Acc: {checkpoint.get('val_acc', 'N/A')}")
    return model, class_names


def preprocess_roi(roi_bgr: np.ndarray) -> torch.Tensor:
    """对手部 ROI 做预处理，返回归一化 tensor (1, 3, 224, 224)"""
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi_pil = Image.fromarray(roi_rgb)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor = transform(roi_pil)
    return tensor.unsqueeze(0)


def get_hand_roi(frame, hand_landmarks, pad_frac=0.15):
    """根据手部关键点计算【方形】包围盒并裁剪。

    方形裁剪可避免 Resize(224,224) 时的拉伸变形，更接近训练时的手部裁剪风格。

    Args:
        frame: 原始帧 (H, W, 3)
        hand_landmarks: MediaPipe Tasks API 返回的 NormalizedLandmark 列表
        pad_frac: 相对手部包围盒边长向外扩展的比例

    Returns:
        roi: 裁剪的手部区域, bbox: (x1, y1, x2, y2)
    """
    h, w, _ = frame.shape

    xs = [lm.x * w for lm in hand_landmarks]
    ys = [lm.y * h for lm in hand_landmarks]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

    # 以手部中心为基准，取最长边构造方形区域 + 比例padding
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad_frac)
    half = side / 2.0

    l = max(0, int(cx - half))
    t = max(0, int(cy - half))
    r = min(w, int(cx + half))
    b = min(h, int(cy + half))

    if r <= l or b <= t:
        return None, None

    return frame[t:b, l:r], (l, t, r, b)


def mask_background(frame, hand_landmarks, bbox, dilate_frac=0.25, fill=255):
    """用手部关键点凸包把背景(人/墙)抠掉，裁剪区域内只留手部、其余填白。

    训练数据里手部多为干净/白底，实时画面却有人和墙做背景，分布差异大。
    用 21 个关键点的凸包(适当膨胀)作为手部掩码，把掩码外填成白色，使输入
    更接近训练分布，从而显著提升真实摄像头下的识别准确率。
    """
    h, w, _ = frame.shape
    pts = np.array([[int(lm.x * w), int(lm.y * h)] for lm in hand_landmarks], dtype=np.int32)
    hull = cv2.convexHull(pts)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    # 按手部尺寸膨胀，覆盖指尖/手缘等关键点之外的部分
    x1, y1, x2, y2 = bbox
    k = max(9, int(max(x2 - x1, y2 - y1) * dilate_frac))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.dilate(mask, kernel)
    roi = frame[y1:y2, x1:x2].copy()
    m = mask[y1:y2, x1:x2]
    roi[m == 0] = fill
    return roi


def draw_landmarks(frame, hand_landmarks):
    """手动绘制 21 个关键点和骨架连接线"""
    h, w, _ = frame.shape
    lm_list = []

    for lm in hand_landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        lm_list.append((cx, cy))
        # 实心红点
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        # 白边
        cv2.circle(frame, (cx, cy), 6, (255, 255, 255), 1)

    # 绿色骨架线
    for i, j in HAND_CONNECTIONS:
        if i < len(lm_list) and j < len(lm_list):
            cv2.line(frame, lm_list[i], lm_list[j], (0, 255, 0), 2)


def draw_results(frame, bbox, confidence, class_name, hand_landmarks):
    """在帧上绘制识别结果：包围盒 + 类别标签 + 手部关键点"""
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"{class_name} ({confidence:.1%})"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    if hand_landmarks is not None:
        draw_landmarks(frame, hand_landmarks)


def run_webcam_demo():
    args = parse_args()

    # ---- 设备 ----
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[Demo] 推理设备: {device}")

    # ---- 下载模型 + 加载 CNN ----
    print("[Demo] 注意：CNN 模型未训练时可用 --checkpoint none 跳过 CNN 推理")
    model, class_names = None, None
    if args.checkpoint.lower() != "none" and os.path.exists(args.checkpoint):
        model, class_names = load_model(args.checkpoint, device)
    else:
        print("[Demo] 跳过 CNN 模型加载（仅手部检测模式）")
        class_names = [str(i) for i in range(27)]

    # ---- 初始化 MediaPipe (新版 Tasks API) ----
    model_path = download_model_if_needed()
    base_options = python.BaseOptions(model_asset_path=model_path)
    mp_options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,                          # 支持双手
        min_hand_detection_confidence=0.5,    # 更易检测到手
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(mp_options)

    # ---- 启动摄像头 ----
    cap = cv2.VideoCapture(args.cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 (ID={args.cam_id})！")
    # 提高分辨率，手部细节更清晰
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n" + "=" * 60)
    print("  🖐  CSL 实时手语识别 Demo")
    print("  按 'q' 退出 | 按 's' 截图")
    if model is None:
        print("  ⚠️  CNN 模型未加载，仅显示手部检测")
    print("=" * 60 + "\n")

    frame_count = 0
    prob_hist = deque(maxlen=args.smooth_window)  # 仅对主手(画面中最大的手)做多帧平滑

    def bbox_area(lms):
        xs = [lm.x for lm in lms]; ys = [lm.y for lm in lms]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    def classify(roi):
        tensor = preprocess_roi(roi).to(device)
        with torch.no_grad():
            logits = model(tensor)
            if args.tta:  # 测试时增强：叠加水平翻转视图
                logits = logits + model(torch.flip(tensor, dims=[3]))
        return torch.softmax(logits, dim=1).squeeze(0).detach().cpu()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = detector.detect(mp_image)

        primary_name, primary_conf, primary_top3 = None, 0.0, []
        # 最大的手作为"主手"，做多帧平滑；其余手即时识别
        hands = sorted(result.hand_landmarks, key=bbox_area, reverse=True) if result.hand_landmarks else []
        if not hands:
            prob_hist.clear()

        for hi, lms in enumerate(hands):
            roi, bbox = get_hand_roi(frame, lms, pad_frac=args.roi_pad)
            if roi is None or roi.shape[0] <= 10 or roi.shape[1] <= 10:
                continue
            if args.mask_bg:
                roi = mask_background(frame, lms, bbox, fill=255)

            name, conf = "Hand", 0.0
            if model is not None:
                probs = classify(roi)
                if hi == 0:  # 主手：多帧概率平均，稳定不抖
                    prob_hist.append(probs)
                    avg = torch.stack(list(prob_hist)).mean(dim=0)
                else:        # 其它手：即时预测
                    avg = probs
                t3p, t3i = torch.topk(avg, min(3, avg.numel()))
                conf = float(t3p[0]); idx = int(t3i[0])
                name = class_names[idx] if idx < len(class_names) else str(idx)
                if hi == 0:
                    primary_conf = conf
                    primary_name = name if conf >= args.conf_threshold else None
                    primary_top3 = [(class_names[int(j)] if int(j) < len(class_names) else str(int(j)), float(p))
                                    for p, j in zip(t3p, t3i)]
                if args.debug and hi == 0 and frame_count % 8 == 0:
                    os.makedirs("debug_frames", exist_ok=True)
                    cv2.imwrite(f"debug_frames/pred_{name}_{conf:.2f}_{frame_count:05d}.jpg", roi)

            disp = name if (model is not None and conf >= args.conf_threshold) else "Hand"
            draw_results(frame, bbox, conf, disp, lms)

        # 顶部状态 + 主手 Top-3
        cv2.putText(frame, "CSL Demo | Q: quit | S: screenshot",
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if model is None:
            status = "Hand Detection Mode (no CNN)"
        elif primary_name is not None:
            status = f"Detected: {primary_name} ({primary_conf:.1%})"
        elif hands:
            status = "Low confidence..."
        else:
            status = "Show a hand..."
        cv2.putText(frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for i, (nm, p) in enumerate(primary_top3):
            cv2.putText(frame, f"{i+1}. {nm}  {p:.0%}", (10, 62 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

        cv2.imshow("CSL Demo - Real-time Sign Language Recognition", frame)
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[Demo] 退出")
            break
        elif key == ord('s'):
            filename = f"screenshot_{frame_count:04d}.jpg"
            cv2.imwrite(filename, frame)
            print(f"[Demo] 截图: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print(f"[Demo] 共处理 {frame_count} 帧")


if __name__ == "__main__":
    run_webcam_demo()
