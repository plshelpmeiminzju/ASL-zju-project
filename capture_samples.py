"""
capture_samples.py — 采集你自己的手语样本，用于微调（缩小"摄像头域差"）。

它用与 demo_webcam.py 完全相同的 MediaPipe 方形手部裁剪，所以采到的图片和
推理时模型看到的输入一致 —— 这正是提升真实摄像头准确率的关键。

用法:
    python capture_samples.py

操作（窗口获得焦点时按键）:
    - 按 字母键 a-z  -> 采集 A-Z；按 数字键 0-9 -> 采集 0-9
      （按一次开始连拍该类，采到 --target 张自动停止）
    - 空格 SPACE     -> 提前停止当前连拍
    - ESC            -> 退出（不能用 q，q 用来录字母 Q）
建议：每个手势采集时手稍微移动/转动/远近变化，光线背景多样一点，泛化更好。
"""
import os
import argparse
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from demo_webcam import get_hand_roi, download_model_if_needed

# 控制手势（多字符类别）用专用按键录制：, = space  . = done  - = backspace  = = clear
SPECIAL_KEYS = {',': 'space', '.': 'done', '-': 'backspace', '=': 'clear'}
CLASSES = ([str(i) for i in range(10)]
           + [chr(c) for c in range(ord('A'), ord('Z') + 1)]
           + list(SPECIAL_KEYS.values()))


def parse_args():
    p = argparse.ArgumentParser(description="采集自定义手语样本")
    p.add_argument("--out_dir", type=str, default="dataset_custom", help="保存目录")
    p.add_argument("--cam_id", type=int, default=0, help="摄像头 ID")
    p.add_argument("--target", type=int, default=50, help="每次连拍采集的样本数")
    p.add_argument("--every", type=int, default=2, help="每隔几帧保存一张")
    p.add_argument("--roi_pad", type=float, default=0.15, help="方形裁剪padding比例")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    counts = {}
    for c in CLASSES:
        d = os.path.join(args.out_dir, c)
        os.makedirs(d, exist_ok=True)
        counts[c] = len([f for f in os.listdir(d) if f.lower().endswith(".jpg")])

    model_path = download_model_if_needed()
    base = python.BaseOptions(model_asset_path=model_path)
    opts = vision.HandLandmarkerOptions(
        base_options=base, num_hands=1,
        min_hand_detection_confidence=0.6, min_tracking_confidence=0.6,
    )
    detector = vision.HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(args.cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 (ID={args.cam_id})")

    print("\n" + "=" * 60)
    print("  采集自定义样本 | a-z/0-9 录字母数字 |  , = space   . = done   - = backspace   = = clear")
    print("  空格 = 停止当前连拍   ESC = 退出")
    print("=" * 60 + "\n")

    recording = None       # 当前正在录制的类别
    burst = 0              # 本次连拍已采集数
    frame_i = 0

    def keychar_to_class(k):
        if k == 255 or k < 0:
            return None
        ch = chr(k) if 0 <= k < 256 else ""
        if ch in SPECIAL_KEYS:
            return SPECIAL_KEYS[ch]
        if ch.isdigit():
            return ch
        if ch.isalpha():
            return ch.upper()
        return None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)

        roi, bbox = None, None
        if res.hand_landmarks:
            roi, bbox = get_hand_roi(frame, res.hand_landmarks[0], pad_frac=args.roi_pad)
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                color = (0, 0, 255) if recording else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 连拍保存
        saved_flash = False
        if recording is not None and roi is not None and roi.shape[0] > 10 and roi.shape[1] > 10:
            frame_i += 1
            if frame_i % args.every == 0:
                idx = counts[recording]
                fn = os.path.join(args.out_dir, recording, f"cap_{recording}_{idx:04d}.jpg")
                cv2.imwrite(fn, roi)
                counts[recording] += 1
                burst += 1
                saved_flash = True
                if burst >= args.target:
                    recording = None
                    burst = 0

        # ROI 预览（右上角）
        if roi is not None and roi.size > 0:
            try:
                thumb = cv2.resize(roi, (140, 140))
                frame[10:150, frame.shape[1] - 150:frame.shape[1] - 10] = thumb
                cv2.rectangle(frame, (frame.shape[1] - 150, 10), (frame.shape[1] - 10, 150),
                              (255, 255, 255), 1)
            except Exception:
                pass

        # 文字提示
        if recording is not None:
            txt = f"REC '{recording}'  {burst}/{args.target}  (total {recording}={counts[recording]})"
            tcol = (0, 0, 255)
        else:
            txt = "a-z/0-9   |   ,=space  .=done  -=back  ==clear"
            tcol = (0, 255, 0)
        if saved_flash:
            cv2.circle(frame, (25, 25), 10, (0, 0, 255), -1)
        cv2.putText(frame, txt, (45, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, tcol, 2)
        cv2.putText(frame, "SPACE: stop   ESC: quit", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Capture Samples - hold a sign and press its key", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # 仅用 ESC 退出（不能用 q，否则无法录字母 Q）
            break
        elif key == ord(' '):
            recording = None
            burst = 0
        else:
            c = keychar_to_class(key)
            if c is not None and c in counts:
                recording = c
                burst = 0

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    total = sum(counts.values())
    nonzero = {k: v for k, v in counts.items() if v > 0}
    print(f"\n[Capture] 共保存 {total} 张，覆盖 {len(nonzero)} 类")
    print("[Capture] 每类数量:", dict(sorted(nonzero.items())))
    print(f"[Capture] 样本已存到 ./{args.out_dir}/  ——  接下来运行微调： python finetune.py")


if __name__ == "__main__":
    main()
