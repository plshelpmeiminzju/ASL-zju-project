# ✋ Sign → Sentence — ASL Fingerspelling Recognizer

A real-time American Sign Language (ASL) fingerspelling recognizer that turns hand signs into text.
It detects your hand with **MediaPipe**, classifies the sign with a **MobileNetV2** CNN (PyTorch,
transfer learning), and assembles the letters into a sentence — with optional **AI typo/grammar
correction** via the DeepSeek API.

Recognizes **40 classes**: digits `0–9`, letters `A–Z`, and 4 control gestures
(`space`, `done`, `backspace`, `clear`).

## ✨ Features
- **Real-time webcam recognition** with hand cropping + background masking + multi-frame smoothing.
- **Sign → Sentence**: hold a sign to type it; dedicated **gestures** for space / backspace / clear /
  pause (`done`) — fully hands-free.
- **Personalization**: record your own samples and fine-tune so it nails *your* camera and hands.
- **Web app** (Gradio) and a native **OpenCV demo**.
- **AI correction**: clean a noisy letter stream (e.g. `HELXOWORLT`) into `hello world` with DeepSeek.

## 🗂️ Project layout
```
app.py              # Gradio web app: live webcam -> sentence + DeepSeek correction
demo_webcam.py      # Native OpenCV real-time demo
train.py            # Train MobileNetV2 from scratch on dataset/
finetune.py         # Fine-tune on your own captured samples (same classes)
finetune_grow.py    # Grow the model with NEW classes (e.g. control gestures)
capture_samples.py  # Record your own hand-sign samples from the webcam
evaluate.py         # Evaluate a checkpoint on a test set
model/transfer.py   # MobileNetV2 transfer-learning model
data/               # Dataset loader + augmentation
checkpoints/        # Trained weights (best_model.pth)
```
> Datasets, source `.zip`s, and the `_wheels/` cache are git-ignored (they're large). The webcam
> demos work with the included `checkpoints/best_model.pth`.

## 🚀 Setup
```bash
# Python 3.10+ recommended
pip install -r requirements.txt
# For an NVIDIA GPU (recommended), install the CUDA build of torch first:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## ▶️ Usage
```bash
# Web app (image + live webcam, sentence builder, AI correction)
python app.py --checkpoint ./checkpoints/best_model.pth --device cuda
#   -> open http://127.0.0.1:7860   (paste a DeepSeek API key for AI correction)

# Native real-time demo
python demo_webcam.py --checkpoint ./checkpoints/best_model.pth --device cuda

# Train from your own dataset/ (folders per class: dataset/A/*.jpg, dataset/0/*.jpg, ...)
python train.py --data_dir ./dataset --epochs 18 --device cuda

# Personalize: record your signs, then fine-tune
python capture_samples.py --target 50      # press a letter/number key (or , . - = for controls)
python finetune.py                          # adapt existing classes to your camera
python finetune_grow.py                     # add new gesture classes (space/done/backspace/clear)
```

## 🧠 How it works
1. **MediaPipe HandLandmarker** finds the hand → square crop, background masked to white.
2. **MobileNetV2** (ImageNet-pretrained, fine-tuned) classifies the 224×224 crop into one of 40 classes.
3. **Frame averaging + test-time hold** stabilize the prediction before committing a character.
4. **DeepSeek** (OpenAI-compatible API) optionally segments/spell-checks the letter stream into a sentence.

## 📊 Notes on accuracy
Trained with transfer learning + strong augmentation. Because a model only generalizes to data it has
seen, **the biggest real-world gain comes from recording your own samples and fine-tuning** — this
adapts the model to your specific camera, lighting, and hands. `J` and `Z` involve motion, so they're
inherently ambiguous from a single frame.

## License
MIT (do whatever, no warranty).
