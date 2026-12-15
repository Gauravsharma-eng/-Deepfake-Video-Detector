<p align="center">
  <img src="assets/deepguard_banner.png" alt="DeepGuard: Deepfake Video Detector" width="720">
</p>

<p align="center">
  <b>Don't just detect the fake. See <i>where</i> and <i>why</i> the model suspects it.</b>
</p>

<p align="center">
  <a href="https://deepfake-video-detector-rs.streamlit.app/"><b>🚀 Live Demo</b></a> ·
  <a href="https://linkedin.com/in/gaurav-sharma-aa584a257">LinkedIn</a> ·
  <a href="https://github.com/Gauravsharma-eng">GitHub</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-ResNet50-EE4C2C" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-Face%20Detection-green" alt="OpenCV">
  <img src="https://img.shields.io/badge/Streamlit-App-red" alt="Streamlit">
  <img src="https://img.shields.io/badge/Explainable-Grad--CAM-orange" alt="Grad-CAM">
</p>

# 🛡️ DeepGuard: Deepfake Video Detector

An **explainable** deepfake video detection app built with **PyTorch, OpenCV and Streamlit**. It samples frames from a video, detects and crops the face, classifies each frame as Real or Fake with a **ResNet50** model, and uses **Grad-CAM heatmaps** to show *where* and *why* the model suspects manipulation.

## 🚀 Live Demo

👉 **https://deepfake-video-detector-rs.streamlit.app/**

> ⏳ **If the app is sleeping:** click **"Yes, get this app back up!"** and wait about a minute. Free hosting puts apps to sleep after a period of inactivity.
>
> 🌐 **Best experience in Chrome or Edge.**

**Try it in 3 steps**

1. Open the **Detection Tool** tab.
2. Upload a short video (5 to 15 seconds works best) or paste a video URL.
3. Click analyze and read the verdict, the timeline and the Grad-CAM heatmaps.

<!-- Add a screenshot or demo GIF here, e.g.: ![Demo](assets/demo.gif) -->

## 🎯 Why this project is different

| Typical detector | DeepGuard |
|---|---|
| Shows only "Real" or "Fake" | Shows a **probability**, a **timeline** and an **Uncertain** zone |
| Black-box decision | **Grad-CAM** highlights the face regions behind the decision |
| Fixed cut-off | **Adjustable threshold**: results and charts update instantly |
| Whole frame fed to the model | **Face detected and cropped** first, so the model focuses on the face |

## 🔹 Features

- **Video input:** Upload MP4 / AVI / MOV files (up to 50 MB) or paste a video URL (YouTube or direct links via `yt-dlp`).
- **Face detection + crop:** The largest face in each sampled frame is detected and cropped, so the model focuses on the face instead of the background.
- **Frame-wise AI analysis:** Real vs Fake prediction using a fine-tuned **ResNet50** backbone.
- **Explainability (Grad-CAM):** Heatmaps highlight the facial regions that pushed the model towards "fake".
- **Threshold-aware results:** Frames are labelled Real / Fake / Uncertain using an adjustable decision threshold. Changing the slider after analysis updates the verdict and charts instantly.
- **Overall verdict card:** Likely Real / Likely Fake / Inconclusive, based on the average fake probability across the video.
- **Timeline chart:** See *when* in the video the fake probability rises.
- **Most suspicious frames:** The top frames with their Grad-CAM overlays.
- **Downloadable report:** Export per-frame results (CSV) and a text summary.
- **Model Performance page:** Architecture, evaluation metrics and known limitations.
- **Privacy-friendly:** Videos are processed temporarily and deleted afterwards. Nothing is stored.
- **Performance-friendly:** Configurable frame sampling and max analysis length; uses GPU automatically if available.
- **Dark themed UI** with a custom animated home page.

## 🧠 How It Works

```
Video → Frame sampling → Face detection → Crop 224×224 → ResNet50 → P(fake) → Aggregation → Verdict
                                                              └→ Grad-CAM heatmap
```

1. Every N-th frame is sampled from the video.
2. The face is detected (OpenCV Haar cascade) and cropped with a margin. If no face is found, the full frame is used.
3. ResNet50 outputs the probability that the frame is fake.
4. Each frame is labelled using the decision threshold `t`:

| Condition | Frame label |
|---|---|
| `P(fake) ≥ t` | 🔴 Fake |
| `P(fake) ≤ 1 − t` | 🟢 Real |
| otherwise | 🟡 Uncertain |

5. The video-level verdict is based on the average fake probability across the sampled frames.

## 🛠️ Technologies Used

| Technology | Role |
|---|---|
| Python 3.11 | Core language |
| PyTorch & torchvision | ResNet50 model, inference and Grad-CAM |
| OpenCV | Video processing and face detection |
| Streamlit | Web interface and deployment |
| Matplotlib, Pandas | Charts, tables and reports |
| yt-dlp | Video URL input |
| CSS/HTML | Custom dark UI |

## 📁 File Structure

```
.
├── assets/
│   ├── deepguard_banner.png
│   └── deepguard_icon.png
├── checkpoints/
│   └── model_best.pth       # Trained model weights (~89.9 MB)
├── .streamlit/
│   └── config.toml          # Dark theme configuration
├── detector.py              # Main Streamlit application
├── requirements.txt         # Python dependencies
├── packages.txt             # System dependencies (libgl1)
└── README.md                # Project documentation
```

## ⚡ How to Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/Gauravsharma-eng/-Deepfake-Video-Detector.git deepfake-video-detector
   cd deepfake-video-detector
   ```

2. **Install dependencies** (Python 3.11 recommended)
   ```bash
   pip install -r requirements.txt
   ```
   > `opencv-python-headless` is pinned below version 5 because OpenCV 5 moved the Haar `CascadeClassifier` used for face detection into `opencv_contrib`.

3. **Run the app**
   ```bash
   streamlit run detector.py
   ```

## ⚠️ Limitations

- This is a **frame-level** model: it does not use temporal cues such as blinking patterns or lip-sync.
- Accuracy depends on the training data. Unseen manipulation methods or heavy compression can reduce performance.
- Haar-cascade face detection can miss side-profile, very small or occluded faces (the full frame is analysed as a fallback).
- Grad-CAM shows where the model looked, not a guarantee that the region is actually manipulated.
- Results are probability estimates and **not conclusive proof** that a video is real or fake.

## 🔮 Future Improvements

- Temporal model (video-level cues such as blinking and lip-sync)
- Stronger face detector (for side-profile and small faces)
- Training on more manipulation methods and datasets
- Audio-visual consistency checks

## 👤 Author

**Gaurav Sharma**, AI/ML Engineer
Final Year B.Tech Student at VITM, Gwalior
[LinkedIn](https://linkedin.com/in/gaurav-sharma-aa584a257) · [GitHub](https://github.com/Gauravsharma-eng)

⭐ If you found this project useful, please give it a star!
