"""Five-model DeepFake detector: live webcam + image upload comparison."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hashlib
import io
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

# Let TF grow GPU memory instead of grabbing all of it (5 models on a 4 GB card).
# Must run before TF initialises the GPU; on a Streamlit rerun it is already initialised.
try:
    for _gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(_gpu, True)
except RuntimeError:
    pass

# Update DEEPFAKE_ROOT if your project is stored elsewhere.
PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "models"
RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

MODEL_CONFIG = {
    "CMNV2": {
        "path": RESULTS / "cmnv2.keras",
        "size": 224,
        "preprocess": tf.keras.applications.mobilenet_v2.preprocess_input,
    },
    "DenseNet121": {
        "path": RESULTS / "densenet121.keras",
        "size": 224,
        "preprocess": tf.keras.applications.densenet.preprocess_input,
    },
    "ResNet50V2": {
        "path": RESULTS / "resnet50v2.keras",
        "size": 224,
        "preprocess": tf.keras.applications.resnet_v2.preprocess_input,
    },
    "InceptionV3": {
        "path": RESULTS / "inceptionv3.keras",
        "size": 299,
        "preprocess": tf.keras.applications.inception_v3.preprocess_input,
    },
    "Xception": {
        "path": RESULTS / "xception.keras",
        "size": 299,
        "preprocess": tf.keras.applications.xception.preprocess_input,
    },
}

st.set_page_config(page_title="DeepFake Detection | Live 5-Model Lab", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
.hero {padding: 1.25rem 1.4rem; border: 1px solid rgba(128,128,128,.25);
       border-radius: 18px; margin-bottom: 1rem; background: rgba(128,128,128,.07);}
.hero h1 {margin: 0 0 .35rem 0;}
.small-note {opacity: .75;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.2);
    padding: 10px 12px; border-radius: 12px;}
</style>
<div class="hero">
  <h1>🛡️ DeepFake Detection Lab</h1>
  <div class="small-note">Five trained models · live webcam · face detection · side-by-side predictions</div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- Streamlit compat
def show_image(img, caption=None):
    """st.image that works on old (use_container_width) and new (width='stretch') Streamlit."""
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:
        st.image(img, caption=caption, use_container_width=True)


def show_df(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------- Models
def build_fn(model, size):
    """Compiled forward pass: much faster than model.predict() for single frames."""
    @tf.function(input_signature=[tf.TensorSpec([None, size, size, 3], tf.float32)])
    def fn(x):
        return model(x, training=False)
    return fn


@st.cache_resource(show_spinner="Loading the five model checkpoints…")
def load_models():
    models, errors = {}, {}
    for name, cfg in MODEL_CONFIG.items():
        path = cfg["path"]
        if not path.is_file():
            errors[name] = f"Checkpoint not found: {path}"
            continue
        try:
            model = tf.keras.models.load_model(str(path), compile=False)
            fn = build_fn(model, cfg["size"])
            fn(tf.zeros([1, cfg["size"], cfg["size"], 3], tf.float32))  # warm-up: no first-frame lag
            models[name] = fn
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(
            f"Could not load OpenCV face detector: {cascade_path}. "
            "Reinstall opencv-python if this file is missing or corrupted."
        )
    return models, errors, detector, threading.Lock()


# ---------------------------------------------------------------- Vision helpers
def detect_faces(detector, rgb, min_size=40, max_side=960):
    """Haar detection on a downscaled copy (fast). Returns a list of (x, y, w, h) in original pixels."""
    if detector is None or detector.empty() or rgb is None or rgb.size == 0:
        return []
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return []
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    ms = max(20, int(min_size * scale))
    try:
        boxes = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(ms, ms),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
    except cv2.error as exc:
        print(f"[face detection warning] {exc}", flush=True)
        return []
    if boxes is None or len(boxes) == 0:
        return []
    return [tuple(int(v / scale) for v in b) for b in boxes]


def crop_face(rgb, box, margin=0.20):
    x, y, w, h = [int(v) for v in box]
    m = int(margin * max(w, h))
    crop = rgb[max(0, y - m):min(rgb.shape[0], y + h + m), max(0, x - m):min(rgb.shape[1], x + w + m)]
    return crop if crop.size else rgb


def prepare_batch(rgbs, name):
    cfg = MODEL_CONFIG[name]
    s = cfg["size"]
    arr = np.stack([
        np.asarray(Image.fromarray(np.ascontiguousarray(r)).convert("RGB")
                   .resize((s, s), Image.Resampling.BILINEAR), dtype=np.float32)
        for r in rgbs
    ])
    return cfg["preprocess"](arr)


def to_probs(raw):
    """Convert model output to an (n, 2) array ordered [fake, real] (project convention: fake=0, real=1)."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[:, None]
    if raw.shape[1] == 1:  # sigmoid output
        p = np.clip(raw[:, 0], 0, 1)
        return np.stack([1.0 - p, p], axis=1)
    probs = raw[:, :2]
    bad = (probs < 0).any(axis=1) | ~np.isclose(probs.sum(axis=1), 1.0, atol=1e-3)
    if bad.any():  # logits instead of softmax
        e = np.exp(probs - probs.max(axis=1, keepdims=True))
        probs = np.where(bad[:, None], e / e.sum(axis=1, keepdims=True), probs)
    return probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-8)


def infer(name, fn, lock, rgbs):
    """Run one model on a list of RGB face crops. Returns (probs[n,2], elapsed_ms)."""
    x = prepare_batch(rgbs, name)
    start = time.perf_counter()
    with lock:
        raw = fn(tf.convert_to_tensor(x)).numpy()
    return to_probs(raw), (time.perf_counter() - start) * 1000


def make_row(name, probs, ms):
    idx = int(np.argmax(probs))
    return {
        "Model": name,
        "Prediction": "FAKE" if idx == 0 else "REAL",
        "Confidence (%)": float(probs[idx] * 100),
        "Fake probability (%)": float(probs[0] * 100),
        "Real probability (%)": float(probs[1] * 100),
        "Inference time (ms)": ms,
    }


# ---------------------------------------------------------------- Live webcam
def draw_label(img, text, x, y, color):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
    y0 = max(th + 8, y)
    cv2.rectangle(img, (x, y0 - th - 8), (x + tw + 8, y0 + base - 4), color, -1)
    cv2.putText(img, text, (x + 4, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)


class LiveProcessor(VideoProcessorBase):
    """recv() only draws the latest result, so video stays smooth.
    Detection + inference run in a background thread on the newest frame (old frames are dropped)."""

    def __init__(self, fn, name, detector, lock):
        self.fn, self.name, self.detector, self.lock = fn, name, detector, lock
        # live-tunable settings (updated from the Streamlit script)
        self.margin, self.min_face, self.max_faces = 0.20, 80, 2
        self.smooth, self.unsure, self.mirror = 0.5, 0.60, True
        # shared state
        self.tracks = []
        self.error = None
        self.fps, self.infer_ms = 0.0, 0.0
        self._t_last = time.perf_counter()
        self._last_recv = time.perf_counter()
        self._cv = threading.Condition()
        self._latest, self._wants = None, False
        self._stop = threading.Event()
        threading.Thread(target=self._worker, daemon=True).start()

    def configure(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def on_ended(self):
        self._stop.set()
        with self._cv:
            self._cv.notify_all()

    # ---- worker thread
    def _worker(self):
        while not self._stop.is_set():
            if time.perf_counter() - self._last_recv > 15:  # stream gone: don't leak the thread
                break
            with self._cv:
                self._wants = True
                while self._latest is None and not self._stop.is_set():
                    if not self._cv.wait(timeout=0.5):
                        break
                img, self._latest = self._latest, None
            if img is None:
                continue
            try:
                self._process(img)
                self.error = None
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                print("[live inference]", self.error, flush=True)
                time.sleep(0.5)

    def _process(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes = detect_faces(self.detector, rgb, min_size=self.min_face, max_side=480)
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:int(self.max_faces)]
        if boxes:
            faces = [crop_face(rgb, b, self.margin) for b in boxes]
            probs, ms = infer(self.name, self.fn, self.lock, faces)
            self.infer_ms = ms if self.infer_ms == 0 else 0.8 * self.infer_ms + 0.2 * ms
            self._update_tracks(boxes, probs[:, 0])
        else:
            self._update_tracks([], [])

    def _update_tracks(self, boxes, p_fakes):
        """Match detections to existing faces; smooth box and probability to stop flicker."""
        tracks = [dict(t, matched=False) for t in self.tracks]
        a = float(self.smooth)
        for box, pf in zip(boxes, p_fakes):
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            best, best_d = None, 1e9
            for t in tracks:
                if t["matched"]:
                    continue
                tx, ty = t["box"][0] + t["box"][2] / 2, t["box"][1] + t["box"][3] / 2
                d = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
                if d < best_d:
                    best, best_d = t, d
            if best is not None and best_d < 0.75 * max(box[2], box[3]):
                best["box"] = tuple(0.5 * o + 0.5 * n for o, n in zip(best["box"], box))
                best["p_fake"] = a * best["p_fake"] + (1 - a) * float(pf)
                best["matched"], best["miss"] = True, 0
            else:
                tracks.append({"box": tuple(float(v) for v in box), "p_fake": float(pf),
                               "matched": True, "miss": 0})
        keep = []
        for t in tracks:
            if not t["matched"]:
                t["miss"] += 1
            if t["miss"] <= 3:  # tolerate a few missed detections before dropping a face
                keep.append(t)
        self.tracks = keep

    # ---- video thread
    def recv(self, frame):
        now = time.perf_counter()
        self._last_recv = now
        dt = now - self._t_last
        self._t_last = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

        bgr = frame.to_ndarray(format="bgr24")
        if self.mirror:
            bgr = cv2.flip(bgr, 1)

        if self._wants:  # hand the worker a clean copy only when it is idle
            with self._cv:
                if self._wants and self._latest is None:
                    self._latest, self._wants = bgr.copy(), False
                    self._cv.notify()

        for t in self.tracks:
            x, y, w, h = [int(v) for v in t["box"]]
            p_fake = t["p_fake"]
            conf = max(p_fake, 1 - p_fake)
            if conf < self.unsure:
                label, color = "UNSURE", (0, 170, 230)
            elif p_fake > 0.5:
                label, color = "FAKE", (0, 0, 220)
            else:
                label, color = "REAL", (0, 160, 0)
            cv2.rectangle(bgr, (x, y), (x + w, y + h), color, 2)
            draw_label(bgr, f"{label} {conf * 100:.0f}%", x, y - 4, color)

        if self.error:
            cv2.putText(bgr, "Inference error - check terminal", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2, cv2.LINE_AA)
        elif not self.tracks:
            cv2.putText(bgr, "No face detected", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(bgr, f"{self.name} | {self.fps:.0f} fps | {self.infer_ms:.0f} ms/inference",
                    (12, bgr.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        return frame.from_ndarray(bgr, format="bgr24")


# ---------------------------------------------------------------- App start
with st.spinner("Loading models and face detector…"):
    try:
        models, model_errors, detector, inference_lock = load_models()
    except Exception as exc:
        st.error(f"App initialization failed: {type(exc).__name__}: {exc}")
        st.stop()

with st.sidebar:
    st.header("Model status")
    for name in MODEL_CONFIG:
        if name in models:
            st.success(f"{name}: online")
            st.caption(str(MODEL_CONFIG[name]["path"]))
        else:
            st.error(f"{name}: offline")
            st.caption(model_errors.get(name, "Unknown loading error"))
    st.divider()
    margin = st.slider("Face crop margin", 0.0, 0.6, 0.20, 0.05,
                       help="Extra context around the detected face before it goes to the models.")
    st.caption("Webcam inference uses one selected model at a time to keep latency low.")

if not models:
    st.error(f"No checkpoints loaded. Verify paths under: {RESULTS}")
    st.stop()


def compare_image(rgb, cache_key):
    """Detect the largest face, run every loaded model on the same crop, render the results."""
    boxes = detect_faces(detector, rgb, min_size=40, max_side=960)
    if boxes:
        box = max(boxes, key=lambda b: b[2] * b[3])
        face = crop_face(rgb, box, margin)
        preview = rgb.copy()
        x, y, w, h = box
        cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 200, 0), max(2, rgb.shape[1] // 300))
        c1, c2 = st.columns([3, 1])
        with c1:
            show_image(preview, "Detected face")
        with c2:
            show_image(face, "Crop sent to models")
    else:
        face = rgb
        st.warning("No face detected. Models will analyze the full image; results may be unreliable.")
        show_image(rgb, "Input image")

    cache = st.session_state.setdefault("analysis_cache", {})
    ck = (cache_key, round(margin, 2), tuple(models))
    if ck not in cache:  # reruns (e.g. moving a slider elsewhere) don't re-run all five models
        rows, errors = [], []
        with st.spinner(f"Running {len(models)} model(s)…"):
            for name, fn in models.items():
                try:
                    probs, ms = infer(name, fn, inference_lock, [face])
                    rows.append(make_row(name, probs[0], ms))
                except Exception as exc:
                    errors.append((name, f"{type(exc).__name__}: {exc}"))
        cache[ck] = (rows, errors)
        while len(cache) > 30:
            cache.pop(next(iter(cache)))
    rows, errors = cache[ck]

    if rows:
        df = pd.DataFrame(rows)
        show_df(df.style.format({
            "Confidence (%)": "{:.2f}", "Fake probability (%)": "{:.2f}",
            "Real probability (%)": "{:.2f}", "Inference time (ms)": "{:.1f}",
        }))
        fake_votes = sum(r["Prediction"] == "FAKE" for r in rows)
        real_votes = len(rows) - fake_votes
        a, b, c, d = st.columns(4)
        a.metric("Models completed", len(rows))
        b.metric("FAKE predictions", fake_votes)
        c.metric("REAL predictions", real_votes)
        d.metric("Mean fake probability", f"{df['Fake probability (%)'].mean():.1f}%")
        if fake_votes > real_votes:
            st.warning("Majority vote: FAKE")
        elif real_votes > fake_votes:
            st.success("Majority vote: REAL")
        else:
            st.info("Majority vote: TIE")
    for name, error in errors:
        st.error(f"{name}: {error}")


live_tab, upload_tab = st.tabs(["📸 Live webcam", "📁 Upload & compare"])

with live_tab:
    st.subheader("Live webcam detection")
    st.info("Choose a model, then press Start and allow camera access. CMNV2 is the fastest")
    live_names = list(models.keys())
    default_index = live_names.index("CMNV2") if "CMNV2" in live_names else 0
    selected_live = st.selectbox("Model used for live webcam", live_names, index=default_index)

    with st.expander("Live settings", expanded=False):
        s1, s2, s3 = st.columns(3)
        min_face = s1.slider("Min face size (px)", 40, 250, 80, 10)
        max_faces = s2.slider("Max faces", 1, 4, 2)
        smooth = s3.slider("Smoothing", 0.0, 0.9, 0.5, 0.05,
                           help="Higher = steadier label, slower to react.")
        s4, s5 = st.columns(2)
        unsure = s4.slider("'UNSURE' below confidence", 0.50, 0.90, 0.60, 0.05,
                           help="Shows UNSURE instead of FAKE/REAL when the model is near 50/50.")
        mirror = s5.checkbox("Mirror view", value=True)

    ctx = webrtc_streamer(
        key=f"deepfake-live-{selected_live}",
        video_processor_factory=lambda f=models[selected_live], n=selected_live:
            LiveProcessor(f, n, detector, inference_lock),
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 30}},
            "audio": False,
        },
        async_processing=True,
    )
    if ctx.video_processor:
        ctx.video_processor.configure(margin=margin, min_face=min_face, max_faces=max_faces,
                                      smooth=smooth, unsure=unsure, mirror=mirror)
    st.caption("Overlay shows the selected model's smoothed prediction per face. "
               "Research demo, not forensic proof.")

    st.markdown("### 📷 Take a picture")
    st.write("Capture a still image, then compare it with all five RVF10K-trained models.")
    captured = st.camera_input("Take a picture for analysis", key="rvf10k_camera_capture")
    if captured is not None:
        try:
            data = captured.getvalue()
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            compare_image(np.asarray(img), hashlib.md5(data).hexdigest())
        except Exception as exc:
            st.error(f"Could not process captured photo: {type(exc).__name__}: {exc}")

with upload_tab:
    st.subheader("Upload pictures and compare all available models")
    st.write("Upload one or more images. The app detects the largest face and runs every loaded model on the same crop.")
    uploads = st.file_uploader("Choose face images", type=["jpg", "jpeg", "png", "webp"],
                               accept_multiple_files=True)
    for i, uploaded in enumerate(uploads or []):
        st.markdown(f"### Image {i + 1}: `{uploaded.name}`")
        try:
            data = uploaded.getvalue()
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except Exception as exc:
            st.error(f"Could not read image: {type(exc).__name__}: {exc}")
            continue
        compare_image(np.asarray(img), hashlib.md5(data).hexdigest())
        st.divider()

st.divider()