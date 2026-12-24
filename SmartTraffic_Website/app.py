from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO
import gdown

APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR / "best.pt"
# Default public Google Drive file link supplied by the project owner.
# A Streamlit Secret named GDRIVE_MODEL_URL overrides this value.
DEFAULT_GDRIVE_MODEL_URL = "https://drive.google.com/file/d/1LJGne8pSlp6txWS7GAaIrZ20OgiC-lxc/view?usp=sharing"

st.set_page_config(
    page_title="Smart Traffic System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px;}
      [data-testid="stMetric"] {background: rgba(120,130,150,.08); border: 1px solid rgba(120,130,150,.18); padding: 14px 16px; border-radius: 14px;}
      .hero {padding: 1.2rem 1.4rem; border-radius: 18px; background: linear-gradient(125deg,#10243c,#174b55); color: white; margin-bottom: 1.1rem;}
      .hero h1 {font-size: 2rem; margin: 0 0 .35rem 0; color: white;}
      .hero p {margin: 0; color: #d4e6ed;}
      .small-note {font-size: .88rem; color: #758195;}
      .status-pill {display:inline-block; padding:.2rem .65rem; border-radius:999px; background:#e4f7ec; color:#17663b; font-size:.78rem; font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🚦 Smart Traffic System</h1>
      <p>Simulasi deteksi kendaraan dan helm, visualisasi bounding box, serta penghitungan kendaraan dengan tracking.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def normalize_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    return {}


def find_class_id(names: dict[int, str], aliases: set[str], fallback: int) -> int:
    for class_id, name in names.items():
        if name.strip().lower() in aliases:
            return class_id
    return fallback


@st.cache_resource(show_spinner="Memuat model deteksi...")
def load_model(model_path: str, file_signature: str) -> YOLO:
    # Signature makes Streamlit reload the model if the uploaded/local weights change.
    del file_signature
    return YOLO(model_path)


def persist_uploaded_model(uploaded_file) -> tuple[Path, str]:
    data = uploaded_file.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:16]
    target = Path(tempfile.gettempdir()) / f"smart_traffic_{digest}.pt"
    if not target.exists() or target.stat().st_size != len(data):
        target.write_bytes(data)
    return target, digest


def extract_google_drive_file_id(value: str) -> str | None:
    """Accept a Drive sharing URL or a raw Google Drive file ID."""
    value = (value or "").strip()
    if not value:
        return None
    patterns = (
        r"drive\.google\.com/file/d/([A-Za-z0-9_-]+)",
        r"[?&]id=([A-Za-z0-9_-]+)",
        r"drive\.usercontent\.google\.com/download\?id=([A-Za-z0-9_-]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{20,}", value):
        return value
    return None


@st.cache_resource(show_spinner="Mengunduh best.pt dari Google Drive...")
def download_drive_model(file_id: str, refresh_key: int = 0) -> tuple[str, str]:
    """Download a public/shared Drive model file and return (path, sha256-prefix)."""
    del refresh_key  # Included in cache key so the user can force a fresh download.
    target = Path(tempfile.gettempdir()) / f"smart_traffic_drive_{file_id}.pt"
    if target.exists():
        target.unlink()
    downloaded = gdown.download(id=file_id, output=str(target), quiet=True, fuzzy=True)
    if not downloaded or not target.exists():
        raise RuntimeError(
            "File tidak berhasil diunduh. Pastikan tautan mengarah ke file best.pt "
            "(bukan folder) dan akses Google Drive diatur ke Anyone with the link – Viewer."
        )
    if target.stat().st_size < 100_000:
        preview = target.read_bytes()[:500].decode("utf-8", errors="ignore").lower()
        if "<!doctype html" in preview or "<html" in preview:
            raise RuntimeError(
                "Google Drive mengembalikan halaman web, bukan file model. "
                "Periksa izin berbagi dan gunakan tautan file best.pt."
            )
        raise RuntimeError("File yang diunduh terlalu kecil untuk bobot YOLO. Periksa tautan Drive.")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()[:16]
    return str(target), digest


def class_aware_nms(detections: list[dict[str, Any]], iou_threshold: float = 0.45) -> list[dict[str, Any]]:
    """Remove duplicate detections produced by overlapping image tiles."""
    kept: list[dict[str, Any]] = []
    for class_id in sorted({int(d["class_id"]) for d in detections}):
        candidates = [d for d in detections if int(d["class_id"]) == class_id]
        candidates.sort(key=lambda d: float(d["confidence"]), reverse=True)
        while candidates:
            best = candidates.pop(0)
            kept.append(best)
            bx1, by1, bx2, by2 = best["box"]
            remaining = []
            for item in candidates:
                x1, y1, x2, y2 = item["box"]
                ix1, iy1 = max(bx1, x1), max(by1, y1)
                ix2, iy2 = min(bx2, x2), min(by2, y2)
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                intersection = iw * ih
                area_best = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                area_item = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                union = area_best + area_item - intersection
                iou = intersection / union if union > 0 else 0.0
                if iou < iou_threshold:
                    remaining.append(item)
            candidates = remaining
    return sorted(kept, key=lambda d: float(d["confidence"]), reverse=True)


def image_tile_starts(length: int, tile_size: int, overlap: float) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, int(tile_size * (1.0 - overlap)))
    starts = list(range(0, max(1, length - tile_size + 1), stride))
    final_start = length - tile_size
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    return sorted(set(starts))


def predict_image_with_tiles(
    model: YOLO,
    image_rgb: np.ndarray,
    names: dict[int, str],
    conf: float,
    use_tiles: bool = True,
    tile_size: int = 768,
    tile_overlap: float = 0.25,
    full_image_size: int = 960,
    tile_inference_size: int = 640,
) -> tuple[np.ndarray, Counter, list[dict[str, Any]], int]:
    """Run whole-image or overlapping-tile inference and merge boxes to original coordinates."""
    height, width = image_rgb.shape[:2]
    detections: list[dict[str, Any]] = []
    tile_count = 0

    if not use_tiles:
        result = model.predict(
            image_rgb, conf=conf, imgsz=full_image_size, verbose=False
        )[0]
        tile_count = 1
        if result.boxes is not None and len(result.boxes):
            xyxy = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.int().cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            for box, class_id, confidence in zip(xyxy, classes, confidences):
                detections.append({
                    "box": [float(v) for v in box],
                    "class_id": int(class_id),
                    "confidence": float(confidence),
                })
    else:
        xs = image_tile_starts(width, tile_size, tile_overlap)
        ys = image_tile_starts(height, tile_size, tile_overlap)
        for top in ys:
            for left in xs:
                tile = image_rgb[top:min(top + tile_size, height), left:min(left + tile_size, width)]
                if tile.size == 0:
                    continue
                result = model.predict(
                    tile, conf=conf, imgsz=tile_inference_size, verbose=False
                )[0]
                tile_count += 1
                if result.boxes is None or len(result.boxes) == 0:
                    continue
                xyxy = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.int().cpu().tolist()
                confidences = result.boxes.conf.cpu().tolist()
                for box, class_id, confidence in zip(xyxy, classes, confidences):
                    x1, y1, x2, y2 = [float(v) for v in box]
                    detections.append({
                        "box": [x1 + left, y1 + top, x2 + left, y2 + top],
                        "class_id": int(class_id),
                        "confidence": float(confidence),
                    })

    if use_tiles:
        detections = class_aware_nms(detections, iou_threshold=0.45)

    annotated_bgr = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    counts: Counter = Counter()
    rows: list[dict[str, Any]] = []
    palette = [(255, 90, 30), (255, 210, 0), (80, 200, 120), (200, 80, 200)]
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        class_id = int(det["class_id"])
        confidence = float(det["confidence"])
        label = names.get(class_id, f"kelas_{class_id}")
        color = palette[class_id % len(palette)]
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, 2)
        caption = f"{label} {confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(annotated_bgr, (x1, label_top), (min(width - 1, x1 + tw + 8), y1), color, -1)
        cv2.putText(annotated_bgr, caption, (x1 + 4, max(th + 1, y1 - baseline - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        counts[label] += 1
        rows.append({"class_id": class_id, "kelas": label, "confidence": round(confidence, 4),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})

    return annotated_bgr, counts, rows, tile_count


def to_browser_mp4(input_path: str) -> str:
    """Try H.264 conversion for browser compatibility; fall back to OpenCV mp4v."""
    output_path = str(Path(tempfile.gettempdir()) / f"smart_traffic_browser_{os.getpid()}.mp4")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg, "-y", "-i", input_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-an", output_path,
        ]
        try:
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
            if Path(output_path).exists() and Path(output_path).stat().st_size > 0:
                return output_path
        except Exception:
            pass
    return input_path


def process_video(
    video_bytes: bytes,
    original_name: str,
    model_path: str,
    conf: float,
    imgsz: int,
    line_orientation: str,
    line_ratio: float,
    max_frames: int,
):
    suffix = Path(original_name).suffix.lower() or ".mp4"
    input_path = str(Path(tempfile.gettempdir()) / f"smart_traffic_input_{os.getpid()}{suffix}")
    Path(input_path).write_bytes(video_bytes)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Video tidak dapat dibuka. Coba file MP4 dengan codec H.264.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_available = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Resolusi video tidak terbaca.")

    if line_orientation == "Vertikal (kendaraan bergerak kiri–kanan)":
        line_x = int(width * line_ratio)
        line_start, line_end = (line_x, 0), (line_x, height)
        line_coord = line_x
    else:
        line_y = int(height * line_ratio)
        line_start, line_end = (0, line_y), (width, line_y)
        line_coord = line_y

    raw_output = str(Path(tempfile.gettempdir()) / f"smart_traffic_output_{os.getpid()}.mp4")
    writer = cv2.VideoWriter(raw_output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Gagal membuat video hasil. Coba unggah video MP4 standar.")

    # Load a fresh YOLO instance per video so ByteTrack state does not leak across uploads.
    video_model = YOLO(model_path)
    names = normalize_names(video_model.names)
    vehicle_id = find_class_id(names, {"kendaraan", "vehicle", "vehicles"}, 0)
    helmet_id = find_class_id(names, {"helm", "helmet"}, 1)

    last_side: dict[int, int] = {}
    counted_ids: set[int] = set()
    observed_vehicle_ids: set[int] = set()
    helmet_detection_frames = 0
    processed_frames = 0
    total_to_process = min(total_available, max_frames) if total_available else max_frames
    progress = st.progress(0, text="Memproses video...")
    status = st.empty()

    try:
        while processed_frames < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            processed_frames += 1
            results = video_model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=conf,
                imgsz=imgsz,
                verbose=False,
            )
            result = results[0]
            annotated = result.plot()
            cv2.line(annotated, line_start, line_end, (0, 220, 255), 3)
            cv2.putText(
                annotated,
                "GARIS HITUNG",
                (max(10, line_start[0] + 8), max(28, line_start[1] + 28)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                cls_values = boxes.cls.int().cpu().tolist()
                conf_values = boxes.conf.cpu().tolist()
                helmet_detection_frames += sum(1 for c in cls_values if int(c) == helmet_id)
                if boxes.id is not None:
                    ids = boxes.id.int().cpu().tolist()
                    xyxy = boxes.xyxy.cpu().numpy()
                    for track_id, class_id, box in zip(ids, cls_values, xyxy):
                        if int(class_id) != vehicle_id:
                            continue
                        track_id = int(track_id)
                        observed_vehicle_ids.add(track_id)
                        center_x = float((box[0] + box[2]) / 2)
                        center_y = float((box[1] + box[3]) / 2)
                        current_coord = center_x if line_orientation.startswith("Vertikal") else center_y
                        # Dead band reduces counts caused by centroid jitter close to the line.
                        dead_band = max(4.0, (width if line_orientation.startswith("Vertikal") else height) * 0.008)
                        delta = current_coord - line_coord
                        side = 1 if delta > dead_band else (-1 if delta < -dead_band else 0)
                        previous_side = last_side.get(track_id, 0)
                        if side != 0:
                            if previous_side != 0 and side != previous_side:
                                counted_ids.add(track_id)
                            last_side[track_id] = side

            cv2.putText(annotated, f"ID kendaraan: {len(observed_vehicle_ids)}", (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 230, 80), 2, cv2.LINE_AA)
            cv2.putText(annotated, f"Melintasi garis: {len(counted_ids)}", (12, 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 230, 80), 2, cv2.LINE_AA)
            writer.write(annotated)

            if processed_frames % 10 == 0 or processed_frames == 1:
                denom = max(1, total_to_process)
                progress.progress(min(processed_frames / denom, 1.0), text=f"Memproses frame {processed_frames}/{denom}...")
                status.caption(f"ID kendaraan teramati: {len(observed_vehicle_ids)} · Melintasi garis: {len(counted_ids)}")
    finally:
        cap.release()
        writer.release()
        progress.empty()
        status.empty()

    if processed_frames == 0:
        raise RuntimeError("Tidak ada frame video yang berhasil dibaca.")
    browser_path = to_browser_mp4(raw_output)
    summary = {
        "frames": processed_frames,
        "frames_available": total_available,
        "vehicle_track_ids": len(observed_vehicle_ids),
        "vehicles_crossed": len(counted_ids),
        "helmet_detection_frames": helmet_detection_frames,
        "line_orientation": line_orientation,
        "line_position_percent": round(line_ratio * 100),
    }
    return browser_path, summary


with st.sidebar:
    st.header("Model & pengaturan")
    st.caption("Model dapat diambil dari Google Drive atau diunggah manual sebagai cadangan.")
    try:
        secret_drive_link = st.secrets.get("GDRIVE_MODEL_URL", "")
    except Exception:
        secret_drive_link = ""
    default_drive_link = secret_drive_link or DEFAULT_GDRIVE_MODEL_URL
    drive_link = st.text_input(
        "Tautan file best.pt Google Drive",
        value=default_drive_link,
        placeholder="https://drive.google.com/file/d/…/view",
        help="Gunakan tautan FILE best.pt, bukan tautan folder. File harus dapat diakses Anyone with the link – Viewer.",
    )
    if not secret_drive_link:
        st.caption("Tautan model Google Drive proyek sudah diisi otomatis. Jika akses ditolak, ubah izin file menjadi Anyone with the link – Viewer.")
    uploaded_weights = st.file_uploader(
        "Atau upload best.pt secara manual",
        type=["pt"],
        help="Opsi cadangan jika tautan Google Drive belum disetel.",
    )
    refresh_model = st.button("↻ Muat ulang model dari Drive", use_container_width=True)
    conf = st.slider("Confidence threshold", 0.05, 0.90, 0.10, 0.05)
    imgsz = st.select_slider("Ukuran inferensi video", options=[512, 640, 768, 960], value=640)
    st.caption("Untuk foto dengan kendaraan kecil/jauh, gunakan mode tile di bawah hasil upload.")
    st.divider()
    st.subheader("Penghitungan video")
    line_orientation = st.selectbox(
        "Arah garis hitung",
        ["Vertikal (kendaraan bergerak kiri–kanan)", "Horizontal (kendaraan bergerak atas–bawah)"],
        index=0,
    )
    line_ratio = st.slider("Posisi garis (%)", 10, 90, 50, 5) / 100.0
    max_frames = st.slider("Maksimum frame yang diproses", 100, 3000, 1200, 100)

if refresh_model:
    download_drive_model.clear()
    load_model.clear()
    st.rerun()

model_path: Path | None = None
signature = ""
model_source = ""
if uploaded_weights is not None:
    model_path, signature = persist_uploaded_model(uploaded_weights)
    model_source = "Upload manual"
elif drive_link.strip():
    file_id = extract_google_drive_file_id(drive_link)
    if not file_id:
        st.sidebar.error("Tautan tidak dikenali. Tempel tautan file best.pt dari Google Drive.")
    else:
        try:
            downloaded_path, signature = download_drive_model(file_id)
            model_path = Path(downloaded_path)
            model_source = "Google Drive"
        except Exception as exc:
            st.sidebar.error(f"Gagal mengambil model dari Drive: {exc}")
elif DEFAULT_MODEL.exists():
    model_path = DEFAULT_MODEL
    stat = DEFAULT_MODEL.stat()
    signature = f"{stat.st_size}-{stat.st_mtime_ns}"
    model_source = "File lokal"

if model_path is None:
    st.info(
        "Hubungkan model dengan menempel tautan berbagi file **best.pt** dari Google Drive "
        "pada sidebar, atau upload file secara manual."
    )
    st.markdown(
        "**Lokasi model di Drive:** `MyDrive/SmartTrafficSystem/model/best.pt`\n\n"
        "Di Google Drive: klik kanan `best.pt` → Share → General access → "
        "Anyone with the link → Viewer → Copy link."
    )
    st.stop()

try:
    model = load_model(str(model_path), signature)
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.stop()

names = normalize_names(model.names)
vehicle_id = find_class_id(names, {"kendaraan", "vehicle", "vehicles"}, 0)
helmet_id = find_class_id(names, {"helm", "helmet"}, 1)

st.success(f"Model aktif: `{model_path.name}` · sumber: {model_source} · kelas: {', '.join(names.values()) or 'tidak diketahui'}")

image_tab, video_tab, about_tab = st.tabs(["🖼️ Uji Gambar", "🎥 Uji Video & Hitung", "ℹ️ Tentang Model"])

with image_tab:
    st.subheader("Pengujian gambar")
    st.write("Unduh gambar lalu lintas dari Google Images atau gunakan foto sendiri, kemudian unggah di sini.")
    image_upload = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"], key="image_upload")
    if image_upload is not None:
        try:
            pil_image = ImageOps.exif_transpose(Image.open(image_upload)).convert("RGB")
            image_array = np.asarray(pil_image)
            st.markdown("**Pengaturan deteksi gambar**")
            use_tiles = st.checkbox(
                "Mode objek kecil (potong gambar bertumpang tindih)",
                value=True,
                help="Memecah foto resolusi tinggi menjadi beberapa area agar kendaraan kecil/jauh tampak lebih besar saat diproses. Proses lebih lambat, dan tidak menjamin semua objek benar terdeteksi.",
            )
            tile_size = st.select_slider(
                "Ukuran area potongan", options=[512, 640, 768, 896], value=768,
                disabled=not use_tiles,
            )
            with st.spinner("Model sedang mendeteksi objek pada gambar..."):
                annotated_bgr, counts, rows, tile_count = predict_image_with_tiles(
                    model=model,
                    image_rgb=image_array,
                    names=names,
                    conf=conf,
                    use_tiles=use_tiles,
                    tile_size=int(tile_size),
                    tile_overlap=0.25,
                    full_image_size=max(640, int(imgsz)),
                    tile_inference_size=640,
                )
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            left, right = st.columns(2)
            with left:
                st.markdown("**Gambar asli**")
                st.image(pil_image, use_container_width=True)
            with right:
                st.markdown("**Hasil deteksi**")
                st.image(annotated_rgb, use_container_width=True)
            st.markdown("#### Ringkasan hasil")
            c1, c2, c3 = st.columns(3)
            c1.metric("Kendaraan terdeteksi", counts.get(names.get(vehicle_id, "kendaraan"), 0))
            c2.metric("Helm terdeteksi", counts.get(names.get(helmet_id, "helm"), 0))
            c3.metric("Total bounding box", sum(counts.values()))
            st.caption(f"Mode: {'tile / objek kecil' if use_tiles else 'seluruh gambar'} · area diproses: {tile_count} · confidence minimum: {conf:.2f}")
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.warning("Tidak ada objek terdeteksi. Coba mode tile, periksa resolusi gambar, atau gunakan foto yang objeknya lebih dekat. Jika tetap kosong, model perlu data training yang lebih representatif.")
            ok, encoded = cv2.imencode(".jpg", annotated_bgr)
            if ok:
                st.download_button("⬇️ Download hasil gambar", encoded.tobytes(), file_name="smart_traffic_detection.jpg", mime="image/jpeg")
            st.caption("Catatan: kelas helm menunjukkan objek helm yang terdeteksi, bukan keputusan apakah pengendara sedang memakai helm.")
        except (UnidentifiedImageError, OSError) as exc:
            st.error(f"File gambar tidak dapat dibaca: {exc}")
        except Exception as exc:
            st.error(f"Prediksi gambar gagal: {exc}")

with video_tab:
    st.subheader("Pengujian video dan penghitung kendaraan")
    st.write("Untuk jalan dengan arus kiri–kanan, gunakan garis vertikal. Untuk arus atas–bawah, pilih garis horizontal.")
    video_upload = st.file_uploader("Pilih video lalu lintas", type=["mp4", "avi", "mov", "mkv"], key="video_upload")
    if video_upload is not None:
        st.video(video_upload)
        if st.button("▶️ Jalankan deteksi & tracking", type="primary", use_container_width=True):
            try:
                with st.spinner("Menganalisis video. Durasi proses bergantung pada jumlah frame dan CPU/GPU hosting..."):
                    output_path, summary = process_video(
                        video_upload.getvalue(), video_upload.name, str(model_path), conf, imgsz,
                        line_orientation, line_ratio, max_frames,
                    )
                st.success("Pemrosesan video selesai.")
                st.video(Path(output_path).read_bytes())
                a, b, c, d = st.columns(4)
                a.metric("Frame diproses", summary["frames"])
                b.metric("ID kendaraan teramati", summary["vehicle_track_ids"])
                c.metric("Kendaraan melewati garis", summary["vehicles_crossed"])
                d.metric("Deteksi helm akumulatif", summary["helmet_detection_frames"])
                st.download_button(
                    "⬇️ Download video hasil anotasi",
                    data=Path(output_path).read_bytes(),
                    file_name="smart_traffic_counted.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
                if summary["vehicles_crossed"] == 0:
                    st.warning("Belum ada crossing yang terhitung. Coba geser garis (%), ubah orientasi, atau gunakan video dengan kendaraan benar-benar melintasi garis. Pastikan garis terlihat memotong jalur kendaraan.")
                st.caption("Penghitungan dilakukan satu kali per ID tracking yang berpindah sisi garis. ID dapat berubah ketika kendaraan tertutup atau hilang dari pandangan.")
            except Exception as exc:
                st.error(f"Pemrosesan video gagal: {exc}")

with about_tab:
    st.subheader("Informasi model")
    st.write("Model hasil proyek Google Colab menggunakan dua kelas objek. Website dapat mengunduh best.pt dari tautan berbagi Google Drive; Colab tidak perlu tetap berjalan setelah training selesai.")
    st.dataframe([{"ID kelas": k, "Nama kelas": v} for k, v in names.items()], use_container_width=True, hide_index=True)
    st.info("Model ini mendeteksi kategori `kendaraan` secara umum dan objek `helm`. Model belum membedakan motor/mobil/bus/truk dan belum menyimpulkan kepatuhan penggunaan helm.")
    st.markdown("**Catatan evaluasi proyek**")
    st.write("Hasil evaluasi Colab sebelumnya: validation mAP50 92,21% dan test mAP50 93,53%. Nilai tersebut adalah mAP50 keseluruhan, bukan akurasi per kelas. AP50 kendaraan pada test sebelumnya 87,06%; karena itu target 91% per kelas belum tercapai.")
    st.write("Dataset awal berisi 100 frame dari tiga video. Label kendaraan dibuat sebagai pseudo-label gerakan CCTV dan perlu audit manual. Mode tile pada tab Uji Gambar adalah strategi inferensi untuk membantu objek kecil/jauh; strategi ini tidak mengubah bobot model dan tidak menggantikan kebutuhan data latih yang lebih beragam.")

st.markdown("---")
st.caption("Smart Traffic System · Prototype Pengolahan Citra · Gunakan gambar/video yang boleh kamu pakai untuk pengujian.")
