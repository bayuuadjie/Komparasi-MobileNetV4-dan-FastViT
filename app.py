"""
Aplikasi web klasifikasi kelayakan pakai ban luar sepeda motor.

Backend : FastAPI + PyTorch + timm
Fitur   : prediksi (layak / ganti), tingkat keyakinan, Grad-CAM,
          perbandingan beberapa model, validasi unggahan, pengukuran waktu inferensi.

Model dimuat dari folder `models/` (berkas .pth hasil notebook Colab).
Praproses sengaja IDENTIK dengan praproses data uji di notebook
(Resize ke img_size x img_size, ToTensor, Normalize mean/std model).
"""
import base64
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import timm
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms as T

# ----------------------------------------------------------------- KONFIGURASI
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "8"))
MAX_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
LOW_CONF = float(os.getenv("LOW_CONF", "0.70"))          # di bawah ini hasil ditandai "ragu"
EXIF_TRANSPOSE = os.getenv("EXIF_TRANSPOSE", "0") == "1"  # 0 = sama persis dengan notebook
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_FORMAT = {"JPEG", "PNG", "WEBP"}
MIN_SIDE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ADVICE = {
    "layak": "Menurut model, alur tapak masih memadai. Tetap lakukan pemeriksaan berkala "
             "dan perhatikan tanda keausan (TWI) secara langsung.",
    "ganti": "Menurut model, ban sudah tidak layak pakai. Disarankan segera diperiksakan "
             "dan diganti di bengkel.",
    "ragu": "Keyakinan model rendah. Ulangi pemotretan (tegak lurus, cahaya cukup, alur terlihat jelas) "
            "atau periksakan langsung ke montir.",
}

INFER_LOCK = threading.Lock()   # hook Grad-CAM menyentuh model, jadi akses model diserialkan
REGISTRY: dict = {}


# ----------------------------------------------------------------- MODEL
class LoadedModel:
    def __init__(self, path: Path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)  # berkas milik sendiri
        self.name = path.stem
        self.arch = ckpt["model_name"]
        self.class_names = list(ckpt["class_names"])
        self.img_size = int(ckpt["img_size"])
        model = timm.create_model(self.arch, pretrained=False, num_classes=len(self.class_names))
        model.load_state_dict(ckpt["state_dict"])
        self.model = model.to(DEVICE).eval()
        self.tf = T.Compose([
            T.Resize((self.img_size, self.img_size)),
            T.ToTensor(),
            T.Normalize(ckpt["mean"], ckpt["std"]),
        ])
        # sama dengan sel Grad-CAM di notebook
        self.target_layer = model.blocks[-1] if hasattr(model, "blocks") else model.stages[-1]
        self.params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    def warmup(self):
        x = torch.zeros(1, 3, self.img_size, self.img_size, device=DEVICE)
        with torch.no_grad():
            self.model(x)


def load_all_models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY.clear()
    for p in sorted(MODEL_DIR.glob("*.pth")):
        try:
            lm = LoadedModel(p)
            lm.warmup()
            REGISTRY[lm.name] = lm
            print(f"[OK] {p.name} -> {lm.arch} ({lm.params_m} M parameter)")
        except Exception as e:  # noqa: BLE001
            print(f"[GAGAL] {p.name}: {e}")
    if not REGISTRY:
        print(f"[PERINGATAN] Tidak ada model di {MODEL_DIR}. Salin berkas .pth lalu restart.")


# ----------------------------------------------------------------- UTILITAS
def to_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 88) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def read_image(file: UploadFile) -> Image.Image:
    """Validasi unggahan lalu kembalikan citra RGB."""
    if file.content_type not in ALLOWED_MIME:
        raise HTTPException(415, "Format berkas tidak didukung. Gunakan JPG, PNG, atau WebP.")
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "Berkas kosong.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Ukuran berkas melebihi batas {MAX_UPLOAD_MB:g} MB.")
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMAT:
            raise HTTPException(415, "Format citra tidak didukung. Gunakan JPG, PNG, atau WebP.")
        if EXIF_TRANSPOSE:
            img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001  (berkas korup, bom dekompresi, dsb.)
        raise HTTPException(400, "Berkas bukan citra yang valid atau rusak.")
    if min(img.size) < MIN_SIDE:
        raise HTTPException(400, f"Resolusi terlalu kecil (minimal {MIN_SIDE} piksel pada sisi terpendek).")
    return img


def run_model(lm: LoadedModel, img: Image.Image, with_cam: bool) -> dict:
    x = lm.tf(img).unsqueeze(0).to(DEVICE)

    # --- inferensi (dihitung waktunya terpisah dari Grad-CAM)
    with INFER_LOCK:
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = lm.model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000
    probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    label = lm.class_names[idx]
    conf = float(probs[idx])
    uncertain = conf < LOW_CONF

    # --- Grad-CAM untuk kelas yang diprediksi
    cam_url, cam_ms = None, None
    if with_cam:
        try:
            rgb = np.asarray(img.resize((lm.img_size, lm.img_size), Image.BILINEAR), dtype=np.float32) / 255.0
            t1 = time.perf_counter()
            with INFER_LOCK, torch.enable_grad():
                with GradCAM(model=lm.model, target_layers=[lm.target_layer]) as cam:
                    mask = cam(input_tensor=x, targets=[ClassifierOutputTarget(idx)])[0]
            overlay = show_cam_on_image(rgb, mask, use_rgb=True)
            cam_ms = (time.perf_counter() - t1) * 1000
            cam_url = to_data_url(Image.fromarray(overlay))
        except Exception as e:  # noqa: BLE001
            print(f"[Grad-CAM gagal] {lm.name}: {e}")

    return {
        "model": lm.name,
        "arch": lm.arch,
        "params_m": lm.params_m,
        "label": label,
        "confidence": round(conf, 4),
        "probs": {c: round(float(p), 4) for c, p in zip(lm.class_names, probs)},
        "uncertain": uncertain,
        "advice": ADVICE["ragu"] if uncertain else ADVICE.get(label, ""),
        "inference_ms": round(infer_ms, 1),
        "gradcam_ms": round(cam_ms, 1) if cam_ms is not None else None,
        "input_image": to_data_url(img.resize((lm.img_size, lm.img_size), Image.BILINEAR)),
        "gradcam": cam_url,
    }


# ----------------------------------------------------------------- APLIKASI
@asynccontextmanager
async def lifespan(_: FastAPI):
    load_all_models()
    yield


app = FastAPI(title="Cek Kelayakan Ban Motor", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok" if REGISTRY else "tanpa-model",
        "device": str(DEVICE),
        "max_upload_mb": MAX_UPLOAD_MB,
        "low_conf": LOW_CONF,
        "models": [
            {"id": m.name, "arch": m.arch, "params_m": m.params_m, "img_size": m.img_size,
             "classes": m.class_names}
            for m in REGISTRY.values()
        ],
    }


@app.post("/api/predict")
def predict(
    file: UploadFile = File(...),
    model: str = Form("all"),
    gradcam: bool = Form(True),
):
    if not REGISTRY:
        raise HTTPException(503, "Belum ada model. Salin berkas .pth ke folder models/ lalu restart server.")
    if model != "all" and model not in REGISTRY:
        raise HTTPException(404, f"Model '{model}' tidak ditemukan.")

    img = read_image(file)
    targets = list(REGISTRY.values()) if model == "all" else [REGISTRY[model]]
    results = [run_model(lm, img, gradcam) for lm in targets]
    return {"filename": file.filename, "width": img.size[0], "height": img.size[1], "results": results}
