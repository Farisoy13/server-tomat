"""Server deteksi versi ringan (ONNX) untuk dijalankan online."""
import ast
import base64
import io
import os

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from PIL import Image, ImageDraw, ImageFont, ImageOps

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "best.onnx")
UKURAN = 640
CONF_MIN = 0.25

sesi = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
NAMA = ast.literal_eval(sesi.get_modelmeta().custom_metadata_map["names"])

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


def saring(mentah, iou_maks=0.7):
    """Ubah keluaran mentah YOLO menjadi baris x1, y1, x2, y2, skor, kelas (NMS)."""
    p = mentah.T
    kelas = p[:, 4:].argmax(1)
    skor = p[:, 4:].max(1)
    pakai = skor >= CONF_MIN
    p, kelas, skor = p[pakai], kelas[pakai], skor[pakai]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    k = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    luas = w * h
    urut = skor.argsort()[::-1]
    baris = []
    while urut.size and len(baris) < 300:
        i, sisa = urut[0], urut[1:]
        baris.append([*k[i], skor[i], kelas[i]])
        lt = np.maximum(k[i, :2], k[sisa, :2])
        rb = np.minimum(k[i, 2:], k[sisa, 2:])
        irisan = np.prod(np.clip(rb - lt, 0, None), axis=1)
        iou = irisan / (luas[i] + luas[sisa] - irisan + 1e-9)
        urut = sisa[(iou <= iou_maks) | (kelas[sisa] != kelas[i])]
    return baris


def deteksi_objek(img):
    """Kembalikan daftar (kotak, skor, kelas) dalam koordinat gambar asli."""
    w, h = img.size
    skala = min(UKURAN / w, UKURAN / h)
    nw, nh = round(w * skala), round(h * skala)
    kiri, atas = (UKURAN - nw) // 2, (UKURAN - nh) // 2
    kanvas = Image.new("RGB", (UKURAN, UKURAN), (114, 114, 114))
    kanvas.paste(img.resize((nw, nh), Image.BILINEAR), (kiri, atas))
    x = np.asarray(kanvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    keluaran = sesi.run(None, {sesi.get_inputs()[0].name: x})[0][0]
    if keluaran.shape[-1] != 6:  # format mentah (4 + jumlah kelas, N), perlu disaring
        keluaran = saring(keluaran)
    hasil = []
    for x1, y1, x2, y2, skor, kelas in keluaran:
        if skor < CONF_MIN:
            continue
        kotak = [
            float(np.clip((x1 - kiri) / skala, 0, w - 1)),
            float(np.clip((y1 - atas) / skala, 0, h - 1)),
            float(np.clip((x2 - kiri) / skala, 0, w - 1)),
            float(np.clip((y2 - atas) / skala, 0, h - 1)),
        ]
        hasil.append((kotak, float(skor), int(kelas)))
    return hasil


@app.route("/")
def index():
    return "Server deteksi penyakit daun tomat AKTIF"


@app.route("/deteksi", methods=["POST"])
def deteksi():
    if "gambar" not in request.files:
        return jsonify(error="Field 'gambar' tidak ditemukan"), 400

    img = Image.open(request.files["gambar"].stream)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1280, 1280))

    temuan = deteksi_objek(img)
    daftar = [f"{NAMA[k]} ({s:.0%})" for _, s, k in temuan]
    teks = ", ".join(daftar) if daftar else "Tidak ada penyakit terdeteksi"

    gambar = img.copy()
    pena = ImageDraw.Draw(gambar)
    tebal = max(2, max(gambar.size) // 300)
    huruf = ImageFont.load_default(size=max(14, max(gambar.size) // 45))
    for (x1, y1, x2, y2), s, k in temuan:
        pena.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=tebal)
        label = f"{NAMA[k]} {s:.0%}"
        bx = pena.textbbox((x1, y1), label, font=huruf)
        pena.rectangle(bx, fill=(255, 0, 0))
        pena.text((x1, y1), label, fill=(255, 255, 255), font=huruf)

    buf = io.BytesIO()
    gambar.save(buf, format="JPEG", quality=85)
    return jsonify(
        hasil=teks,
        gambar_deteksi=base64.b64encode(buf.getvalue()).decode("ascii"),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
