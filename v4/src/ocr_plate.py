

import re

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# Ky tu OCR hay doc nham, sua theo vi tri tren bien so Viet Nam
LETTER_TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1", "T": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
    "A": "4",
}
DIGIT_TO_LETTER = {
    "0": "O", "1": "I", "2": "Z", "4": "A",
    "5": "S", "6": "G", "8": "B",
}

_reader = None


def get_reader(use_gpu=None):
    """Tao EasyOCR Reader mot lan duy nhat (lazy, tranh tai model khi import)."""
    global _reader
    if _reader is not None:
        return _reader

    try:
        import easyocr
    except ImportError as exc:
        raise ImportError(
            "Chua cai EasyOCR. Chay: pip install easyocr"
        ) from exc

    if use_gpu is None:
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except ImportError:
            use_gpu = False

    # 'en' du cho chu cai + chu so tren bien so, khong can tieng Viet
    _reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
    return _reader


def crop_plate(image, box, pad_x=0.08, pad_y=0.18):
   
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGB")

    width, height = image.size
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1

    left = max(0, int((x1 - bw * pad_x) * width))
    upper = max(0, int((y1 - bh * pad_y) * height))
    right = min(width, int((x2 + bw * pad_x) * width))
    lower = min(height, int((y2 + bh * pad_y) * height))

    if right <= left or lower <= upper:
        raise ValueError(f"Box khong hop le: {box}")

    return image.crop((left, upper, right, lower))


def preprocess_for_ocr(crop, target_height=160):
  
    crop = crop.convert("RGB")
    w, h = crop.size
    if h < target_height:
        scale = target_height / h
        crop = crop.resize(
            (max(1, int(w * scale)), target_height),
            Image.LANCZOS,
        )

    color = crop.filter(ImageFilter.UnsharpMask(radius=2, percent=120))

    gray = ImageOps.autocontrast(ImageOps.grayscale(crop), cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.4)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=2, percent=150))

    # Ban nhi phan: chu den nen trang, giup phan biet ky tu giong nhau
    # nhu 4/6, 1/7 tren anh mo. Nguong lay theo trung binh anh xam.
    arr = np.array(gray)
    threshold = int(arr.mean())
    binary = Image.fromarray(
        np.where(arr > threshold, 255, 0).astype(np.uint8)
    )

    return [np.array(color), np.array(gray), np.array(binary)]


def merge_fragments(results):
  
    items = []
    for bbox, text, conf in results:
        ys = [p[1] for p in bbox]
        xs = [p[0] for p in bbox]
        items.append({
            "text": text,
            "conf": float(conf),
            "x": min(xs),
            "y_center": sum(ys) / len(ys),
            "height": max(ys) - min(ys),
        })

    if not items:
        return "", 0.0

    # Gom dong: hai manh cung dong neu tam y lech nhau < 0.6 chieu cao chu
    items.sort(key=lambda it: it["y_center"])
    lines = []
    for it in items:
        placed = False
        for line in lines:
            ref = line[0]
            if abs(it["y_center"] - ref["y_center"]) < 0.6 * max(
                it["height"], ref["height"]
            ):
                line.append(it)
                placed = True
                break
        if not placed:
            lines.append([it])

    lines.sort(key=lambda line: sum(i["y_center"] for i in line) / len(line))
    text = "".join(
        "".join(i["text"] for i in sorted(line, key=lambda i: i["x"]))
        for line in lines
    )
    conf = sum(i["conf"] for i in items) / len(items)
    return text, conf


def normalize_plate_text(raw):
    
    text = re.sub(r"[^A-Za-z0-9]", "", raw or "").upper()
    if len(text) < 5:
        return text

    chars = list(text)
    # 2 ky tu dau: ma tinh/thanh, chac chan la so
    for i in range(min(2, len(chars))):
        chars[i] = LETTER_TO_DIGIT.get(chars[i], chars[i])
    # Ky tu thu 3: seri, chac chan la chu
    if len(chars) > 2:
        chars[2] = DIGIT_TO_LETTER.get(chars[2], chars[2])

   
    start = 3
    if len(chars) > 4 and chars[3].isalpha() and len(chars) - 4 >= 4:
        chars[3] = DIGIT_TO_LETTER.get(chars[3], chars[3])
        start = 4
    for i in range(start, len(chars)):
        chars[i] = LETTER_TO_DIGIT.get(chars[i], chars[i])

    text = "".join(chars)

  
    match = re.fullmatch(r"(\d{2}[A-Z]\d?)(\d{5})", text)
    if match:
        return f"{match.group(1)}-{match.group(2)[:3]}.{match.group(2)[3:]}"
    match = re.fullmatch(r"(\d{2}[A-Z]\d?)(\d{4})", text)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return text


def _ocr_variant(reader, variant):
    results = reader.readtext(
        variant,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        paragraph=False,
    )
    return merge_fragments(results)


def _plate_score(raw, conf):
   
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw or "")
    normalized = normalize_plate_text(raw)
    valid_format = bool(
        re.fullmatch(r"\d{2}[A-Z]\d?-\d{3}\.\d{2}", normalized)
        or re.fullmatch(r"\d{2}[A-Z]\d?-\d{4}", normalized)
    )
    length_score = -abs(len(cleaned) - 8)
    return (1 if valid_format else 0, length_score, conf)


def read_plate(crop, reader=None):
   
    reader = reader or get_reader()
    candidates = []

    for variant in preprocess_for_ocr(crop):
        raw, conf = _ocr_variant(reader, variant)
        candidates.append((raw, conf))

    # Bien 2 dong: cat doi ngang, chong lan 12% de khong mat chu o giua
    w, h = crop.size
    if h >= 40:
        overlap = int(h * 0.12)
        top = crop.crop((0, 0, w, h // 2 + overlap))
        bottom = crop.crop((0, h // 2 - overlap, w, h))
        for top_variant in preprocess_for_ocr(top, target_height=128):
            top_raw, top_conf = _ocr_variant(reader, top_variant)
            if len(re.sub(r"[^A-Za-z0-9]", "", top_raw)) < 2:
                continue
            for bottom_variant in preprocess_for_ocr(
                bottom, target_height=128
            ):
                bottom_raw, bottom_conf = _ocr_variant(
                    reader, bottom_variant
                )
                if len(re.sub(r"[^A-Za-z0-9]", "", bottom_raw)) < 3:
                    continue
                candidates.append((
                    top_raw + bottom_raw,
                    (top_conf + bottom_conf) / 2,
                ))

    extra = []
    for raw, conf in candidates:
        cleaned = re.sub(r"[^A-Za-z0-9]", "", raw or "").upper()
        match = re.fullmatch(r"(\d{5})(\d{2}[A-Z]\d?)", cleaned)
        if match:
            extra.append((match.group(2) + match.group(1), conf))
        match = re.fullmatch(r"(\d{4})(\d{2}[A-Z]\d?)", cleaned)
        if match:
            extra.append((match.group(2) + match.group(1), conf))
    candidates.extend(extra)

   
    from collections import Counter

    votes = Counter(normalize_plate_text(raw) for raw, _ in candidates)

    def final_score(candidate):
        raw, conf = candidate
        valid, length_score, _ = _plate_score(raw, conf)
        return (valid, length_score, votes[normalize_plate_text(raw)], conf)

    raw, conf = max(candidates, key=final_score)
    return {
        "raw": raw,
        "text": normalize_plate_text(raw),
        "confidence": round(conf, 3),
    }


def detect_and_read(image, detections, reader=None):
  
    output = []
    for box, score in detections:
        crop = crop_plate(image, box)
        ocr = read_plate(crop, reader=reader)
        output.append({
            "box": box,
            "detection_confidence": float(score),
            "crop": crop,
            "plate_text": ocr["text"],
            "ocr_raw": ocr["raw"],
            "ocr_confidence": ocr["confidence"],
        })
    return output
