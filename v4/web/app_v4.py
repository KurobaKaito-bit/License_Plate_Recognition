
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
import torch
import numpy as np

from PIL import Image, ImageDraw, ImageFont
from models.model import CustomCNN

try:
    from src.ocr_plate import crop_plate, read_plate
    OCR_AVAILABLE = True
    OCR_IMPORT_ERROR = None
except Exception as exc:  # app van chay phan dinh vi neu thieu OCR
    crop_plate = None
    read_plate = None
    OCR_AVAILABLE = False
    OCR_IMPORT_ERROR = exc



# 1. CONFIGURATION


IMG_SIZE = 416
GRID_SIZE = 26

MODEL_PATH = ROOT / "results/training/best_model_v4.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)



# 2. WEB INTERFACE


st.set_page_config(
    page_title="Nhận dạng biển số xe",
    page_icon="🚘",
    layout="wide"
)

st.title("🚘 HỆ THỐNG NHẬN DẠNG BIỂN SỐ XE")

st.write(
    "Ứng dụng sử dụng mô hình CNN tự thiết kế "
    "để phát hiện vị trí biển số xe trong hình ảnh."
)

st.divider()



# 3. LOAD MODEL


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình: {MODEL_PATH}"
        )

    model = CustomCNN().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


try:
    model = load_model()
    st.success(
        f"Mô hình {MODEL_PATH.name} đã sẵn sàng - Thiết bị: {DEVICE}"
    )

except Exception as e:
    st.error(f"Lỗi tải mô hình: {e}")
    st.stop()



# 4. IMAGE PREPROCESSING


def preprocess_image(image):

    resized = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    array = np.array(resized).astype(
        np.float32
    ) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)



# 5. IOU


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(
        0, y2 - y1
    )

    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )

    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0



# 6. NON-MAXIMUM SUPPRESSION


def nms(boxes, scores, threshold=0.5):

    indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    keep = []

    while indices:

        current = indices.pop(0)
        keep.append(current)

        remaining = []

        for i in indices:

            if calculate_iou(
                boxes[current],
                boxes[i]
            ) < threshold:

                remaining.append(i)

        indices = remaining

    return keep



# 7. PREDICTION


def predict(image, confidence_threshold):

    tensor = preprocess_image(image)

    with torch.no_grad():

        output = model(tensor)[0].cpu().numpy()

    boxes = []
    scores = []

    for gy in range(GRID_SIZE):

        for gx in range(GRID_SIZE):

            values = output[gy, gx]

            confidence = float(values[0])

            if confidence < confidence_threshold:
                continue

            x_local, y_local, w, h = values[1:5]

            # x_local, y_local là tọa độ tương đối trong ô lưới,
            # phải cộng vị trí ô (gx, gy) rồi chia GRID_SIZE
            xc = (gx + x_local) / GRID_SIZE
            yc = (gy + y_local) / GRID_SIZE

            x1 = max(0.0, float(xc - w / 2))
            y1 = max(0.0, float(yc - h / 2))

            x2 = min(1.0, float(xc + w / 2))
            y2 = min(1.0, float(yc + h / 2))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            scores.append(confidence)

    keep = nms(boxes, scores, 0.5)

    return [
        (boxes[i], scores[i])
        for i in keep
    ]



# 8. DRAW RESULTS


def draw_results(image, detections):

    result = image.copy()
    draw = ImageDraw.Draw(result)

    width, height = result.size

    try:
        font = ImageFont.truetype(
            "arial.ttf", 20
        )
    except OSError:
        font = ImageFont.load_default()

    for box, confidence in detections:

        x1 = int(box[0] * width)
        y1 = int(box[1] * height)

        x2 = int(box[2] * width)
        y2 = int(box[3] * height)

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="lime",
            width=4
        )

        draw.text(
            (x1, max(0, y1 - 25)),
            f"License Plate: {confidence:.2f}",
            fill="lime",
            font=font
        )

    return result



# 9. UPLOAD IMAGE


st.subheader("📤 Tải ảnh lên")

uploaded_file = st.file_uploader(
    "Chọn ảnh phương tiện",
    type=["jpg", "jpeg", "png"]
)

confidence_threshold = st.slider(
    "Ngưỡng Confidence",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05
)

use_ocr = st.checkbox(
    "Cắt biển số và đọc ký tự bằng EasyOCR",
    value=OCR_AVAILABLE,
    disabled=not OCR_AVAILABLE,
)
if not OCR_AVAILABLE:
    st.warning(
        "Chưa dùng được phần OCR (kiểm tra src/ocr_plate.py và "
        f"EasyOCR): {OCR_IMPORT_ERROR}"
    )



# 10. RUN DETECTION


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ảnh đầu vào")
        st.image(
            image,
            use_container_width=True
        )

    if st.button(
        "🔍 NHẬN DẠNG BIỂN SỐ",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Mô hình đang xử lý ảnh..."):

            detections = predict(
                image,
                confidence_threshold
            )

            result = draw_results(
                image,
                detections
            )

        with col2:

            st.subheader("Kết quả nhận dạng")

            st.image(
                result,
                use_container_width=True
            )

        st.divider()

        st.subheader("📊 Thống kê kết quả")

        col_a, col_b = st.columns(2)

        col_a.metric(
            "Số vùng phát hiện",
            len(detections)
        )

        col_b.metric(
            "Confidence trung bình",
            f"{np.mean([x[1] for x in detections]):.2%}"
            if detections else "0%"
        )

        if detections:
            st.success(
                f"Phát hiện {len(detections)} vùng nghi là biển số."
            )
        else:
            st.warning(
                "Không phát hiện được vùng biển số ở ngưỡng Confidence hiện tại."
            )

        if detections and use_ocr:
            st.divider()
            st.subheader("🔎 Biển số đã cắt và ký tự đọc được")

            # Chi OCR toi da 5 hop tin cay nhat de tranh cham khi con bao gia
            for index, (box, confidence) in enumerate(detections[:5], start=1):
                crop_col, text_col = st.columns([1, 1])
                try:
                    crop = crop_plate(image, box)
                    with crop_col:
                        st.image(
                            crop,
                            caption=(
                                f"Biển {index} - độ tin cậy định vị "
                                f"{confidence:.2%}"
                            ),
                            use_container_width=True,
                        )
                    with text_col:
                        with st.spinner("Đang đọc ký tự..."):
                            result_ocr = read_plate(crop)
                        plate_text = result_ocr.get("text") or "(không đọc được)"
                        st.markdown(f"### {plate_text}")
                        st.write(
                            "Chữ OCR gốc: "
                            f"`{result_ocr.get('raw') or '(trống)'}`"
                        )
                        st.write(
                            "Độ tin cậy OCR: "
                            f"{float(result_ocr.get('confidence', 0)):.2%}"
                        )
                except Exception as exc:
                    st.error(f"Không đọc được biển {index}: {exc}")

            if len(detections) > 5:
                st.info(
                    "Chỉ đọc OCR 5 vùng có độ tin cậy cao nhất; "
                    "hãy tăng ngưỡng Confidence để lọc bớt hộp báo giả."
                )

st.divider()

st.caption(
    "Đề tài: Nhận dạng biển số xe | "
    "Mô hình: Custom CNN | "
    "Framework: PyTorch"
)
