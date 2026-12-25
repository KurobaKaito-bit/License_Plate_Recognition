# Nhận dạng biển số xe bằng mạng nơ-ron tích chập

Hệ thống định vị biển số trong ảnh bằng CNN tự thiết kế (PyTorch), cắt vùng biển trên ảnh gốc, rồi đọc ký tự bằng EasyOCR có sẵn kết hợp hậu xử lý theo định dạng biển số Việt Nam. Ứng dụng trình diễn bằng Streamlit.

Sinh viên: Nguyễn Phúc Hiến — MSSV DTN255748013 — Lớp Trí tuệ nhân tạo 57 — Khoa Nghiên cứu địa tin học, Trường Đại học Nông Lâm Thái Nguyên.
Học phần: Công cụ và nền tảng lập trình trí tuệ nhân tạo. Giảng viên hướng dẫn: Vũ Đức Quang.

## Hai phiên bản để so sánh

Repository gồm hai thư mục riêng:

- **`v3/`** — bản trước cải thiện: hàm mất mát gốc, chưa tăng cường dữ liệu. Trên tập kiểm chứng ở ngưỡng tin cậy 0,70, bản này có 633 hộp báo giả, Precision 0,1515, F1 0,2525.
- **`v4/`** — bản cải thiện: focal loss kết hợp hard negative mining, bỏ qua các ô kề biển số, tăng cường dữ liệu, AdamW với lịch giảm tốc độ học cosine, chọn checkpoint theo mAP@0.5. Cùng điều kiện đánh giá, hộp báo giả giảm còn 14, Precision 0,8923, F1 0,8315.

Mỗi thư mục giữ nguyên cấu trúc `models/`, `src/`, `web/`, `results/` như khi huấn luyện, nên muốn chạy bản nào thì đứng trong thư mục của bản đó.

## Kết quả chính (mô hình v4)

- Checkpoint tốt nhất theo mAP@0.5 trên tập kiểm chứng: epoch 73, mAP@0.5 = 0,8399.
- Tập kiểm chứng (162 ảnh, 149 biển), ngưỡng tin cậy 0,70: Precision 0,8923, Recall 0,7785, F1 0,8315, Mean IoU 0,7975.
- Tập kiểm tra độc lập (160 ảnh, 175 biển), ngưỡng tin cậy 0,70: Precision 0,8957, Recall 0,8343, F1 0,8639, Mean IoU 0,7949.
- Ngưỡng tin cậy vận hành mặc định của ứng dụng: **0,70** (điểm F1 cao nhất trên cả hai tập).

## Dữ liệu

Dữ liệu lấy từ Roboflow "Vietnamese License Plate" v8, định dạng YOLO, nhãn đa giác được chuyển thành hộp chữ nhật bao ngoài bằng `v3/src/convert_dataset.py`. Thư mục `dataset/` không đưa lên repository này; link dataset được ghi trong báo cáo kèm theo. Muốn huấn luyện lại, tải dữ liệu về và đặt vào `v4/dataset/processed/` gồm ba thư mục `train/`, `valid/`, `test/`.

## Cài đặt

Môi trường đã dùng: Python 3.14 (conda `bsx`), PyTorch bản CUDA (`torch 2.14.1+cu130`) trên GPU NVIDIA GeForce RTX 4050 Laptop 6 GB. Máy không có GPU vẫn chạy được, chỉ chậm hơn.

Cài các thư viện phụ trợ:

```powershell
python -m pip install -r requirements.txt
```

PyTorch và EasyOCR cài riêng, theo đúng thứ tự để EasyOCR không ghi đè PyTorch CUDA bằng bản CPU:

1. Cài PyTorch bản CUDA phù hợp với phiên bản Python và GPU của máy, rồi kiểm tra:

   ```powershell
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

2. Cài EasyOCR không kèm phụ thuộc tự động, sau đó kiểm tra lại PyTorch vẫn nhận GPU:

   ```powershell
   python -m pip install --no-deps easyocr
   python -c "import easyocr, torch; print('easyocr ok', torch.cuda.is_available())"
   ```

Không chạy `pip install easyocr` trần trong môi trường đã có PyTorch CUDA, vì trình cài đặt có thể thay PyTorch bằng bản CPU.

## Chạy ứng dụng (bản v4)

Đứng trong thư mục `v4/`:

```powershell
python -m streamlit run web/app_v4.py
```

Trong ứng dụng, đặt ngưỡng tin cậy ở **0,70**, tải ảnh phương tiện lên để xem hộp bao, ảnh biển đã cắt và chuỗi ký tự đọc được. Tắt ứng dụng bằng `Ctrl + C` trong terminal. Sau khi sửa `src/ocr_plate.py`, phải tắt hẳn ứng dụng rồi chạy lại vì Streamlit giữ module cũ trong bộ nhớ.

## Huấn luyện và đánh giá lại (bản v4)

Đứng trong thư mục `v4/`:

```powershell
# Huấn luyện mô hình v4 (80 epoch, batch 16, patience 15 theo mAP@0.5)
python src/train_v4.py

# Đánh giá v4 trên tập kiểm chứng và tập kiểm tra (bốn ngưỡng 0,30 / 0,50 / 0,70 / 0,90)
python src/evaluate.py
python src/evaluate_test_v4.py

# Vẽ lại biểu đồ huấn luyện từ file chỉ số (lưu vào results/charts)
python src/plot_training.py --csv results/training/training_metrics_v4.csv
```

Bản v3 huấn luyện tương tự bằng `python src/train.py` trong thư mục `v3/`.

## Ghi chú

- Bài toán phát hiện vật thể không dùng Accuracy: phần lớn ô lưới 26x26 không chứa biển nên chỉ số này cao giả tạo. Báo cáo dùng Precision, Recall, F1, mAP@0.5 (cùng chỉ số với cách ghi mAP50) và Mean IoU.
- Phần đọc ký tự dùng EasyOCR có sẵn theo góp ý của giảng viên; phần tự xây dựng là định vị, cắt biển, ghép hai dòng và hậu xử lý theo định dạng biển Việt Nam. Trên ảnh mờ hoặc chụp nghiêng, OCR vẫn có thể sai một ký tự (ví dụ biển 47E-002.50 đọc thành 67E-002.50), giới hạn này được trình bày trong báo cáo.
