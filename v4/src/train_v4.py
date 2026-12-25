import sys
import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.dataset_loader_v4 import LicensePlateDataset
from models.model import CustomCNN
from models.loss_v4 import FocalDetectionLoss


# 1. CONFIG

BATCH_SIZE = 16
EPOCHS = 80
LEARNING_RATE = 0.001

IMG_SIZE = 416
GRID_SIZE = 26

CONF_THRESHOLD = 0.50  # nguong chuan de bao cao Precision/Recall/F1
IOU_THRESHOLD = 0.50
NMS_THRESHOLD = 0.50

PATIENCE = 15

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", DEVICE)


# 2. DATASET

TRAIN_IMAGE_DIR = ROOT / "dataset/processed/train/images"
TRAIN_LABEL_DIR = ROOT / "dataset/processed/train/labels"

VALID_IMAGE_DIR = ROOT / "dataset/processed/valid/images"
VALID_LABEL_DIR = ROOT / "dataset/processed/valid/labels"

train_dataset = LicensePlateDataset(
    image_dir=TRAIN_IMAGE_DIR,
    label_dir=TRAIN_LABEL_DIR,
    img_size=IMG_SIZE,
    grid_size=GRID_SIZE,
    augment=True   # tang cuong du lieu chi o tap train
)

valid_dataset = LicensePlateDataset(
    image_dir=VALID_IMAGE_DIR,
    label_dir=VALID_LABEL_DIR,
    img_size=IMG_SIZE,
    grid_size=GRID_SIZE,
    augment=False  # tap valid giu nguyen anh goc
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# 3. MODEL

model = CustomCNN().to(DEVICE)

criterion = FocalDetectionLoss(box_weight=2.0, neg_weight=2.0)

# Khoi tao bias objectness am de luc dau mo hinh khong bao "co bien"
# khap anh (xac suat ban dau ~0.12 thay vi 0.5)
with torch.no_grad():
    model.detection_head.bias[0] = -2.0

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

# Giam toc do hoc dan theo cosin ve gan 0 o epoch cuoi
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS
)


# 4. OUTPUT

SAVE_DIR = ROOT / "results/training"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = SAVE_DIR / "best_model_v4.pth"  # khong ghi de ban v3
CSV_PATH = SAVE_DIR / "training_metrics_v4.csv"  # giu CSV v3 de so sanh

CSV_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "train_obj_loss",
    "val_obj_loss",
    "train_box_loss",
    "val_box_loss",
    "precision",
    "recall",
    "f1",
    "map50",
    "gpu_utilization",
    "gpu_memory_allocated_gb",
    "gpu_memory_reserved_gb",
    "gpu_memory_peak_gb"
]

with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    writer.writeheader()


# 5. IOU

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


# 6. NMS

def nms(detections, threshold=NMS_THRESHOLD):

    detections = sorted(
        detections,
        key=lambda x: x[1],
        reverse=True
    )

    keep = []

    while detections:

        current = detections.pop(0)
        keep.append(current)

        detections = [
            det for det in detections
            if calculate_iou(
                current[0], det[0]
            ) < threshold
        ]

    return keep


# 7. DECODE PREDICTIONS

def decode_predictions(prediction):

    prediction = prediction.detach().cpu()

    scores = prediction[..., 0]

    indices = torch.nonzero(
        scores >= 0,
        as_tuple=False
    )

    detections = []

    for gy, gx in indices.tolist():

        pred = prediction[gy, gx]

        confidence = pred[0].item()

        x_local = pred[1].item()
        y_local = pred[2].item()

        w = pred[3].item()
        h = pred[4].item()

        xc = (gx + x_local) / GRID_SIZE
        yc = (gy + y_local) / GRID_SIZE

        x1 = max(0.0, xc - w / 2)
        y1 = max(0.0, yc - h / 2)
        x2 = min(1.0, xc + w / 2)
        y2 = min(1.0, yc + h / 2)

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append((
            [x1, y1, x2, y2],
            confidence
        ))

    return nms(detections)


# 8. LOAD GROUND TRUTH

def load_ground_truth(label_path):

    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:

        for line in f:

            values = line.strip().split()

            if len(values) != 5:
                continue

            _, xc, yc, w, h = map(float, values)

            boxes.append([
                max(0.0, xc - w / 2),
                max(0.0, yc - h / 2),
                min(1.0, xc + w / 2),
                min(1.0, yc + h / 2)
            ])

    return boxes


# 9. MATCH DETECTIONS

def match_detections(detections, gt_boxes):

    matched_gt = set()

    tp_flags = []
    fp_flags = []

    detections = sorted(
        detections,
        key=lambda x: x[1],
        reverse=True
    )

    for pred_box, score in detections:

        best_iou = 0
        best_index = -1

        for index, gt_box in enumerate(gt_boxes):

            if index in matched_gt:
                continue

            iou = calculate_iou(pred_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index >= 0 and best_iou >= IOU_THRESHOLD:

            matched_gt.add(best_index)
            tp_flags.append(1)
            fp_flags.append(0)

        else:

            tp_flags.append(0)
            fp_flags.append(1)

    return tp_flags, fp_flags, len(gt_boxes) - len(matched_gt)


# 10. AP50

def calculate_ap50(all_detections, total_gt):

    if total_gt == 0:
        return 0.0

    if not all_detections:
        return 0.0

    all_detections = sorted(
        all_detections,
        key=lambda x: x[0],
        reverse=True
    )

    tp = torch.tensor(
        [item[1] for item in all_detections],
        dtype=torch.float32
    )

    fp = torch.tensor(
        [item[2] for item in all_detections],
        dtype=torch.float32
    )

    tp_cum = torch.cumsum(tp, dim=0)
    fp_cum = torch.cumsum(fp, dim=0)

    recalls = tp_cum / total_gt
    precisions = tp_cum / (tp_cum + fp_cum + 1e-9)

    # Precision envelope

    recalls = torch.cat([
        torch.tensor([0.0]),
        recalls,
        torch.tensor([1.0])
    ])

    precisions = torch.cat([
        torch.tensor([0.0]),
        precisions,
        torch.tensor([0.0])
    ])

    for i in range(len(precisions) - 2, -1, -1):

        precisions[i] = max(
            precisions[i],
            precisions[i + 1]
        )

    changes = torch.where(
        recalls[1:] != recalls[:-1]
    )[0]

    ap = torch.sum(
        (recalls[changes + 1] - recalls[changes])
        * precisions[changes + 1]
    )

    return ap.item()


# 11. GPU INFORMATION

def get_gpu_utilization():

    if not torch.cuda.is_available():
        return ""

    try:

        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits"
            ],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            return float(result.stdout.strip().splitlines()[0])

    except Exception:
        pass

    return ""


# 12. VALIDATION

def evaluate_model():

    model.eval()

    val_total = 0.0
    val_obj = 0.0
    val_box = 0.0

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0

    all_ap_detections = []

    image_index = 0

    with torch.no_grad():

        for images, targets in valid_loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(images)

            total_loss, obj_loss, box_loss = criterion(
                outputs, targets
            )

            val_total += total_loss.item()
            val_obj += obj_loss.item()
            val_box += box_loss.item()

            for i in range(len(images)):

                image_path = valid_dataset.image_files[image_index]

                label_path = (
                    VALID_LABEL_DIR /
                    (image_path.stem + ".txt")
                )

                gt_boxes = load_ground_truth(label_path)

                detections = decode_predictions(outputs[i])

                # Fixed confidence metrics

                fixed_detections = [
                    det for det in detections
                    if det[1] >= CONF_THRESHOLD
                ]

                tp_flags, fp_flags, fn = match_detections(
                    fixed_detections,
                    gt_boxes
                )

                total_tp += sum(tp_flags)
                total_fp += sum(fp_flags)
                total_fn += fn

                # AP50: all confidence levels

                ap_tp, ap_fp, _ = match_detections(
                    detections,
                    gt_boxes
                )

                for det, tp_flag, fp_flag in zip(
                    detections, ap_tp, ap_fp
                ):

                    all_ap_detections.append((
                        det[1],
                        tp_flag,
                        fp_flag
                    ))

                total_gt += len(gt_boxes)
                image_index += 1

    batches = max(1, len(valid_loader))

    val_total /= batches
    val_obj /= batches
    val_box /= batches

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    map50 = calculate_ap50(
        all_ap_detections,
        total_gt
    )

    return {
        "val_loss": val_total,
        "val_obj_loss": val_obj,
        "val_box_loss": val_box,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": map50
    }


# 13. TRAINING

best_map50 = -1.0  # chon checkpoint theo mAP50, khong theo val_loss
counter = 0

for epoch in range(EPOCHS):

    model.train()

    train_total = 0.0
    train_obj = 0.0
    train_box = 0.0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for images, targets in train_loader:

        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(images)

        total_loss, obj_loss, box_loss = criterion(
            predictions,
            targets
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        train_total += total_loss.item()
        train_obj += obj_loss.item()
        train_box += box_loss.item()

    batches = max(1, len(train_loader))

    train_total /= batches
    train_obj /= batches
    train_box /= batches

    # Validation and detection metrics

    scheduler.step()

    metrics = evaluate_model()

    # GPU metrics

    if torch.cuda.is_available():

        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)

    else:

        allocated = ""
        reserved = ""
        peak = ""

    gpu_util = get_gpu_utilization()

    # Save CSV

    row = {
        "epoch": epoch + 1,
        "train_loss": train_total,
        "val_loss": metrics["val_loss"],
        "train_obj_loss": train_obj,
        "val_obj_loss": metrics["val_obj_loss"],
        "train_box_loss": train_box,
        "val_box_loss": metrics["val_box_loss"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "map50": metrics["map50"],
        "gpu_utilization": gpu_util,
        "gpu_memory_allocated_gb": allocated,
        "gpu_memory_reserved_gb": reserved,
        "gpu_memory_peak_gb": peak
    }

    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writerow(row)

    # Display

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    print(
        f"Train Loss: {train_total:.4f} | "
        f"Val Loss: {metrics['val_loss']:.4f}"
    )

    print(
        f"Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f} | "
        f"mAP50: {metrics['map50']:.4f}"
    )

    print(
        f"GPU Utilization: {gpu_util}% | "
        f"Memory: {allocated} GB | "
        f"Peak: {peak} GB"
    )

    # Best checkpoint

    if metrics["map50"] > best_map50:

        best_map50 = metrics["map50"]

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        counter = 0

        print("Saved Best Model V4 (mAP50 cao nhat)!")

    else:

        counter += 1

        print(
            f"Validation not improved: "
            f"{counter}/{PATIENCE}"
        )

    if counter >= PATIENCE:

        print("\nEarly Stopping!")
        break


print("\n===== TRAINING COMPLETED =====")
print("Best mAP50:", best_map50)
print("Model:", MODEL_PATH)
print("Metrics CSV:", CSV_PATH)
