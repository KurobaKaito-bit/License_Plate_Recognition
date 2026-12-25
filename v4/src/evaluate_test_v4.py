
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import torch
from torch.utils.data import DataLoader

from src.dataset_loader import LicensePlateDataset
from models.model import CustomCNN



# 1. CONFIG


IMG_SIZE = 416
GRID_SIZE = 26

CONF_THRESHOLDS = [0.30, 0.50, 0.70, 0.90]

IOU_THRESHOLD = 0.50
NMS_THRESHOLD = 0.30

VISUAL_THRESHOLD = 0.90
MAX_VISUAL_IMAGES = 20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_DIR = ROOT / "dataset/processed/test/images"
LABEL_DIR = ROOT / "dataset/processed/test/labels"

MODEL_PATH = ROOT / "results/training/best_model_v4.pth"

OUTPUT_DIR = ROOT / "results/predictions_test_v4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



# 2. DATASET


if not IMAGE_DIR.exists() or not LABEL_DIR.exists():
    raise FileNotFoundError(
        "Khong tim thay tap test tai dataset/processed/test/. "
        "Kiem tra lai thu muc dataset/processed/ tren may."
    )

dataset = LicensePlateDataset(
    image_dir=IMAGE_DIR,
    label_dir=LABEL_DIR,
    img_size=IMG_SIZE,
    grid_size=GRID_SIZE
)

dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

def main():

    # Phần khởi tạo dataset
    # Phần load model
    # Phần chạy evaluation
    # Phần in kết quả

    pass


if __name__ == "__main__":
    main()


# 3. LOAD MODEL V4


if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Khong tim thay model: {MODEL_PATH}"
    )

model = CustomCNN().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

print("Thiet bi:", DEVICE)
print("Da load Best Model V4!")
print("Test images:", len(dataset))



# 4. IOU


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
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

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0



# 5. NON-MAXIMUM SUPPRESSION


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

        indices = [
            i for i in indices
            if calculate_iou(
                boxes[current],
                boxes[i]
            ) < threshold
        ]

    return keep



# 6. DECODE V4


def decode_predictions(
    predictions,
    confidence_threshold,
    
):

    predictions = predictions.detach().cpu()

    scores = predictions[..., 0]

    # Lay cac o Grid vuot nguong Confidence
    indices = torch.nonzero(
        scores >= confidence_threshold,
        as_tuple=False
    )

    if len(indices) == 0:
        return []

    results = []

    for gy, gx in indices.tolist():

        pred = predictions[gy, gx]

        confidence = pred[0].item()

        # Toa do local
        x_local = pred[1].item()
        y_local = pred[2].item()

        # Kich thuoc chuan hoa theo toan anh
        w = pred[3].item()
        h = pred[4].item()

        # Chuyen toa do local sang toa do toan anh
        xc = (gx + x_local) / GRID_SIZE
        yc = (gy + y_local) / GRID_SIZE

        # Chuyen sang xyxy
        x1 = max(0.0, xc - w / 2)
        y1 = max(0.0, yc - h / 2)

        x2 = min(1.0, xc + w / 2)
        y2 = min(1.0, yc + h / 2)

        if x2 <= x1 or y2 <= y1:
            continue

        results.append((
            [x1, y1, x2, y2],
            confidence
        ))

    if not results:
        return []

    boxes = [item[0] for item in results]
    scores_list = [item[1] for item in results]

    keep = nms(
         boxes,
         scores_list,
         threshold=NMS_THRESHOLD
    )
    return [
        results[i] for i in keep
    ]



# 7. GROUND TRUTH


def load_ground_truth(label_path):

    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r") as f:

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



# 8. SAVE VISUALIZATION


def save_visualization(image_path, gt_boxes, predictions):

    image = cv2.imread(str(image_path))

    if image is None:
        return

    height, width = image.shape[:2]

    # Ground Truth: GREEN
    for box in gt_boxes:

        x1, y1, x2, y2 = box

        p1 = (int(x1 * width), int(y1 * height))
        p2 = (int(x2 * width), int(y2 * height))

        cv2.rectangle(
            image, p1, p2, (0, 255, 0), 2
        )

        cv2.putText(
            image,
            "GT",
            (p1[0], max(20, p1[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Prediction: RED
    for box, score in predictions:

        x1, y1, x2, y2 = box

        p1 = (int(x1 * width), int(y1 * height))
        p2 = (int(x2 * width), int(y2 * height))

        cv2.rectangle(
            image, p1, p2, (0, 0, 255), 2
        )

        cv2.putText(
            image,
            f"Pred {score:.2f}",
            (p1[0], min(height - 5, p1[1] + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    output_path = OUTPUT_DIR / image_path.name

    cv2.imwrite(str(output_path), image)



# 9. MATCH PREDICTIONS


def match_predictions(predictions, ground_truth):

    predictions = sorted(
        predictions,
        key=lambda x: x[1],
        reverse=True
    )

    matched_gt = set()

    tp = 0
    fp = 0
    iou_sum = 0.0

    for pred_box, score in predictions:

        best_iou = 0
        best_index = -1

        for index, gt_box in enumerate(ground_truth):

            if index in matched_gt:
                continue

            iou = calculate_iou(
                pred_box,
                gt_box
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index >= 0 and best_iou >= IOU_THRESHOLD:

            tp += 1
            matched_gt.add(best_index)
            iou_sum += best_iou

        else:
            fp += 1

    fn = len(ground_truth) - len(matched_gt)

    return tp, fp, fn, iou_sum



# 10. EVALUATION


for conf_threshold in CONF_THRESHOLDS:

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_iou = 0.0

    total_gt = 0
    total_images = 0

    print("\n================================")
    print("CONF THRESHOLD:", conf_threshold)
    print("================================")

    with torch.no_grad():

        for images, targets in dataloader:

            images = images.to(DEVICE)

            outputs = model(images)

            for i in range(len(images)):

                image_path = dataset.image_files[total_images]

                label_path = LABEL_DIR / (
                    image_path.stem + ".txt"
                )

                gt_boxes = load_ground_truth(label_path)

                pred_boxes = decode_predictions(
                    outputs[i],
                    conf_threshold
                )

                tp, fp, fn, iou_sum = match_predictions(
                    pred_boxes,
                    gt_boxes
                )

                total_tp += tp
                total_fp += fp
                total_fn += fn
                total_iou += iou_sum

                total_gt += len(gt_boxes)
                total_images += 1

                if (
                    conf_threshold == VISUAL_THRESHOLD
                    and total_images <= MAX_VISUAL_IMAGES
                ):

                    save_visualization(
                        image_path,
                        gt_boxes,
                        pred_boxes
                    )

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    mean_iou = (
        total_iou / total_tp
        if total_tp else 0
    )

    print("Test images:", total_images)
    print("Ground Truth:", total_gt)

    print("TP:", total_tp)
    print("FP:", total_fp)
    print("FN:", total_fn)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Mean IoU:  {mean_iou:.4f}")


print("\n===== V4 TEST EVALUATION COMPLETED =====")
print("Visualization folder:", OUTPUT_DIR)
