from pathlib import Path
import shutil


RAW_DIR = Path("dataset/raw/Vietnamese License Plate.v8-train6.yolov8")


PROCESSED_DIR = Path("dataset/processed")

SETS = ["train", "valid", "test"]


def convert_polygon_to_bbox(coords):
    xs = coords[0::2]
    ys = coords[1::2]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min

    return x_center, y_center, width, height


def process_label(label_path, output_path):
    converted_lines = []

    if not label_path.exists():
        output_path.write_text("", encoding="utf-8")
        return 0

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    for line in lines:
        parts = line.strip().split()

        if not parts:
            continue

        class_id = parts[0]

        try:
            values = list(map(float, parts[1:]))
        except ValueError:
            continue

        if len(values) == 4:
            x_center, y_center, width, height = values

        elif len(values) >= 6 and len(values) % 2 == 0:
            x_center, y_center, width, height = convert_polygon_to_bbox(values)

        else:
            continue

     
        if not all(0 <= v <= 1 for v in [x_center, y_center, width, height]):
            continue

        converted_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}"
        )

    output_path.write_text(
        "\n".join(converted_lines),
        encoding="utf-8"
    )

    return len(converted_lines)


def main():
    total_images = 0
    total_boxes = 0

    for split in SETS:
        (PROCESSED_DIR / split / "images").mkdir(
            parents=True, exist_ok=True
        )
        (PROCESSED_DIR / split / "labels").mkdir(
            parents=True, exist_ok=True
        )

    print("BAT DAU CHUYEN DOI DATASET...\n")

    for split in SETS:
        source_images = RAW_DIR / split / "images"
        source_labels = RAW_DIR / split / "labels"

        output_images = PROCESSED_DIR / split / "images"
        output_labels = PROCESSED_DIR / split / "labels"

        image_files = [
            p for p in source_images.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        ]

        split_boxes = 0

        for image_path in image_files:
        
            shutil.copy2(
                image_path,
                output_images / image_path.name
            )

            label_path = source_labels / (image_path.stem + ".txt")
            output_label_path = output_labels / (image_path.stem + ".txt")

            boxes = process_label(label_path, output_label_path)

            split_boxes += boxes

        total_images += len(image_files)
        total_boxes += split_boxes

        print(f"===== {split.upper()} =====")
        print(f"So anh: {len(image_files)}")
        print(f"So Bounding Box sau chuyen doi: {split_boxes}")
        print()

    print("===== TONG KET =====")
    print(f"Tong so anh: {total_images}")
    print(f"Tong so Bounding Box: {total_boxes}")
    print("\nCHUYEN DOI DATASET HOAN TAT!")


if __name__ == "__main__":
    main()

