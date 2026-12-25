
import random

import cv2
import torch
from torch.utils.data import Dataset
from pathlib import Path


class LicensePlateDataset(Dataset):
    def __init__(
        self,
        image_dir,
        label_dir,
        img_size=416,
        grid_size=26,
        augment=False,
    ):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.grid_size = grid_size
        self.augment = augment

        self.image_files = sorted([
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

    def __len__(self):
        return len(self.image_files)

    def _load_boxes(self, image_path):
        """Doc nhan YOLO, tra ve list [xc, yc, w, h] chuan hoa 0-1."""
        boxes = []
        label_path = self.label_dir / (image_path.stem + ".txt")
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    values = line.strip().split()
                    if len(values) != 5:
                        continue
                    _, xc, yc, w, h = map(float, values)
                    boxes.append([xc, yc, w, h])
        return boxes

    def _augment(self, image, boxes):
        """Bien doi anh (numpy HxWx3, RGB) va hop [xc, yc, w, h] tuong ung."""
        height, width = image.shape[:2]

        # 1. Lat ngang
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            boxes = [[1 - xc, yc, w, h] for xc, yc, w, h in boxes]

        # 2. Dich chuyen + phong to/thu nho quanh tam anh
        scale = random.uniform(0.9, 1.1)
        tx = random.uniform(-0.05, 0.05) * width
        ty = random.uniform(-0.05, 0.05) * height
        matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2), 0, scale
        )
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        image = cv2.warpAffine(
            image, matrix, (width, height),
            borderMode=cv2.BORDER_REPLICATE,
        )

        new_boxes = []
        for xc, yc, w, h in boxes:
            # Tam hop qua phep bien doi affine (toa do pixel)
            cx_px, cy_px = xc * width, yc * height
            new_cx = matrix[0, 0] * cx_px + matrix[0, 1] * cy_px + matrix[0, 2]
            new_cy = matrix[1, 0] * cx_px + matrix[1, 1] * cy_px + matrix[1, 2]
            new_xc, new_yc = new_cx / width, new_cy / height
            new_w, new_h = w * scale, h * scale
            # Bo hop neu tam bi day ra ngoai anh hoac hop qua nho
            if not (0.02 < new_xc < 0.98 and 0.02 < new_yc < 0.98):
                continue
            if new_w < 0.01 or new_h < 0.01:
                continue
            new_boxes.append([
                new_xc, new_yc,
                min(new_w, 1.0), min(new_h, 1.0),
            ])
        boxes = new_boxes

        # 3. Do sang / tuong phan
        if random.random() < 0.8:
            alpha = random.uniform(0.7, 1.3)   # tuong phan
            beta = random.uniform(-25, 25)     # do sang
            image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        return image, boxes

    def __getitem__(self, index):
        image_path = self.image_files[index]

        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Khong doc duoc anh: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = self._load_boxes(image_path)

        if self.augment:
            image, boxes = self._augment(image, boxes)

        image = cv2.resize(image, (self.img_size, self.img_size))
        image = torch.from_numpy(image).float()
        image = image.permute(2, 0, 1) / 255.0

        target = torch.zeros(self.grid_size, self.grid_size, 5)
        for xc, yc, w, h in boxes:
            grid_x = min(int(xc * self.grid_size), self.grid_size - 1)
            grid_y = min(int(yc * self.grid_size), self.grid_size - 1)
            if target[grid_y, grid_x, 0] == 1:
                continue
            x_local = xc * self.grid_size - grid_x
            y_local = yc * self.grid_size - grid_y
            target[grid_y, grid_x] = torch.tensor([
                1.0, x_local, y_local, w, h,
            ])

        return image, target
