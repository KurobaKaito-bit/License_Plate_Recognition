
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class LicensePlateDataset(Dataset):

    def __init__(self, image_dir, label_dir, img_size=416, grid_size=26):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)

        self.img_size = img_size
        self.grid_size = grid_size

        self.image_files = sorted([
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_path = self.image_files[index]

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Khong doc duoc anh: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))

        image = torch.from_numpy(image).float()
        image = image.permute(2, 0, 1) / 255.0

        target = torch.zeros(
            self.grid_size,
            self.grid_size,
            5
        )

        label_path = self.label_dir / (image_path.stem + ".txt")

        if label_path.exists():
            with open(label_path, "r") as f:
                lines = f.readlines()

            for line in lines:
                values = line.strip().split()

                if len(values) != 5:
                    continue

                _, xc, yc, w, h = map(float, values)

                grid_x = min(
                    int(xc * self.grid_size),
                    self.grid_size - 1
                )

                grid_y = min(
                    int(yc * self.grid_size),
                    self.grid_size - 1
                )

                if target[grid_y, grid_x, 0] == 1:
                    continue

                # Chuyen toa do tam sang toa do tuong doi trong o luoi
                x_local = xc * self.grid_size - grid_x
                y_local = yc * self.grid_size - grid_y

                target[grid_y, grid_x] = torch.tensor([
                    1.0,
                    x_local,
                    y_local,
                    w,
                    h
                ])

        return image, target


if __name__ == "__main__":

    dataset = LicensePlateDataset(
        image_dir="dataset/processed/train/images",
        label_dir="dataset/processed/train/labels"
    )

    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    print(" KIEM TRA DATASET LOADER V3 ")
    print("Tong so anh:", len(dataset))

    images, targets = next(iter(dataloader))

    print("Image Batch Shape:", images.shape)
    print("Target Batch Shape:", targets.shape)

    print("Gia tri Pixel Min:", images.min().item())
    print("Gia tri Pixel Max:", images.max().item())

    positive_mask = targets[..., 0] == 1

    print(
        "So Grid co Bounding Box:",
        positive_mask.sum().item()
    )

    if positive_mask.any():
        boxes = targets[..., 1:5][positive_mask]

        print("Toa do X local min/max:",
              boxes[:, 0].min().item(),
              boxes[:, 0].max().item())

        print("Toa do Y local min/max:",
              boxes[:, 1].min().item(),
              boxes[:, 1].max().item())

        print("Width min/max:",
              boxes[:, 2].min().item(),
              boxes[:, 2].max().item())

        print("Height min/max:",
              boxes[:, 3].min().item(),
              boxes[:, 3].max().item())
