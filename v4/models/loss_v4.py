
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalDetectionLoss(nn.Module):
    def __init__(
        self,
        box_weight=2.0,      # giu nguyen nhu ban cu
        neg_weight=2.0,      # phat o bao gia nang gap doi o dung
        gamma=2.0,           # he so focal chuan cua RetinaNet
        hard_neg_per_image=20,  # so o am kho nhat moi anh duoc phat
        ignore_neighbors=True,
    ):
        super().__init__()
        self.box_weight = box_weight
        self.neg_weight = neg_weight
        self.gamma = gamma
        self.hard_neg_per_image = hard_neg_per_image
        self.ignore_neighbors = ignore_neighbors

    def _focal_per_cell(self, pred, target):
        """Focal loss cho tung o. pred la xac suat (model da qua sigmoid)."""
        pred = pred.clamp(min=1e-6, max=1 - 1e-6)
        # p_t: xac suat model gan cho dap an dung
        p_t = torch.where(target == 1, pred, 1 - pred)
        bce = F.binary_cross_entropy(pred, target, reduction="none")
        return ((1 - p_t) ** self.gamma) * bce

    def _neighbor_mask(self, positive_mask):
        """Danh dau 8 o ke ben moi o duong (khong tinh ca o duong)."""
        # positive_mask: (B, G, G) -> maxpool 3x3 lan ra cac o ke
        x = positive_mask.float().unsqueeze(1)          # (B, 1, G, G)
        dilated = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        neighbors = (dilated.squeeze(1) > 0) & (~positive_mask)
        return neighbors

    def forward(self, predictions, targets):
        batch_size, grid_size, _, _ = predictions.shape

        pred_obj = predictions[..., 0]
        target_obj = targets[..., 0]

        positive_mask = target_obj == 1
        negative_mask = target_obj == 0

        if self.ignore_neighbors and positive_mask.any():
            negative_mask = negative_mask & (~self._neighbor_mask(positive_mask))

        focal = self._focal_per_cell(pred_obj, target_obj)

        # --- O duong: trung binh focal tren cac o co bien ---
        if positive_mask.any():
            positive_loss = focal[positive_mask].mean()
        else:
            positive_loss = pred_obj.sum() * 0

        # --- O am: chi phat K o kho nhat (bao gia tu tin nhat) ---
        if negative_mask.any():
            neg_focal = focal[negative_mask]
            k = min(
                self.hard_neg_per_image * batch_size,
                neg_focal.numel(),
            )
            hardest = torch.topk(neg_focal, k).values
            negative_loss = hardest.mean()
        else:
            negative_loss = pred_obj.sum() * 0

        obj_loss = positive_loss + self.neg_weight * negative_loss

        # --- Box loss: GIoU, giu nguyen cach tinh cua loss.py cu ---
        if positive_mask.any():
            pred_boxes = predictions[..., 1:5][positive_mask]
            true_boxes = targets[..., 1:5][positive_mask]

            device = predictions.device
            grid_y, grid_x = torch.meshgrid(
                torch.arange(grid_size, device=device),
                torch.arange(grid_size, device=device),
                indexing="ij",
            )
            grid_x = grid_x.unsqueeze(0).expand(
                batch_size, -1, -1
            )[positive_mask].float()
            grid_y = grid_y.unsqueeze(0).expand(
                batch_size, -1, -1
            )[positive_mask].float()

            pred_cx = (grid_x + pred_boxes[:, 0]) / grid_size
            pred_cy = (grid_y + pred_boxes[:, 1]) / grid_size
            true_cx = (grid_x + true_boxes[:, 0]) / grid_size
            true_cy = (grid_y + true_boxes[:, 1]) / grid_size

            pred_w, pred_h = pred_boxes[:, 2], pred_boxes[:, 3]
            true_w, true_h = true_boxes[:, 2], true_boxes[:, 3]

            pred_x1, pred_y1 = pred_cx - pred_w / 2, pred_cy - pred_h / 2
            pred_x2, pred_y2 = pred_cx + pred_w / 2, pred_cy + pred_h / 2
            true_x1, true_y1 = true_cx - true_w / 2, true_cy - true_h / 2
            true_x2, true_y2 = true_cx + true_w / 2, true_cy + true_h / 2

            inter_w = (
                torch.minimum(pred_x2, true_x2)
                - torch.maximum(pred_x1, true_x1)
            ).clamp(min=0)
            inter_h = (
                torch.minimum(pred_y2, true_y2)
                - torch.maximum(pred_y1, true_y1)
            ).clamp(min=0)
            intersection = inter_w * inter_h

            union = pred_w * pred_h + true_w * true_h - intersection
            eps = 1e-7
            iou = intersection / (union + eps)

            enclosing_w = (
                torch.maximum(pred_x2, true_x2)
                - torch.minimum(pred_x1, true_x1)
            ).clamp(min=0)
            enclosing_h = (
                torch.maximum(pred_y2, true_y2)
                - torch.minimum(pred_y1, true_y1)
            ).clamp(min=0)
            enclosing_area = enclosing_w * enclosing_h

            giou = iou - (enclosing_area - union) / (enclosing_area + eps)
            box_loss = (1 - giou).mean()
        else:
            box_loss = predictions[..., 1:5].sum() * 0

        total_loss = obj_loss + self.box_weight * box_loss
        return total_loss, obj_loss, box_loss
