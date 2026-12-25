
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomDetectionLoss(nn.Module):

    def __init__(self, box_weight=2.0):
        super().__init__()

        self.box_weight = box_weight

    def forward(self, predictions, targets):

        batch_size, grid_size, _, _ = predictions.shape

        pred_obj = predictions[..., 0]
        target_obj = targets[..., 0]

        positive_mask = target_obj == 1
        negative_mask = target_obj == 0

        if positive_mask.any():
            positive_loss = F.binary_cross_entropy(
                pred_obj[positive_mask],
                target_obj[positive_mask]
            )
        else:
            positive_loss = pred_obj.sum() * 0

        if negative_mask.any():
            negative_loss = F.binary_cross_entropy(
                pred_obj[negative_mask],
                target_obj[negative_mask]
            )
        else:
            negative_loss = pred_obj.sum() * 0

        obj_loss = 0.5 * (
            positive_loss + negative_loss
        )

        if positive_mask.any():

            pred_boxes = predictions[..., 1:5][positive_mask]
            true_boxes = targets[..., 1:5][positive_mask]

            device = predictions.device

            grid_y, grid_x = torch.meshgrid(
                torch.arange(grid_size, device=device),
                torch.arange(grid_size, device=device),
                indexing="ij"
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

            pred_w = pred_boxes[:, 2]
            pred_h = pred_boxes[:, 3]

            true_w = true_boxes[:, 2]
            true_h = true_boxes[:, 3]

            pred_x1 = pred_cx - pred_w / 2
            pred_y1 = pred_cy - pred_h / 2
            pred_x2 = pred_cx + pred_w / 2
            pred_y2 = pred_cy + pred_h / 2

            true_x1 = true_cx - true_w / 2
            true_y1 = true_cy - true_h / 2
            true_x2 = true_cx + true_w / 2
            true_y2 = true_cy + true_h / 2

            inter_x1 = torch.maximum(pred_x1, true_x1)
            inter_y1 = torch.maximum(pred_y1, true_y1)
            inter_x2 = torch.minimum(pred_x2, true_x2)
            inter_y2 = torch.minimum(pred_y2, true_y2)

            inter_w = (inter_x2 - inter_x1).clamp(min=0)
            inter_h = (inter_y2 - inter_y1).clamp(min=0)

            intersection = inter_w * inter_h

            pred_area = pred_w * pred_h
            true_area = true_w * true_h

            union = pred_area + true_area - intersection

            eps = 1e-7

            iou = intersection / (union + eps)

            enclosing_x1 = torch.minimum(pred_x1, true_x1)
            enclosing_y1 = torch.minimum(pred_y1, true_y1)
            enclosing_x2 = torch.maximum(pred_x2, true_x2)
            enclosing_y2 = torch.maximum(pred_y2, true_y2)

            enclosing_w = (enclosing_x2 - enclosing_x1).clamp(min=0)
            enclosing_h = (enclosing_y2 - enclosing_y1).clamp(min=0)

            enclosing_area = enclosing_w * enclosing_h

            giou = iou - (
                (enclosing_area - union) /
                (enclosing_area + eps)
            )

            box_loss = (1 - giou).mean()

        else:
            box_loss = predictions[..., 1:5].sum() * 0

        total_loss = obj_loss + self.box_weight * box_loss

        return total_loss, obj_loss, box_loss
