import torch
import torch.nn.functional as F

from core import LOSSES
from utils.ops import xywh_to_xyxy, grid_to_image, box_iou
"""
—————————————————————————————————————————— 损失库，所有的自定义损失都可以在这里找到 ————————————————————————————————————————
"""

"""
—————————————————————————————————————————— yolo相关 ————————————————————————————————————————
"""

@LOSSES.register("YOLOv1Loss")
def yolov1_loss(predictions, targets, lambda_coord = 5, lambda_noobj = 0.5):
    """
        yolov1损失
        predictions：模型预测结果
        targets：真实标签
        lambda_coord：坐标的损失权重
        lambda_noobj：无目标的权重
        yolov1是每个网格预测两个目标框，因此输出维度会比标签维度大5个维度，先拆分
        然后转换为统一坐标之后再预测
        unsqueeze语法在指定位置再添加一个维度
        expand_as语法扩充到相同维度，目标就一个扩充到多个预测框
    """
    N = predictions.size(0)
    S = predictions.size(1)
    C = targets.size(-1) - 5

    pred_classes = predictions[..., : C]
    pred_boxes = predictions[..., C:].reshape(N, S, S, -1, 5)

    pred_xywh = pred_boxes[..., :4]
    pred_conf = pred_boxes[..., 4]

    target_classes = targets[..., :C]
    target_xywh = targets[..., C:C + 4]
    target_obj = targets[..., C + 4]

    target_xywh = target_xywh.unsqueeze(-2)

    pred_image = grid_to_image(pred_xywh)
    target_image = grid_to_image(target_xywh)

    pred_corners = xywh_to_xyxy(pred_image)
    target_corners = xywh_to_xyxy(target_image)

    ious = box_iou(pred_corners, target_corners)
    best_index = ious.argmax(dim=-1)

    B = pred_boxes.size(-2)
    best_mask = F.one_hot(best_index, num_classes=B).bool()

    obj_mask = best_mask & target_obj.unsqueeze(-1).bool()

    noobj_mask = ~obj_mask

    expanded_target = target_xywh.expand_as(pred_xywh)

    pred_obj = pred_xywh[obj_mask]
    target_obj_box = expanded_target[obj_mask]

    xy_loss = F.mse_loss(
        pred_obj[..., :2],
        target_obj_box[..., :2],
        reduction="sum"
    )

    pred_wh = pred_obj[..., 2:]
    target_wh = target_obj_box[..., 2:]
    pred_wh = torch.sign(pred_wh) * torch.sqrt(torch.abs(pred_wh) + 1e-6)
    target_wh = torch.sqrt(target_wh)

    wh_loss = F.mse_loss(
        pred_wh,
        target_wh,
        reduction="sum"
    )

    coord_loss = lambda_coord * (xy_loss + wh_loss)
    obj_loss = F.mse_loss(
        pred_conf[obj_mask],
        ious.detach()[obj_mask],
        reduction="sum"
    )

    noobj_conf = pred_conf[noobj_mask]

    noobj_loss = F.mse_loss(
        noobj_conf,
        torch.zeros_like(noobj_conf),
        reduction="sum"
    )

    conf_loss = obj_loss + lambda_noobj * noobj_loss
    class_mask = target_obj.bool()

    class_loss = F.mse_loss(
        pred_classes[class_mask],
        target_classes[class_mask],
        reduction="sum"
    )
    total_loss = coord_loss + conf_loss + class_loss

    return {
        "loss": total_loss / N,
        "xy_loss": xy_loss.detach() / N,
        "wh_loss": wh_loss.detach() / N,
        "obj_loss": obj_loss.detach() / N,
        "noobj_loss": noobj_loss.detach() / N,
        "class_loss": class_loss.detach() / N
    }
