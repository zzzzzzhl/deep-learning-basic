import torch

from utils.ops import normalize_boxes, xy_grid, xywh_to_xyxy, xyxy_to_xywh


"""
—————————————————————————————————————————— YOLOv1 网格坐标转换 ——————————————————————————————————————————
"""

def grid_to_image(boxes):
    """
        将网格内的相对中心点转换为整张图片的归一化坐标，宽高保持不变

        @param boxes 形状为 [N, S, S, B, 4]，最后一维为中心点和宽高
    """
    S = boxes.size(1)
    grid = xy_grid(S, S, device = boxes.device)
    grid = grid.reshape(1, S, S, 1, 2)

    xy = (boxes[..., :2] + grid) / S
    wh = boxes[..., 2:]
    return torch.cat([xy, wh], dim = -1)


"""
—————————————————————————————————————————— YOLOv1 标签编码与预测解码 ——————————————————————————————————————————
"""

def encode_targets(targets, image_size, grid_size, num_classes):
    """将一个批次的原始检测标签编码为 YOLOv1 网格标签。"""

    N = len(targets)
    S = grid_size
    C = num_classes

    device = targets[0]["boxes"].device

    encoded = torch.zeros((N, S, S, C + 5), device = device)

    # 遍历每张图片
    for i, target in enumerate(targets):
        # 计算归一化中心点和宽高
        boxes = xyxy_to_xywh(target["boxes"])
        boxes = normalize_boxes(boxes, image_size)

        # 遍历每个真实框
        for box, label in zip(boxes, target["labels"]):
            x, y, w, h = box

            # 计算目标所属网格
            col = int(x * S)
            row = int(y * S)

            # 每个网格只保留一个目标
            if encoded[i, row, col, C + 4] == 1:
                continue

            # 计算网格内的相对偏移量
            offset_x = x * S - col
            offset_y = y * S - row

            # 类别独热编码
            encoded[i, row, col, label] = 1

            # 边界框坐标
            encoded[i, row, col, C] = offset_x
            encoded[i, row, col, C + 1] = offset_y
            encoded[i, row, col, C + 2] = w
            encoded[i, row, col, C + 3] = h

            # 存在目标
            encoded[i, row, col, C + 4] = 1

    return encoded


def decode(predictions, num_classes):
    """
        将YOLOv1预测结果转换为边界框和类别得分
    """
    N = predictions.size(0)
    S = predictions.size(1)
    C = num_classes

    pred_classes = predictions[..., :C]
    pred_boxes = predictions[..., C:].reshape(N, S, S, -1, 5)

    pred_xywh = pred_boxes[..., :4]
    pred_conf = pred_boxes[..., 4:5]

    boxes = grid_to_image(pred_xywh)
    boxes = xywh_to_xyxy(boxes)

    scores = pred_classes.unsqueeze(-2) * pred_conf

    boxes = boxes.reshape(N, -1, 4)
    scores = scores.reshape(N, -1, C)

    return boxes, scores
