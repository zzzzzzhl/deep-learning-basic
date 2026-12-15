"""
    计算库，所有的计算相关的内容可以在这里找到
"""

import torch

"""
—————————————————————————————————————————— yolo计算相关 ————————————————————————————————————————
"""

"""
—————————————————————————————————————————— yoloV1 ————————————————————————————————————————
"""

def xywh_to_xyxy(boxes):
    """
        坐标转换，yolov1中用到，将中心宽高转换为左上右下
        输入的最后一个维度是位置信息，xywh
        :的语法【开始位置:结束位置:步长】
    """
    xy = boxes[..., :2]
    wh = boxes[..., 2:]

    left_top = xy - wh / 2
    right_bottom = xy + wh / 2

    return torch.cat([left_top, right_bottom], dim = -1)

def grid_to_image(boxes):
    """
        将每一个中心坐标转换成整个图的位置坐标
        arange语法【开始值，结束值，步长】
        meshgrid生成多维坐标，内容都是行号列号
        stack语法按维度叠加，比如【0，0】，【1，1】按最后一个维度变成【【0，1】，【0，1】】 
        reshape语法保持元素数量和顺序不变变成对应的形状
    """
    S = boxes.size(1)

    index = torch.arange(S, device = boxes.device)
    grid_y, grid_x = torch.meshgrid(index, index, indexing = "ij")

    grid = torch.stack([grid_x, grid_y], dim = -1)
    grid = grid.reshape(1, S, S, 1, 2)

    xy = (boxes[..., :2] + grid) / S
    wh = boxes[..., 2:]

    return torch.cat([xy, wh], dim=-1)

def box_iou(box1, box2, eps = 1e-6):
    """
        IOU计算交际面积
        交际坐标找两个左上角靠右靠下的，右下角靠左靠上的
        clamp表示限制数值范围，prod表示连乘
    """
    left_top = torch.maximum(box1[..., :2], box2[..., :2])
    right_bottom = torch.minimum(box1[..., 2:], box2[..., 2:])

    wh = (right_bottom - left_top).clamp(min=0)
    intersection = wh[..., 0] * wh[..., 1]

    area1 = (box1[..., 2:] - box1[..., :2]).clamp(min=0).prod(dim=-1)
    area2 = (box2[..., 2:] - box2[..., :2]).clamp(min=0).prod(dim=-1)

    union = area1 + area2 - intersection

    return intersection / (union + eps)

def yolov1_encoder(targets, image_size, grid_size, num_classes):
    """将一个批次的原始检测标签编码为 YOLOv1 网格标签。"""

    N = len(targets)
    S = grid_size
    C = num_classes

    height, width = image_size
    device = targets[0]["boxes"].device

    encoded = torch.zeros((N, S, S, C + 5), device=device)

    # 遍历每张图片
    for i, target in enumerate(targets):
        boxes = target["boxes"]
        labels = target["labels"]

        # 遍历每个真实框
        for box, label in zip(boxes, labels):
            xmin, ymin, xmax, ymax = box

            # 计算归一化中心点和宽高
            x = (xmin + xmax) / 2 / width
            y = (ymin + ymax) / 2 / height
            w = (xmax - xmin) / width
            h = (ymax - ymin) / height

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

