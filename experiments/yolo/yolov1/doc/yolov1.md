# You Only Look Once: Unified, Real-Time Object Detection

## 前言

YOLO 系列在目标检测领域广为人知。本文将简要解读该系列的[首篇论文](https://arxiv.org/abs/1506.02640)。

## 核心思想

以往的目标检测网络需要分多步完成检测。为了让网络只运行一次就能完成整个检测过程，作者设计了 YOLO。其核心思想是让网络同时输出检测框的位置、大小、置信度以及目标类别，并综合计算各项损失。不过，网络应该输出多少个检测框？这些框会不会重复？为了解决这些问题，作者将图像划分为多个图块（patch），让网络为每个图块输出固定数量的检测框，最后保留置信度高于给定阈值的检测框。

<p align="center">
  <img src="./yolo.png" alt="YOLOv1 7x7 grid: position, confidence, class" width="600" style="max-width: 100%; height: auto;">
</p>

## 模型结构

模型先通过输入层对输入进行编码，再通过最后一层将编码结果映射到所需的输出维度。总损失由五项损失加权求和得到。第一项衡量检测框中心点坐标的预测误差，其中坐标经过了归一化处理。第二项衡量检测框宽度和高度的预测误差。第三项衡量有目标时的置信度预测误差，第四项则使无目标时的置信度尽可能接近 0。最后一项是目标分类损失。


$$
\begin{aligned}
&\lambda_{\mathrm{coord}}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}_{ij}^{\mathrm{obj}}
\left[(x_i-\hat{x}_i)^2+(y_i-\hat{y}_i)^2\right]\\
&+\lambda_{\mathrm{coord}}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}_{ij}^{\mathrm{obj}}
\left[\left(\sqrt{w_i}-\sqrt{\hat{w}_i}\right)^2+\left(\sqrt{h_i}-\sqrt{\hat{h}_i}\right)^2\right]\\
&+\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}_{ij}^{\mathrm{obj}}
\left(C_i-\hat{C}_i\right)^2\\
&+\lambda_{\mathrm{noobj}}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}_{ij}^{\mathrm{noobj}}
\left(C_i-\hat{C}_i\right)^2\\
&+\sum_{i=0}^{S^2}\mathbb{1}_{i}^{\mathrm{obj}}\sum_{c\in\mathrm{classes}}
\left(p_i(c)-\hat{p}_i(c)\right)^2
\end{aligned}
$$

## 实验结果

这里复现了论文中的模型，看到单一物体的检测还是比较准的，采用imagenet的预训练权重。但是貌似从头训练的效果就比较一般了，在多任务检测的场景下，分数就不是很高了，这里分数是预测概率*置信度。基本阈值需要设置在0.15左右。注意一点在代码实现的时候要注意坐标的映射，不然框的坐标数值和模型预测的数值会有偏差。

<img src="./cats.png" alt="image-20261218221815343" style="width: 85%; height: auto;">



