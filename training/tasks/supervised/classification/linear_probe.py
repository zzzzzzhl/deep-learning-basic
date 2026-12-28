import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core import Config
from datasets import DataManager, get_classes
from engine import Experiment
from monitoring.hooks import Hook


"""
—————————————————————————————————————————— 逐层特征采集 ——————————————————————————————————————————
"""

@torch.no_grad()
def collect_features(task, loader, layers, device):
    """
        同一次前向提取所有层的 CLS，缓存形状为 [样本数, 层数, 特征维度]
        只保留分类标记，不缓存每张图的全部 Patch
    """
    outputs = {}
    modules = {}
    for name in layers:
        modules[task.get_model().get_submodule(name)] = name

    def capture(module, inputs, output):
        outputs[modules[module]] = output[:, 0, :].clone()

    size = len(loader.dataset)
    labels = torch.empty(size, dtype = torch.long, device = device)
    features = None
    correct = 0
    start = 0

    with task.session():
        task.register_hook("linear_probe", Hook(capture), layer = layers)
        for images, targets in loader:
            outputs.clear()
            predictions = task(images.to(device))
            batch = torch.stack([outputs[name] for name in layers], dim = 1)
            if features is None:
                features = batch.new_empty((size, *batch.shape[1:]))

            end = start + len(images)
            features[start:end] = batch
            labels[start:end] = targets.to(device)
            correct += (predictions.argmax(dim = 1) == labels[start:end]).sum()
            start = end

    return features, labels, correct.item() / size


"""
—————————————————————————————————————————— 线性探测 ——————————————————————————————————————————
"""

def train_probes(train, val, num_classes, epochs = 40, batch_size = 1024, lr = 0.003):
    """
        每层独立训练一个线性分类头，共用样本顺序和学习率
        标准化只使用训练集统计值，直接更新特征缓存以节省显存
    """
    train_x, train_y = train
    val_x, val_y = val
    size, depth, dim = train_x.shape
    device = train_x.device

    std, mean = torch.std_mean(train_x, dim = 0, correction = 0)
    std.clamp_min_(1e-6)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)

    heads = nn.ModuleList()
    for _ in range(depth):
        heads.append(nn.Linear(dim, num_classes))
    heads.to(device)

    optimizer = torch.optim.AdamW(heads.parameters(), lr = lr, weight_decay = 0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = epochs)

    for _ in range(epochs):
        indices = torch.randperm(size, device = device)
        for group in indices.split(batch_size):
            features = train_x.index_select(0, group)
            labels = train_y.index_select(0, group)
            optimizer.zero_grad(set_to_none = True)
            loss = 0
            for index, head in enumerate(heads):
                predictions = head(features[:, index])
                loss += F.cross_entropy(predictions, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # 使用同一轮的分类头，避免逐层挑选验证集表现最好的轮次
    results = []
    with torch.no_grad():
        last_correct = heads[-1](val_x[:, -1]).argmax(dim = 1) == val_y
        for index, head in enumerate(heads):
            train_pred = head(train_x[:, index]).argmax(dim = 1)
            val_pred = head(val_x[:, index]).argmax(dim = 1)
            correct = val_pred == val_y
            results.append({
                "train": (train_pred == train_y).float().mean().item(),
                "val": correct.float().mean().item(),
                # 和最后一层逐张比较，记录两层分别独自答对的数量
                "wins_vs_last": (correct & ~last_correct).sum().item(),
                "losses_vs_last": (~correct & last_correct).sum().item()
            })
    return results


"""
—————————————————————————————————————————— 探测结果 ——————————————————————————————————————————
"""

def save_results(report, directory):
    """
        保存各层准确率和原分类头的验证基线
    """
    from matplotlib.figure import Figure
    directory = Path(directory)
    directory.mkdir(parents = True, exist_ok = True)
    with (directory / "accuracy.json").open("w", encoding = "utf-8") as file:
        json.dump(report, file, indent = 2, ensure_ascii = False)

    layers = report["layers"]
    blocks = list(range(1, len(layers) + 1))
    figure = Figure(figsize = (10, 5), layout = "constrained")
    axis = figure.subplots()
    for split, label, color in (("train", "Training", "#64748b"), ("val", "Validation", "#007b73")):
        scores = [item[split] * 100 for item in layers.values()]
        axis.plot(blocks, scores, marker = "o", label = label, color = color)
        if split == "val":
            for block, score in zip(blocks, scores):
                axis.annotate(f"{score:.1f}", (block, score), xytext = (0, -15),
                              textcoords = "offset points", ha = "center", color = color)
    baseline = report["original_val"] * 100
    axis.axhline(baseline, color = "gray", linestyle = "--", label = f"Original head · {baseline:.2f}%")
    axis.set(title = "Linear probes on frozen CLS tokens", xlabel = "Transformer block",
             ylabel = "Top-1 accuracy (%)", xticks = blocks, ylim = (-5, 103))
    axis.grid(axis = "y", alpha = 0.2)
    axis.legend()
    figure.savefig(directory / "accuracy.png", dpi = 160)


def linear_probe(config_path, checkpoint = None, epochs = 40, seed = 42):
    """
        根据 ViT 实验配置恢复权重和数据划分，原模型只参与特征提取
    """
    experiment = Experiment(config_path)
    checkpoint = experiment.load_checkpoint(checkpoint)
    task = experiment.task
    task.eval()
    task.requires_grad_(False)
    torch.manual_seed(seed)

    data = experiment.config["data"]
    probe_data = Config.merge_config(data, {"train_transform": data["val_transform"]}, recursive = False)
    manager = DataManager.build(probe_data, "train")
    train_loader = manager.get("train")
    val_loader = manager.get("val")
    num_classes = len(get_classes(train_loader.dataset))

    layers = []
    for name, _ in task.get_model().backbone.blocks.named_children():
        layers.append(f"backbone.blocks.{name}")

    print("提取训练集特征", len(train_loader.dataset))
    train_x, train_y, train_acc = collect_features(task, train_loader, layers, experiment.device)
    print("提取验证集特征", len(val_loader.dataset))
    val_x, val_y, val_acc = collect_features(task, val_loader, layers, experiment.device)
    print("训练线性分类头", len(layers))
    results = train_probes((train_x, train_y), (val_x, val_y), num_classes, epochs)
    return {
        "checkpoint": str(checkpoint),
        "seed": seed,
        "epochs": epochs,
        "train_size": len(train_y),
        "val_size": len(val_y),
        "original_train": train_acc,
        "original_val": val_acc,
        "layers": dict(zip(layers, results, strict = True))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "冻结 ViT 并比较各层的线性分类能力")
    parser.add_argument("config", type = Path)
    parser.add_argument("--checkpoint", type = Path)
    parser.add_argument("--epochs", type = int, default = 40)
    parser.add_argument("--seed", type = int, default = 42)
    args = parser.parse_args()

    report = linear_probe(args.config, args.checkpoint, args.epochs, args.seed)
    output = args.config.parent / "outputs" / "linear_probe" / Path(report["checkpoint"]).stem
    save_results(report, output)
    print(json.dumps(report, indent = 2))
