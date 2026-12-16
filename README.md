# ModelForge

**A Modular Platform for Deep Learning Development and Deployment**

## 项目介绍

ModelForge 是一个基于 PyTorch 构建的模块化深度学习框架，旨在通过统一的工程架构，简化深度学习模型的开发与训练流程。

框架以模块为基本构建单元，通过配置驱动的方式实现模型搭建、数据加载、训练、评估与可视化等功能的复用，减少重复的工程开发工作，让开发者专注于模型结构设计与算法创新。

项目的长期目标是实现从模型设计、训练、验证到部署的全流程自动化，并提供可视化操作界面。

## 核心设计

ModelForge 将工厂模式（Factory Pattern）与注册机制（Registry）结合，把组件的实现、选择和组装分开。注册表负责记录组件名称与实现的对应关系，构建器根据 YAML 配置中的 `type` 查找组件，并用配置参数创建实例。

<p align="center">
  <a href="docs/images/ModelForge.png"><img src="docs/images/ModelForge.png" alt="ModelForge 架构图：从 YAML 配置和组件注册到训练产物" width="85%"></a>
</p>

## 核心特性

- **模块化设计**：组合网络层、主干网络和任务头，复用已有模型结构。
- **配置驱动**：用 YAML 定义模型结构、数据处理流程和训练参数。
- **组件注册**：按名称加载自定义组件，也可直接引用注册表支持的 PyTorch 和 TorchVision 内置组件。
- **统一训练流程**：分类和检测任务共用训练与评估流程，分别实现损失计算和指标统计。
- **回调机制**：按需记录日志、保存权重、绘制损失曲线和查看中间层特征图。
