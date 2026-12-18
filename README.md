# Orbis

**A Modular PyTorch Framework for Building, Training, and Evaluating Models**

## 项目介绍

Orbis 是一个基于 PyTorch 构建的模块化深度学习框架，旨在通过统一的工程架构，简化深度学习模型的开发与训练流程。

框架以模块为基本构建单元，通过配置驱动的方式实现模型搭建、数据加载、训练、评估与可视化等功能的复用，减少重复的工程开发工作，让开发者专注于模型结构设计与算法创新。

项目的长期目标是实现从模型设计、训练、验证到部署的全流程自动化，并提供可视化操作界面。

<p align="center">
  <a href="docs/images/Orbis-Overview.png"><img src="docs/images/Orbis-Overview.png" alt="Orbis 架构总览，展示训练与评估流程，以及规划中的数据准备和模型部署模块" width="90%"></a>
</p>

## 核心思想以及框架设计

Orbis采用多层的结构设计，下层由上层管理，下层之间不进行通讯，需要的数据交互通过上层各个管理类进行协调。比如数据的所有访问想过内容一定是通过dataManger管理的。并将工厂模式（Factory Pattern）与注册机制（Registry）结合，把组件的实现、选择和组装分开。注册表负责记录组件名称与实现的对应关系，构建器根据 YAML 配置中的 `type` 查找组件，并用配置参数创建实例。

<p align="center">
  <a href="docs/images/Orbis.png"><img src="docs/images/Orbis.png" alt="Orbis 架构图：从 YAML 配置和组件注册到训练产物" width="85%"></a>
</p>
## 模块介绍

目前只实现了模型训练框架，因此这里只介绍这部分。

`Experiment` 是整个框架的入口，负责协调各个管理模块。`Config` 负责读取用户输入的配置并补充默认配置，其他模块统一从 `Config` 获取配置。

`ModelManager` 负责管理所有模型，`Task` 持有模型并组织一次完整的任务，`DataManager` 负责管理数据。`Runner` 负责执行完整的训练或评估流程。

可挂载的模块包括 `Callback` 和 `Hook`。`Hook` 挂载在模型模块上，`Callback` 用于训练各阶段的回调，由 `CallbackManager` 管理。`Runner` 持有 `CallbackManager`。
