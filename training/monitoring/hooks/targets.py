from core import HOOK_TARGETS, builder


"""
—————————————————————————————————————————— 求导目标 ——————————————————————————————————————————

    目标函数接收本批次的预测结果和原始批次，返回保留计算图的标量
    @param requires 需要从任务中获取的额外方法或属性，例如检测任务的 decode
"""

@HOOK_TARGETS.register("classification_score")
def classification_score(predictions, batch):
    """每个样本取最高类别得分，求和后作为本批次的求导目标。"""
    return predictions.amax(dim = -1).sum()


@HOOK_TARGETS.register("detection_score", requires = ("decode",))
def detection_score(predictions, batch, decode):
    """每张图取过滤和非极大值抑制前的最高检测得分。"""
    _, scores = decode(predictions)
    return scores.flatten(1).amax(dim = 1).sum()


"""
—————————————————————————————————————————— 目标解析 ——————————————————————————————————————————
"""

def resolve_target(name, task):
    """优先使用同名注册函数，再按任务别名查找，未注册的名称交给损失字典。"""
    if name not in HOOK_TARGETS:
        name = task.hook_targets.get(name)
    if name is None:
        return None

    params = {}
    for field in HOOK_TARGETS.get_metadata(name).get("requires", ()):
        params[field] = getattr(task, field)
    return builder.build(name, HOOK_TARGETS, **params)
