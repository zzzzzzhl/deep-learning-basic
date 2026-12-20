from core import TASKS


def create_task(config, model_manager):
    """
        根据 task.type 查找任务类，复用模型管理器中的模型
    """
    name = config["task"]["type"]
    task_class = TASKS.get(name)
    model = model_manager.get()
    task = task_class.from_config(config, model)
    task.model_name, = model_manager.models
    return task
