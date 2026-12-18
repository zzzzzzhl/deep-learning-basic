class BaseManager:
    """
        按名称管理运行时对象，保留注册顺序
    """

    def __init__(self, items = None):
        self.items = items if items is not None else {}

    def register(self, name, item):
        if name in self.items:
            raise KeyError(f"{name} 已经注册")
        self.items[name] = item
        return item

    def get(self, name):
        return self.items[name]

    def remove(self, name):
        return self.items.pop(name)

    def clear(self):
        self.items.clear()
