from contextlib import contextmanager


class RuntimeStore:
    """
        按作用域和名称存储运行时数据，由调用方决定何时清理
    """

    def __init__(self):
        self.scopes = {
            "batch": {},
            "temporary": {},
            "pending": {},
            "epoch": {},
            "history": {}
        }

    @contextmanager
    def isolate(self, scope, keep = ()):
        """
            临时隔离同一作用域的写入，退出时只带回指定记录
        """
        previous = self.scopes[scope]
        self.scopes[scope] = {}
        try:
            yield
            for name in keep:
                previous[name] = self.scopes[scope][name]
        finally:
            self.scopes[scope] = previous

    def set(self, name, value, scope = "batch"):
        self.scopes[scope][name] = value

    def get(self, name, scope = "batch", default = None):
        return self.scopes[scope].get(name, default)

    def append(self, name, value, scope = "history", *, step = None):
        """
            指定 step 时按轮次索引，否则按写入顺序追加
        """
        data = self.scopes[scope]
        if step is None:
            data.setdefault(name, []).append(value)
        else:
            data.setdefault(name, {})[step] = value

    def clear(self, scope, name = None):
        """
            清理指定名称的数据，省略名称时清空整个作用域
        """
        if name is None:
            self.scopes[scope].clear()
        else:
            self.scopes[scope].pop(name, None)
