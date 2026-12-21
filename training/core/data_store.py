from contextlib import contextmanager


class DataStore:
    """
        每次实验独立存储数据，按使用周期释放引用
        batch 保存当前批次，epoch 保存当前轮次，history 保留历史数据
        temporary 在指定事件的所有回调执行完后释放
    """

    def __init__(self):
        self.scopes = {
            "batch": {},
            "temporary": {},
            "epoch": {},
            "history": {}
        }
        self.events = {}

    def set(self, name, value, scope = "batch"):
        self.scopes[scope][name] = value

    def get(self, name, scope = "batch", default = None):
        return self.scopes[scope].get(name, default)

    def append(self, name, value, scope = "history", *, step = None, until = None):
        """
            指定 step 时按轮次索引，否则按写入顺序追加
            按事件读取时只记录本次新增数据的起点，不复制样本
        """
        data = self.scopes[scope]
        if step is None:
            records = data.setdefault(name, [])
            if until is not None:
                starts = self.events.setdefault(until, {})
                starts.setdefault((scope, name), len(records))
            records.append(value)
        else:
            data.setdefault(name, {})[step] = value

    def pending(self, name, scope, event):
        """
            只读取本次事件新增的记录，多个回调可以重复读取
        """
        start = self.events.get(event, {}).get((scope, name))
        if start is None:
            return []
        return self.scopes[scope][name][start:]

    def release(self, event):
        """
            同一事件的所有使用者结束后，再统一释放临时数据
        """
        for scope, name in self.events.pop(event, {}):
            if scope == "temporary":
                self.scopes[scope].pop(name)

    def clear(self, scope):
        self.scopes[scope].clear()
        if scope == "temporary":
            self.events.clear()

    @contextmanager
    def lifetime(self, scope):
        """
            正常结束或中途异常时都释放当前范围的数据
        """
        try:
            yield
        finally:
            self.clear(scope)
