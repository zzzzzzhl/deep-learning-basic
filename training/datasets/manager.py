from core import BaseManager


class DataManager(BaseManager):
    """
        按名称注册、获取和移除 DataLoader
    """

    @property
    def loaders(self):
        return self.items
