def accuracy(predictions, targets):
    """返回当前批次分类正确的数量和样本总数。"""
    predicted = predictions.argmax(dim=1)
    correct = (predicted == targets).sum()
    return correct.item(), targets.size(0)
