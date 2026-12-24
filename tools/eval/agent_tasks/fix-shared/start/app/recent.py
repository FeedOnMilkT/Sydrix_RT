class Recent:
    """The last things somebody looked at, newest first."""

    limit = 5
    items = []

    def push(self, item):
        if item in self.items:
            self.items.remove(item)
        self.items.insert(0, item)
        del self.items[self.limit:]

    def latest(self, count=3):
        return self.items[:count]
