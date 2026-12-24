from app.recent import Recent


class Session:
    """What one user has open."""

    def __init__(self, user, favourites=[]):
        self.user = user
        self.favourites = favourites
        self.recent = Recent()

    def add_favourite(self, item):
        if item not in self.favourites:
            self.favourites.append(item)

    def view(self, item):
        self.recent.push(item)
        return f"{self.user} looks at {item}"
