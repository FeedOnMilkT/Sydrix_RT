from app.session import Session


class Service:
    def __init__(self):
        self.sessions = {}

    def login(self, user, saved=None):
        """Opens a session, with the favourites saved last time if there are any."""
        if user not in self.sessions:
            self.sessions[user] = Session(user, saved) if saved else Session(user)
        return self.sessions[user]

    def logout(self, user):
        """Ends the session and returns the favourites to save."""
        return self.sessions.pop(user).favourites
