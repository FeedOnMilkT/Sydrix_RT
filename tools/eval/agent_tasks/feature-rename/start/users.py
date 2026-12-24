_USERS = {1: "ann", 2: "bob", 3: "cat"}


def fetch_user(user_id):
    """The name of a user, None if there is no such user."""
    return _USERS.get(user_id)


def prefetch_user_ids(limit):
    """Ids worth loading early."""
    return sorted(_USERS)[:limit]
