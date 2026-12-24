import users
from users import fetch_user as get


def greet(user_id):
    return f"Hello, {get(user_id) or 'stranger'}!"


def greet_all():
    return [f"Hello, {users.fetch_user(i)}!" for i in users.prefetch_user_ids(10)]
