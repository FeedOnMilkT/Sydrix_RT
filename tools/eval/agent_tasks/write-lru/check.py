LRU = load("lru.py").LRU


def filled():
    c = LRU(2)
    c.put("a", 1)
    c.put("b", 2)
    return c


def drops_oldest():
    c = filled()
    c.put("c", 3)
    return "a" not in c and c.get("b") == 2 and c.get("c") == 3 and len(c) == 2


def get_is_use():
    c = filled()
    c.get("a")
    c.put("c", 3)
    return "a" in c and "b" not in c


def update_is_use():
    c = filled()
    c.put("a", 9)
    c.put("c", 3)
    return c.get("a") == 9 and "b" not in c and len(c) == 2


def look_is_no_use():
    c = filled()
    assert "a" in c
    c.put("c", 3)
    return "a" not in c


def keeps_none():
    c = LRU(1)
    c.put("a", None)
    return "a" in c and c.get("a", 5) is None and c.get("b", 5) == 5


def nothing():
    c = LRU(0)
    c.put("a", 1)
    return len(c) == 0 and "a" not in c


check("drops the oldest", drops_oldest)
check("get counts as use", get_is_use)
check("an update counts as use", update_is_use)
check("looking does not count as use", look_is_no_use)
check("None is a value", keeps_none)
check("capacity 0", nothing)
check("negative capacity", lambda: raises(ValueError, LRU, -1))
