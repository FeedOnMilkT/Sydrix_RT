Service = load("app.service").Service


def two():
    s = Service()
    return s, s.login("ann"), s.login("bob")


def favourites():
    _, a, b = two()
    a.add_favourite("x")
    return b.favourites == [] and a.favourites == ["x"]


def recent():
    _, a, b = two()
    a.view("x")
    return list(b.recent.latest()) == [] and list(a.recent.latest()) == ["x"]


def later():
    s, a, _ = two()
    a.add_favourite("x")
    a.view("x")
    s.logout("ann")
    c = s.login("cat")
    return c.favourites == [] and list(c.recent.latest()) == []


def saved():
    s = Service()
    a = s.login("ann", ["x"])
    a.add_favourite("y")
    a.add_favourite("y")
    return s.login("ann") is a and s.logout("ann") == ["x", "y"]


def order():
    _, a, _ = two()
    for i in (1, 2, 3, 4, 5, 6, 3):
        a.view(i)
    return list(a.recent.latest(9)) == [3, 6, 5, 4, 2] and a.view(1) == "ann looks at 1"


check("favourites are one's own", favourites)
check("so is what one looked at", recent)
check("also after a logout", later)
check("saved favourites still work", saved)
check("order and limit are as before", order)
