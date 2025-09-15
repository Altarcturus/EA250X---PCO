import numpy as np

# Have to decide between a class with static methods, and a module with simple functions


def add(x, y):
    return x + y


def percent(x, rate):
    return x * (1+rate/100)


def noise(x, dname, **params):
    distribution = getattr(np.random, dname)
    return x + distribution(**params)
