import time
from functools import wraps
from typing import Callable, TypeVar

# Dig this to help optimisation of loops


class RuntimeTracker:
    def __init__(self, func: Callable):
        self.func = func
        self.total_time = 0
        self.call_count = 0
        wraps(func)(self)

    def __call__(self, *args, **kwargs):
        start = time.perf_counter()
        result = self.func(*args, **kwargs)
        elapsed = time.perf_counter() - start

        self.total_time += elapsed
        self.call_count += 1

        print(f"{self.func.__name__} call {self.call_count} took {elapsed:.4f} seconds")
        print(
            f"Total time spent on {self.func.__name__}: {self.total_time:.4f} seconds")

        return result

    def __get__(self, instance, owner):
        """Support instance methods."""
        # Return a method bound to the instance
        return self.__class__(self.func.__get__(instance, owner))
