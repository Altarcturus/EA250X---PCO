from abc import ABC, abstractmethod
from collections.abc import Collection
from typing import Dict, Generic, Optional, TypeVar

T = TypeVar('T')


class DistanceMeasuringUnit(ABC, Generic[T]):
    _init_vals: T
    _curr_vals: Optional[T]

    def __init__(self) -> None:
        self._init_vals = self._calculate()
        self._curr_vals = None

    @staticmethod
    def minkowski(vec1: Collection, vec2: Collection, p: int = 2) -> float:
        """
            Calculate the minkowski distance between two collections.

            Parameters
            ----------
            vec1, vec2: abc.Collection
                The two vectors to use
            p: int (default 2)
                The order of the distance, 2 is for Euclidian, 1 for Manhattan
        """

        if p != 0:
            return (sum(abs(x-y)**p for x, y in zip(vec1, vec2))/len(vec1))**(1/p)
        else:
            return max(abs(x-y) for x, y in zip(vec1, vec2))

    @abstractmethod
    def _calculate(self) -> T:
        """
            Calculate the new value for the current state.
        """
        pass

    @property
    @abstractmethod
    def distance(self) -> Dict[str, float]:
        """
            Calculate the distance between the initial values and the current ones

            Returns
            -------
            res: Dict[str, float]
                A dict with the various distances as keys and their values
        """
        pass

    @property
    def magnitude(self) -> T:
        """
            Update the current value if needed, and returns it.
        """
        if self._curr_vals is None:
            self._curr_vals = self._calculate()
        return self._curr_vals

    def reset_init(self) -> None:
        self._init_vals = self._calculate()

    def reset_cache(self) -> None:
        self._curr_vals = None


DMU = DistanceMeasuringUnit
