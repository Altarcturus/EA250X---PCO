from abc import ABC, abstractmethod
from collections.abc import Collection
from typing import Dict, Generic, Optional, TypeVar

T = TypeVar('T')


class DistanceMeasuringUnit(ABC, Generic[T]):
    """Abstract base class for distance measuring units.

    This class provides a framework for calculating distances between initial and current
    values of some metric. It uses a generic type T for the values.

    Attributes:
        _init_vals (T): The initial values calculated at initialization.
        _curr_vals (Optional[T]): The current values, cached after first calculation.
    """

    _init_vals: T
    _curr_vals: Optional[T]

    def __init__(self) -> None:
        self._init_vals = self._calculate()
        self._curr_vals = None

    @staticmethod
    def minkowski(vec1: Collection, vec2: Collection, p: int = 2) -> float:
        """Calculate the Minkowski distance between two collections.

        Args:
            vec1 (Collection): The first vector.
            vec2 (Collection): The second vector.
            p (int, optional): The order of the distance. Defaults to 2 (Euclidean).

        Returns:
            float: The calculated distance.
        """

        if p != 0:
            return ((sum(abs(x-y)**p for x, y in zip(vec1, vec2)))**(1/p))/len(vec1)
        else:
            return max(abs(x-y) for x, y in zip(vec1, vec2))

    @abstractmethod
    def _calculate(self) -> T:
        """Calculate the new value for the current state.

        Returns:
            T: The calculated value.
        """
        pass

    @property
    @abstractmethod
    def distance(self) -> Dict[str, float]:
        """Calculate the distance between initial and current values.

        Returns:
            Dict[str, float]: A dictionary with distance names as keys and values.
        """
        pass

    @property
    def magnitude(self) -> T:
        """Get the current magnitude value, updating if necessary.

        Returns:
            T: The current value.
        """
        if self._curr_vals is None:
            self._curr_vals = self._calculate()
        return self._curr_vals

    def reset_init(self) -> None:
        """Reset the initial values to the current state."""
        self._init_vals = self._calculate()

    def reset_cache(self) -> None:
        """Reset the cached current values."""
        self._curr_vals = None


DMU = DistanceMeasuringUnit
