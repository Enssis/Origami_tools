from .vector import Vec, Point, E2X, E2Y, E3X, E3Y, E3Z, O20, O30
from .shape import Shape
from .repere import Repere
import numpy as np
from dataclasses import dataclass, field
import matplotlib.pyplot as plt

@dataclass
class Space():
    """A class representing a space, which is a list of elements."""
    elements: list[Shape | Point] = field(default_factory=list)
    dimension: int = 3
    repere: Repere = field(default_factory=lambda: Repere.base(3))

    def __post_init__(self):
        """Check that all elements have the same dimension."""
        if self.repere.dimension != self.dimension:
            raise ValueError("Repere dimension must be equal to space dimension")
        
        for i, element in enumerate(self.elements):
            if element.dimension != self.dimension:
                if isinstance(element, Point):
                    self.elements[i] = element.in_3D()
                element.in_3D()
                # element.dimension = self.dimension

    def __str__(self) -> str:
        return f"Space with {len(self.elements)} elements in {self.dimension}D: {self.elements}\n"

    def show(self, repere : Repere | None = None):
        """Show the space."""
        ax = plt
        if self.dimension == 2:
            fig, ax = plt.subplots()
        else:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        for el in self.elements:
            if repere is not None:
                elt = el.transform(self.repere.transformation_mat(repere))
                if elt is not None:
                    el = elt
            el.show(ax, show = False)
        plt.axis('equal')
        plt.show()