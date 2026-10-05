import numpy as np
from ..Utils._types import Number

def merge_close_points(points, tol=1e-6):
    result = []
    for p in points:
        if all((p - q).norm() > tol for q in result):
            result.append(p)
    return result

# application du theoreme d'Al-Kashi
def alkashi(ac, bc, c):
    """Calculate the length of the side opposite to angle c in a triangle with sides ac and bc."""
    return np.sqrt(ac**2 + bc**2 - 2 * ac * bc * np.cos(c))

# application du theoreme d'alkashi pour trouver l'angle
def alkashi_angle(ac : Number, bc : Number, ab : Number):
    """
    Calculate the angle opposite to side ab in a triangle with sides ac and bc.
    """
    return np.arccos((ac**2 + bc**2 - ab**2) / (2 * ac * bc))

# calcul d'aire d'un triangle a partir de ses 3 cotes
def area_triangle(a : Number, b : Number, c : Number):
    s = (a + b + c) / 2
    return np.sqrt(s * (s - a) * (s - b) * (s - c))



def skewm(v):
    """Create a skew-symmetric matrix from a vector."""
    if len(v) != 3:
        raise ValueError("Vector must have length 3")
    return np.array([[0, -v[2], v[1]],
                    [v[2], 0, -v[0]],
                    [-v[1], v[0], 0]], float)


from .vector import Vec, Point, E2X, E2Y, E3X, E3Y, E3Z, O20, O30
from .repere import Repere 
from .plane import Plane
from .line import Line, MultiLine
from .shape import Shape
from .surface import Surface, Polygon, Circle, HoledPolygon, RegularPolygon, Rectangle, Arc
from .volume import Volume   
from .space import Space

BASE_REPERE2D = Repere.base(2)
BASE_REPERE3D = Repere.base(3)

__all__ = [
    "merge_close_points",
    "alkashi",
    "alkashi_angle",
    "area_triangle",
    "skewm",
    "Vec",
    "Point",
    "Repere",
    "Plane",
    "Line",
    "MultiLine",
    "Shape",
    "Surface",
    "Polygon",
    "Circle",
    "Arc",
    "HoledPolygon",
    "RegularPolygon",
    "Rectangle",
    "Volume",
    "E2X",
    "E2Y",
    "E3X",
    "E3Y",
    "E3Z",
    "O20",
    "O30",
    "BASE_REPERE2D",
    "BASE_REPERE3D",
    "Space"
]