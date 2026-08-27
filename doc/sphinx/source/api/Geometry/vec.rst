Vectors and points
===================

.. currentmodule:: origami_tools.Geometry

Vectors and points are fundamental objects in geometry. In this module, we define the :class:`Vec` class, which represents a vector in 2D or 3D space. A vector is defined by its components along the x, y (and z) axes.

Points are represented by the :class:`Point` class, which is a subclass of :class:`Vec`. The main difference between a point and a vector is that a point can be represented by it's :ref:`homogeneous_coordinates`, which allows for easier transformations.

Creation of a vector or a point
-------------------------------

To create a vector or a point, you can just call the constructor with the x and y (and z) components:

.. admonition:: Example

   .. code-block:: python

      >>> from origami_tools.Geometry import Vec, Point

   A 2D vector can be created as follows:

   .. code-block:: python

      >>> v = Vec(1, 2)
      >>> print(v)
      Vec(1, 2)

   A 3D point can be created as follows:

   .. code-block:: python

      >>> p3d = Point(1, 2, 3)
      >>> print(p3d)
      Point(1, 2, 3)


You can also use the following methods:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Vec.from_list
   Vec.from_2points
   Vec.from_angle
   Point.from_homogeneous


.. admonition:: Example

   .. code-block:: python

      >>> from origami_tools.Geometry import Vec, Point

   You can create a vector from two points as follows:

   .. code-block:: python

      >>> p1 = Point(0, 0)
      >>> p2 = Point(1, 2)
      >>> v = Vec.from_2points(p1, p2)
      >>> print(v)
      Vec(1, 2)

   You can create a vector from a list of components as follows:

   .. code-block:: python

      >>> v = Vec.from_list([1, 2])
      >>> print(v)
      Vec(1, 2)

   You can create a vector from an angle and a magnitude as follows:

   .. code-block:: python

      >>> v = Vec.from_angle(45, 1, deg=True)
      >>> print(v)
      Vec(0.7071067811865476, 0.7071067811865475)

   You can create a point from homogeneous coordinates as follows:

   .. code-block:: python

      >>> p = Point.from_homogeneous([2, 4, 2])
      >>> print(p)
      Point(1.0, 2.0)

