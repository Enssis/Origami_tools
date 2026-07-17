Discretisation
==============

.. currentmodule:: origami_tools.Utils

Discretisation is the process of transforming a continuous function, model, or equation into a discrete counterpart. This is often done to enable numerical analysis and computational simulations. The function :func:`numpy.linspace` is commonly used for discretisation, as it generates evenly spaced numbers over a specified interval.

In origami tools, two function are provided to help with discretisation that are based on :func:`numpy.linspace`:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   multi_point_linspace
   gravity_spaced

