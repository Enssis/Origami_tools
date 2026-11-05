Kresling Origami Quick Start
============================

Creation of Kresling Origamis
-----------------------------

Let's create some Kresling origamis using the :class:`KOrigami` class. The following code demonstrates how to create two Kresling origamis with different parameters:

.. code-block:: python

    from origami_tools.Origamis import KOrigami
    from origami_tools.Utils import deg2rad

    # Create two Kresling origamis with different parameters, using differnet methods
    ko1 = KOrigami.from_h0_phi0(1.25, deg2rad(45), 8, 1, name="ko1")
    ko2 = KOrigami.from_h1_h2(2.0, 3.0, 6, 4, name="ko2")
    ko3 = KOrigami.from_dh_dphi(1, deg2rad(30), 8, 2, name="ko3")
    ko4 = KOrigami.from_l0_b0(1, 0.8, 5, 1, name="ko4")

    ko1.show_3D()
    ko2.show_3D()
    ko3.show_3D()
    ko4.show_3D()

.. figure:: ../_static/quick_start/assembled_towers.png
    :alt: 3D representation of the Kresling origamis
    :align: center

    3D representation of the Kresling origamis created using different methods.