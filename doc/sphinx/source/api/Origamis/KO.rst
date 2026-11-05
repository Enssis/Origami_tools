.. _KOrigami:

Kresling Origami (KO)
===============

.. currentmodule:: origami_tools.Origamis



The class :class:`KOrigami` represents a Kresling Origami, which is a type of origami structure. The class provides methods to compute the geometry of the tower, as well as its energy and stiffness properties.

Parameters
----------
.. table:: Geometric parameters
  :width: 95%
  :widths: auto
  :align: center


  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |  Parameters  |                                        Definition                                        |    Definiton domains    |
  +==============+==========================================================================================+=========================+
  |      n       |                               Numbers of elementary models                               |   :math:`\mathbb{N}`    |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |      r       |            Radius of the base of the cylinder in which the tower is inscribed            | :math:`\mathbb{R^{+*}}` |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     l_0      |                           Length of valley fold on the pattern                           | :math:`\mathbb{R^{+*}}` |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     b_0      |                          Length of mountain fold on the pattern                          | :math:`\mathbb{R^{+*}}` |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |      m       | Ratio of the radii of the bases of the portion of the cone in which the TDK is inscribed |     :math:`]0;1]`       |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |      c       |                             Rotation direction of the tower                              |     :math:`{-1;1}`      |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     e_p      |                                   Thickness of a panel                                   | :math:`\mathbb{R^{+*}}` |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+


.. table:: Stiffness parameters
  :width: 95%
  :widths: auto
  :align: center

  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |  Parameters  |                                        Definition                                        |    Definiton domains    |
  +==============+==========================================================================================+=========================+
  |      k       |                         Stiffness of traction compression spring                         | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     k_f1     |       Linear component of spring stiffness associated with the buckling of a fold        | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     k_f3     |     Non linear component of spring stiffness associated with the buckling of a fold      | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     J_1      |                     Linear portion of the torsion spring's stiffness                     | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     J_2      |                   Non linear portion of the torsion spring's stiffness                   | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |     J_3      |                   Non linear portion of the torsion spring's stiffness                   | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |    J_crit    |            Stiffness resulting from the collision of panels at a small angle             | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |  theta_crit  |               The angle from which the collision between the panels appear               |    :math:`[0;2\pi]`     |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+
  |    k_crit    |           Compression spring stiffness modelling panel contact at low heights            | :math:`\mathbb{R^{+}}`  |
  +--------------+------------------------------------------------------------------------------------------+-------------------------+


Kresling tower creation
-----------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOrigami.from_h1_h2
   KOrigami.from_l0_b0
   KOrigami.from_dh_dphi
   KOrigami.fromh0_phi0
   KOrigami.random
   KOrigami.load
   KOrigami.from_dict
   KOrigami


Kresling Energy and kinematics
------------------------------
.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOrigami.U



Pattern creation
----------------

