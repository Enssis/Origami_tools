.. _KOSA:

Kresling Origami Serial Assembly (KOSA)
========================================

.. currentmodule:: origami_tools.Origamis


The class :class:`KOSA` represent for now only a coaxial serial assembly of Kresling Origamis :class:`KOrigami`. In the future, it will be extend to the creation of more complex assemblies combining serial and parallel assemblies.

The objective of this class is to analyse how these assemblies behaves.

Creation 
--------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA
   KOSA.load
   KOSA.from_dict
   KOSA.copy


Save or export 
--------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.as_dict
   KOSA.as_csv
   KOSA.save


Representations
----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.show_3D
   KOSA.create_volumes
   KOSA.polygons_from_pos


Configurations
----------------

**Control with rotation :** 

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.phis_config
   KOSA.phis_full_extended
   KOSA.phis_full_contracted
   KOSA.min_phi_stable
   KOSA.max_phi_stable

**Control with height :**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.heights_config
   KOSA.heights_full_extended
   KOSA.heights_full_contracted
   KOSA.min_height_stable
   KOSA.max_height_stable
   KOSA.max_height
   KOSA.min_height
   KOSA.pos_from_heights

Energy and derivatives
----------------------

**General**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.U
   KOSA.U_constrained_phi_h


**Height dependant**

These function depend on the height of each tower, and minimise the energy using the rotation of each tower minimising their energy.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.U_h
   KOSA.U_constrained_h
   KOSA.dU_dh
   KOSA.d2U_dh2


**Rotation dependant**

These function depend on the rotation of each tower, and minimise the energy using the height of each tower minimising their energy.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.U_phi
   KOSA.U_constrained_phi
   KOSA.dU_dphi
   KOSA.d2U_dphi2


Calculation of the movement of the assembly
-----------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.bifurcation_translation
   KOSA.movement_translation
   KOSA.movement_rotation
   KOSA.movement_rot_trans



Show the movement of the assembly
-----------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KOSA.graph_bifurcations
   KOSA.show_tower_movement