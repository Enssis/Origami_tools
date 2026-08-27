.. _KTAssembly:

Kresling Tower assembly
========================

.. currentmodule:: origami_tools.Origamis


The class :class:`KTAssembly` represent for now only a coaxial serial assembly of Kresling Towers :class:`KTower`. In the future, it will be extend to the creation of more complex assemblies combining serial and parallel assemblies.

The objective of this class is to analyse how these assemblies behaves.

Creation 
--------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly
   KTAssembly.load
   KTAssembly.from_dict
   KTAssembly.copy


Save or export 
--------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.as_dict
   KTAssembly.as_csv
   KTAssembly.save


Representations
----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.show_3D
   KTAssembly.create_volumes
   KTAssembly.polygons_from_pos


Configurations
----------------

**Control with rotation :** 

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.phis_config
   KTAssembly.phis_full_extended
   KTAssembly.phis_full_contracted
   KTAssembly.min_phi_stable
   KTAssembly.max_phi_stable

**Control with height :**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.heights_config
   KTAssembly.heights_full_extended
   KTAssembly.heights_full_contracted
   KTAssembly.min_height_stable
   KTAssembly.max_height_stable

Energy and derivatives
----------------------

**General**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.U
   KTAssembly.U_constrained_phi_h


**Height dependant**

These function depend on the height of each tower, and minimise the energy using the rotation of each tower minimising their energy.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.U_h
   KTAssembly.U_constrained_h
   KTAssembly.dU_dh
   KTAssembly.d2U_dh2


**Rotation dependant**

These function depend on the rotation of each tower, and minimise the energy using the height of each tower minimising their energy.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.U_phi
   KTAssembly.U_constrained_phi
   KTAssembly.dU_dphi
   KTAssembly.d2U_dphi2


Calculation of the movement of the assembly
-----------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.bifurcation_translation
   KTAssembly.movement_translation
   KTAssembly.movement_rotation
   KTAssembly.movement_rot_trans



Show the movement of the assembly
-----------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KTAssembly.graph_bifurcations
   KTAssembly.show_tower_movement