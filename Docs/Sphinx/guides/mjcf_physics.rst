Simulating MuJoCo Models
========================

Importing a MuJoCo MJCF file (drag the ``.xml`` file into the Content Browser) creates a Blueprint actor that Unreal's physics engine, Chaos, can simulate. This page describes what each part of the MuJoCo model becomes in Unreal, how to drive its actuators, and where the result differs from MuJoCo.

.. contents:: Table of Contents
    :local:

Chaos is not MuJoCo. MuJoCo tracks joint positions directly, so its joints can't come apart. Chaos simulates every body on its own and pulls the bodies together with constraints. The importer aims for stable motion that respects the model's joints, limits, masses, and actuators, not for the same trajectories. A policy trained in MuJoCo will probably need retraining or tuning in Unreal.


Project Settings
----------------

Turn on ``Substepping`` in ``Edit`` → ``Project Settings`` → ``Physics``, with a ``Max Substep Delta Time`` of about 0.004 s (240 steps per second) and enough ``Max Substeps`` to cover a frame. Without it, Unreal takes one physics step per frame, and joints stretch and bounce. The importer warns when substepping is off.

The model falls with the level's gravity, not the gravity in the MJCF file. The importer warns when the two differ by more than 1%.


What the Model Becomes
----------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - MuJoCo
     - Unreal
   * - Body with joints
     - A ``MjcfBodyComponent`` that simulates physics, with the body's mass, center of mass, and inertia.
   * - Body without joints
     - Part of the nearest body above it that has joints: its collision shapes and mass are added to that body. Bodies that reach the world without a joint, and mocap bodies, don't move.
   * - Collision geom
     - A collision shape on its body. Boxes, spheres, and capsules map directly. Cylinders and ellipsoids become convex shapes with flat sides. Meshes collide as their convex hull, as in MuJoCo, with less detail where the mesh is finely modeled (see below). Planes become a large slab, on bodies that don't move.
   * - Geoms in groups 0 to 2
     - Drawn, as in MuJoCo's viewer, except rough collision copies. Models such as robosuite's put a collision copy of each part in a group of its own, under detailed visual geoms in another group, and hide that group in their viewers. A colliding geom isn't drawn when every geom in its group collides and geoms of another group already draw its part. Geoms placed directly in the world, such as floors, are always drawn.
   * - Mass
     - The body's ``<inertial>`` when it has one, and otherwise the mass of its geoms, as MuJoCo computes it.
   * - Hinge, slide, and ball joints
     - One ``MjcfJointComponent`` (a physics constraint) between the body and its parent, with the joint's ``range`` as its limits.
   * - Free joint
     - No constraint: the body moves freely.
   * - Joint ``stiffness``, ``springref``, and ``damping``
     - The constraint's position and velocity drives.
   * - Joint ``frictionloss``
     - A damper that holds the joint still and gives way at the friction force.
   * - ``<contact><exclude>``
     - The two bodies don't collide. A body never collides with its parent.
   * - ``motor``, ``position``, ``velocity``, and matching ``general`` actuators on joints
     - Entries of the actor's ``MjcfActuatorComponent``.

The importer logs a warning for everything it can't import, such as tendons, equality constraints, and actuators that don't act on a joint.


Driving Actuators
-----------------

The actor has one ``MjcfActuatorComponent``, called ``Actuators``. Its ``Set Control`` node takes an actuator's name and a value, which mean the same as in MuJoCo's ``ctrl``, and limits the value to the actuator's ``ctrlrange``. ``Get Actuator Names`` lists the actuators in the order of the MJCF file.

* A ``position`` actuator pulls its joint toward the control with a stiffness of ``kp``.
* A ``velocity`` actuator pulls its joint's speed toward the control with a damping of ``kv``.
* A ``motor`` pushes its joint with ``gear`` times the control, in N or N·m.

Until an actuator gets its first control, it holds its joint where the joint started, so that a robot doesn't collapse when the level starts. For a motor, this is a position controller of the component's own, whose firmness is the component's ``Hold Frequency``. It stops as soon as the motor gets a control, even one of 0.

Each ``MjcfJointComponent`` reports its joints with ``Get Joint Position`` and ``Get Joint Velocity``, in radians or meters with MuJoCo's zero and sign.


Known Differences from MuJoCo
-----------------------------

* **Joints can stretch.** Under large forces, the two sides of a joint come apart slightly and are pulled back together. Long chains feel springier than in MuJoCo.
* **Dry friction creeps.** A joint that ``frictionloss`` should hold still turns or slides very slowly instead, at up to 0.001 rad/s or m/s, and a little faster for very light parts.
* **No armature.** Joints with ``armature`` are easier to turn than in MuJoCo.
* **Hinge ranges end at ±180°.** A hinge whose range covers a full turn or more is not limited.
* **Several joints on one body** work when the hinges share a position and each joint axis is along or at right angles to the others. Other combinations are fixed to their parent, with an error that names the body. Two such joints that swing share one spring and damper, and all slide joints of a body share one range.
* **Collision filtering is simplified.** A geom collides with everything unless its ``contype`` and ``conaffinity`` are both 0. Models that use other values to choose what collides may have parts that touch in Unreal but not in MuJoCo.
* **Contact friction isn't imported.** Shapes use Unreal's default physical material.
* **Mesh hulls lose fine detail.** Chaos merges faces of a convex hull that are less than 0.8° apart, and finds contacts with only the first 32 corners of a face, which makes objects with a rounded edge or a round base rock, spin, and fall over. The importer builds each mesh's hull from faces at least 1.5° apart with at most 32 corners each. Flat faces stay where they are, and the hull is never smaller than the mesh's, so it can reach a fraction of a millimeter past a rounded part. The importer warns when that is more than 1 mm.
* **Light bodies report larger hit impulses.** Chaos gives no friction to a contact that carries very little weight, which at 240 steps per second is any body under about 25 g at rest. In every contact of a body under 1 kg, the importer's bodies have Chaos treat both bodies as heavier by the same factor. They move the same, and friction works, but the impulses in hit events for those contacts are larger by that factor: 1 kg divided by the lighter body's mass.
* **Actuator force limits** apply to a position or velocity actuator's force together with the joint's own spring and damper, which share a drive.
* **Very weak springs and dampers do nothing.** Chaos ignores a slide joint's damping below about 0.02 N·s/m and stiffness below about 6 N/m at 240 steps per second.
* **Gravity compensation follows the body with joints.** A body's ``gravcomp`` applies to it and to the bodies without joints that move with it; their own ``gravcomp`` is ignored.

The importer also changes three of Unreal's defaults on each moving body to stay close to MuJoCo: it removes Unreal's small default air resistance, turns off inertia conditioning (which makes a pendulum swing more slowly), and raises the solver's position iterations from 8 to 32 (which makes damping and friction on hinges accurate).


Testing
-------

``Schola.Mjcf.Physics`` in the Session Frontend simulates the models in ``Resources/Test/Mjcf/physics`` and checks them against what MuJoCo or the physics predicts: resting heights and masses, light and heavy boxes on slopes, a pendulum's period, joint limits, springs, friction, a chain, bodies with several hinges, and each actuator type.
The masses, centers of mass, and inertias they expect are MuJoCo's, in ``expected.json`` in the same folder, under each model's file name. After changing one of the models, update its entry there with what MuJoCo computes for it.

To try a model of your own, set the environment variable ``SCHOLA_MJCF_PHYSICS_MODEL`` to its file and run ``Schola.Mjcf.Physics.Model``. The test reports how many bodies, joints, and actuators the model has, what moves in five seconds without controls, and how far each actuator moves its joint.
