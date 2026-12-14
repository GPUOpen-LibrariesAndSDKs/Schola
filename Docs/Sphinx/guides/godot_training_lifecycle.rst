Godot Training Lifecycle
========================

Use one training session to coordinate a fixed set of Godot environments.
The lifecycle handles definitions, resets, steps, and shutdown, so environment
scripts can describe the game without handling the network connection.

Session sequence
----------------

A session uses ``ScholaTrainingHost`` in this order:

#. ``initialize_session()`` discovers configured ``ScholaEnvironment`` nodes.
#. ``set_autoreset_mode()`` selects disabled, same-step, or next-step autoreset.
#. ``define()`` initializes each environment and returns the training definition.
#. ``reset()`` starts an episode in every environment.
#. ``step()`` advances the active environments.
#. ``close()`` releases the session. Leaving the scene tree also closes it.

Every Godot-facing call returns a dictionary with this shape::

    {
        "status": {
            "code": 0,
            "message": ""
        },
        "value": result_or_null
    }

Check ``status.code`` before reading ``value``. If a call fails, it does not
return a partial definition, reset state, or step result.

Environment identity and ordering
---------------------------------

The host finds environments in scene-tree order and assigns IDs starting at
zero. Each environment keeps its ID until the session closes. Do not add, free,
or remove environments during a session. If a configured node disappears, the
host closes the session; it never gives that ID to a different environment.

Dynamic agent membership
------------------------

Keep environment nodes separate in the scene tree. An environment inside another
environment, even through grouping nodes, produces an Inspector warning and is
rejected when training starts. A scene can contain several non-nested environments.

Declare every possible agent ID and its fixed spaces in the training definition.
By default, the initial descendants supply those definitions. For agents that
will spawn later, override ``ScholaEnvironment._get_possible_agents()`` and
return nodes that serve as definition templates. Only live descendants participate.

Reset finds the nodes again after the reset hook, so each episode can start with
a different subset or replacement instances. Before publishing the initial
population, reset also finds agents born during initial observation callbacks
and removes any that left during those callbacks.

Set an explicit ``agent_id`` for each possible agent so Godot node name collisions
cannot change its identity. New descendants receive an initial observation and
zero reward and act on the next step.

In dynamic environments, departing agents keep any observation, reward, and info
already collected that step. For an external cutoff, return ``truncated: true``
from ``_get_step_result()`` before the node leaves. Departures without a collected
result use the previous observation and zero reward and are marked terminated.
An agent whose action was skipped because it was absent still finishes if it is
reattached later in the step. In a fixed-population environment, freeing or
removing an agent causes a training error.

Once an agent is published, keep its resolved ID unchanged until reset. If it
changes between requests or before action dispatch, training closes the session
before applying an action addressed to the old ID. Retired IDs are ignored
until reset, and replacing a still-active node with another node using the same
ID closes the session.

Give each respawn that should act in the same episode a fresh declared ID, such
as ``player_spawn_2`` after ``player_spawn_1``. You can reuse IDs after reset.
Unused possible IDs do not keep an episode open: it completes when every
observed agent finishes.

Use a Python client supporting dynamic rosters, such as RLlib. Fixed-size SB3
vector interfaces still require a fixed population. Definitions are exchanged
once; arbitrary new IDs or changed spaces require a new training definition.

Temporary training pauses
-------------------------

Set ``ScholaAgent.training_paused`` to suspend training callbacks without
terminating the agent. Clear it to resume the same ID and node. The property does
not pause Godot processing or physics, and reset preserves it unless the game's
reset hook changes it.

Actions must match the last published roster. If a pause is requested after
an observation is published, Schola still runs its requested action and
collects the result. At the step boundary it omits the paused agent from the
response, so subsequent requests omit its actions. When the agent resumes,
Schola returns a fresh observation and the held reward and info. This completes
the action that ran before the pause. Initially paused agents enter with zero
reward after their first published observation.

Observed paused agents prevent episode completion. Empty action maps are valid
when every participant is paused.

Removal still terminates a paused agent and includes any held reward. Finished
IDs stay retired until reset, and replacing a paused node with a different node
using the same ID is invalid.
Use the updated Schola RLlib adapters, which distinguish ready agents from episode
participants. SB3's fixed-size interface does not support training pauses.

Episode completion
------------------

An environment reports ``terminated`` when an agent reaches a terminal state
and ``truncated`` when an external condition ends an otherwise unfinished
episode. The lifecycle becomes complete only after every agent is terminated or
truncated.

Set time limits in the environment. The host has an episode step counter for
coordination and diagnostics, but it does not impose a maximum length or change
completion flags. If your environment needs a limit, count its steps and return
``truncated`` when it reaches that limit.

Autoreset modes
---------------

``DISABLED``
    Completed environments retain their final state and are not stepped again
    until an explicit reset.

``SAME_STEP``
    The step result preserves the terminal state and also returns the new
    episode's initial observation separately.

``NEXT_STEP``
    The first call after completion resets the environment instead of consuming
    its action. The returned state contains the initial observation, zero reward,
    and cleared completion flags.

Automatic resets use default reset settings. Seed and option values supplied to
an explicit reset are not reused for later automatic resets.

Failure and shutdown behavior
-----------------------------

Schola validates the action roster for every active environment before stepping
or autoresetting any environment. A missing action for an active agent or an
action for a paused or finished agent closes the session before gameplay
callbacks run. A failure during execution also closes the session and discards
the partial result. Changes already made by gameplay callbacks remain in the
scene. Environment IDs stay fixed for the session. ``close()`` is idempotent and
is safe after normal work, partial startup, or a previous failure.

All scene-tree access and environment callbacks run on Godot's main thread.
Transport, gRPC scheduling, and graceful failure notification to Python belong
to the training connector rather than the lifecycle host.
