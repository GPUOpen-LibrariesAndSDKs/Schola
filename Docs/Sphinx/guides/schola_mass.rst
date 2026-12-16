Background inference with Unreal Mass
=====================================

ScholaMass batches observations from Mass entities using Unreal's
task concurrency limiter and the NNE ONNX Runtime CPU backend. Mass processors collect
observations and apply completed actions on later frames. Each inference job
has its own model context. Each Mass policy bucket admits one submission at
a time and checks entity bindings before applying results.

Installation
------------

Install Schola in your Unreal project's ``Plugins/Schola`` directory. Copy
the repository's ``Plugins/ScholaMass`` directory to ``Plugins/ScholaMass``
in your project so Unreal discovers them as sibling plugins.

Enable ``ScholaMass`` in your project and add it as a dependency to the game
modules that use it. ScholaMass enables the ``MassGameplay`` and
``NNERuntimeORT`` dependencies. Use a
model with one float input and one float output, each shaped
``[dynamic batch, fixed width]``. Configure ONNX Runtime's internal threads
in the host project's Engine settings under NNERuntimeORT.

Creating a policy
-----------------

Create a Data Asset of type ``ScholaMassPolicyAsset`` in the host project for
each reusable crowd policy. Set its model, decision rate, and expected number
of entities. For manual setup, pass the asset's ``Config`` to
``UScholaMassInferenceSubsystem::CreatePolicy`` on the game thread. A C++
caller can also construct an ``FScholaMassPolicyConfig`` directly for
manual integration. With the Mass trait below, the plugin creates the policy
when the game builds the entity template.

The model supplies the observation and action widths. Set
``ExpectedObservationSize`` and ``ExpectedActionSize`` to check what your
processors expect. The policy sizes the queue from the expected crowd and
decision rate. Use ``MaxPendingRows`` to override the row limit and
``MaxPendingBytes`` to override the 8 MiB tensor budget. The model's combined
observation and action width determines how many rows fit in that budget.
Policies with different ``MaxRowsPerFrame`` limits use separate buckets.
``DecisionHz`` supports 0.01 through 1,000 decisions per second.
``MaxActionAgeMs`` starts at the observation pass and covers gather, inference,
and delivery. Zero disables that deadline.

Using an existing Mass Entity Config
------------------------------------

1. Add a **Schola Mass Inference** trait to the entity config.
2. Select the policy asset and your C++ adapter class on the trait.
3. Spawn the config with the normal Mass spawner. ScholaMass adds the inference
   fragments and registers gather and apply with Mass. No tick call or manual
   processor setup is needed.

Implement ``UScholaMassAgentAdapter`` once for each observation and action
mapping. The following methods belong in one native subclass. The project's
other Mass traits supply the fragments it declares.

.. code-block:: cpp

   TConstArrayView<const UScriptStruct*> UMyAgentAdapter::GetRequiredFragments() const
   {
       static const UScriptStruct* const Fragments[] = { FMyAgentFragment::StaticStruct() };
       return Fragments;
   }

   void UMyAgentAdapter::Observe(FMassExecutionContext& Context, int32 Index, TArrayView<float> Row) const
   {
       WriteMyObservation(Context.GetFragmentView<FMyAgentFragment>()[Index], Row);
   }

   void UMyAgentAdapter::Act(FMassExecutionContext& Context, int32 Index, TConstArrayView<float> Row) const
   {
       ApplyMyAction(Context.GetMutableFragmentView<FMyAgentFragment>()[Index], Row);
   }

The adapter is shared and its callbacks run in Mass processing. Keep per-entity
state in fragments, fill the whole observation row and use Mass deferred
commands for structural changes. The declared fragments receive read/write
access in both passes. The adapter defaults can set a frame row budget and an
optional action-ready signal. Schedule processors that consume fresh
actions after ``ScholaInference.Apply``. You can set the trait's Mass execution
flags to select which network modes use inference.

Manual C++ integration
----------------------

Use this path for custom spawning or for chunk-level control of queries,
read/write access, and row processing. Use ``BatchCreateEntities`` with the
Mass entity manager for the policy's world. It adds the schedule, state, and bucket fragments and calls the
initializer before binding the entity. Use ``Policy.ReleaseSlot(Manager,
Entity)`` to invalidate a pending decision.

.. code-block:: cpp

   FString Error;
   const FScholaMassPolicy Policy = Subsystem->CreatePolicy(PolicyAsset->Config, Error);
   if (!Policy.IsValid())
   {
       UE_LOG(LogTemp, Error, TEXT("%s"), *Error);
       return;
   }

   const UScriptStruct* Fragments[] = { FMyAgentFragment::StaticStruct() };
   Policy.BatchCreateEntities(Manager, Fragments, 20000, Entities,
       [](const FMassEntityView& Entity, int32 Index) { /* Fill FMyAgentFragment. */ });

Blueprints can call ``CreatePolicy`` and ``GetPolicyStats`` on the subsystem.
Entity initialization and processor callbacks use C++.

Gathering observations and applying actions
-------------------------------------------

Derive a gather processor from ``UScholaMassGatherProcessor`` and implement
``WriteObservations``. Derive an apply processor from
``UScholaMassApplyProcessor`` and implement ``ApplyActions``. Declare the
fragment requirements in each processor. Both callbacks receive one row per
agent with the agent's index in the current Mass chunk.

.. code-block:: cpp

   void UMyGather::WriteObservations(FMassExecutionContext& Context, const FScholaMassObservationRows& Rows)
   {
       const auto Agents = Context.GetFragmentView<FMyAgentFragment>();
       for (const auto& Row : Rows)
       {
           WriteMyObservation(Agents[Row.EntityIndex], Row.Values);
       }
   }

Set frame-wide limits on the gather processor and keep per-policy limits on
the policy asset. The gather processor's ``GlobalMaxRowsPerFrame`` defaults to
16,384 when set to zero. An explicit higher value allows more rows per pass,
subject to the world binding count and each bucket's row and tensor budgets.
New buckets derive their phase spacing from Unreal's configured fixed time
step or fixed frame rate when available. Otherwise they use a 60 Hz reference.
Busy buckets skip observation gathering. A failed or expired request delays
the next sample with capped jittered backoff. Parallel gather uses Mass
chunk jobs with disjoint row ranges. Use the Mass deferred command buffer
for structural changes in callbacks.

Schedule movement and behavior processors after ``ScholaInference.Apply``.
Set the apply processor's ``ActionReadySignal`` to notify a Mass processor or
StateTree task after delivery.

State lifetime and recovery
---------------------------

The host project's policy asset and NNE model asset contain the durable
configuration. Each world owns its inference buckets through its Mass bridge.
Mass fragments hold scheduling and binding identifiers. The bridge holds the
latest action per bound entity, and the scheduler owns queued tensor buffers.
Each scheduler admits up to 4,096 outstanding requests, including requests being filled.
The tensor budget excludes task metadata, model memory and temporary gather buffers.
Each worker's NNE context owns its execution state.

Missing or non-finite observation rows are dropped and sampled again after
a short delay. Healthy rows can still run. A backend failure in any slice
discards the entire request. A fresh completed action can be applied while
a newer decision is running, and an older result cannot replace one already
delivered. Game logic owns the fallback when no fresh action is available.

Set startup budgets in Project Settings under Engine, Schola Inference.
``MaxWorldBindings`` and ``MaxWorldActionMiB`` default to 131,072 inference
bindings and 64 MiB of action payload per world. Each world supports up to
32 policy buckets. ``MaxProcessTensorMiB`` and ``MaxProcessWorkerContexts``
default to 256 MiB of request tensor capacity and 64 model contexts across
the process. Restart Unreal after changing these settings. Each policy
reserves its configured tensor budget and worker count, so the total must
fit within the process budgets. Unreal allocations and the model's internal
ORT memory can still exhaust the process.

World teardown invalidates policy handles and discards queued requests.
A replacement world creates policies and entities from configuration.
Pending requests and held actions are volatile. Active calls retain their
own buffers and reserved capacity until NNE returns. CPU ``RunSync`` has no
cancellation API. Recovery from a hung native call or fatal OOM with a live
game process requires a supervised inference process with an independent
memory limit.

Testing
-------

With ScholaMass enabled in a host project, run ``Schola.Mass`` and
``Schola.Inference.Background`` from the Unreal Editor's Automation tab.
