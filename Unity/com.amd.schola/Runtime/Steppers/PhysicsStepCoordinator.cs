// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace AMD.Schola
{
    /// <summary>Owns the dedicated training session's 3D physics clock. Dispose on the main thread.</summary>
    public sealed class PhysicsStepCoordinator : IDisposable
    {
        static PhysicsStepCoordinator s_Training;
        static readonly Dictionary<Rigidbody, object> s_Inference =
            new Dictionary<Rigidbody, object>();
        static readonly HashSet<object> s_InferenceOwners = new HashSet<object>();
        readonly IPhasedScholaEnvironment[] m_Environments;
        readonly SimulationMode m_PreviousMode;
        bool m_Disposed;

        public PhysicsStepCoordinator(IEnumerable<IPhasedScholaEnvironment> environments)
        {
            m_Environments = environments.ToArray();
            if (
                s_Training != null
                || s_InferenceOwners.Count != 0
                || Physics.simulationMode == SimulationMode.Script
            )
                throw new InvalidOperationException(
                    "Dedicated training requires exclusive 3D physics ownership. Stop other training/inference or external manual simulation first."
                );
            var bodies = new HashSet<Rigidbody>();
            foreach (var environment in m_Environments)
            {
                if (!environment.PhysicsScene.IsValid())
                    throw new ArgumentException("Environment physics scene is invalid.");
                foreach (var body in environment.PhysicsBodies)
                    if (
                        body == null
                        || !bodies.Add(body)
                        || body.gameObject.scene.GetPhysicsScene() != environment.PhysicsScene
                    )
                        throw new ArgumentException(
                            "Each Rigidbody must belong to exactly one registered environment in its own physics scene."
                        );
            }
            m_PreviousMode = Physics.simulationMode;
            Physics.simulationMode = SimulationMode.Script;
            s_Training = this;
        }

        public void Step(
            IReadOnlyCollection<IPhasedScholaEnvironment> active,
            float deltaTime,
            int substeps = 1
        )
        {
            if (m_Disposed)
                throw new ObjectDisposedException(nameof(PhysicsStepCoordinator));
            if (
                float.IsNaN(deltaTime)
                || float.IsInfinity(deltaTime)
                || deltaTime <= 0
                || deltaTime > 1
                || substeps < 1
                || substeps > 100
            )
                throw new ArgumentOutOfRangeException(
                    nameof(deltaTime),
                    "Use a fixed positive tick duration and 1–100 substeps."
                );
            if (active.Any(e => !m_Environments.Contains(e)))
                throw new ArgumentException("Unregistered physics environment.");
            var scenes = active.Select(e => e.PhysicsScene).Distinct().ToArray();
            for (var i = 0; i < substeps; i++)
            {
                foreach (var environment in active)
                    environment.ApplyPhysics(deltaTime);
                Physics.SyncTransforms();
                foreach (var scene in scenes)
                    scene.Simulate(deltaTime);
            }
        }

        public void Dispose()
        {
            if (m_Disposed)
                return;
            m_Disposed = true;
            try
            {
                var errors = new List<Exception>();
                foreach (var environment in m_Environments)
                    try
                    {
                        environment.ReleasePhysics();
                    }
                    catch (Exception error)
                    {
                        errors.Add(error);
                    }
                if (errors.Count != 0)
                    throw new AggregateException(
                        "Could not release every training environment.",
                        errors
                    );
            }
            finally
            {
                Physics.simulationMode = m_PreviousMode;
                if (s_Training == this)
                    s_Training = null;
            }
        }

        /// <summary>Prevent a body from being driven by two runners or by training and inference.</summary>
        public static IDisposable AcquireInference(IEnumerable<Rigidbody> bodies, object owner)
        {
            if (owner == null)
                throw new ArgumentNullException(nameof(owner));
            var snapshot = bodies.Where(b => b != null).Distinct().ToArray();
            if (
                s_Training != null
                || Physics.simulationMode == SimulationMode.Script
                || s_InferenceOwners.Contains(owner)
                || snapshot.Any(b => s_Inference.ContainsKey(b))
            )
                throw new InvalidOperationException(
                    "Physics inference conflicts with another physics owner."
                );
            foreach (var body in snapshot)
                s_Inference.Add(body, owner);
            s_InferenceOwners.Add(owner);
            return new InferenceLease(snapshot, owner);
        }

        sealed class InferenceLease : IDisposable
        {
            readonly Rigidbody[] m_Bodies;
            readonly object m_Owner;

            public InferenceLease(Rigidbody[] bodies, object owner)
            {
                m_Bodies = bodies;
                m_Owner = owner;
            }

            public void Dispose()
            {
                s_InferenceOwners.Remove(m_Owner);
                foreach (var body in m_Bodies)
                    if (
                        s_Inference.TryGetValue(body, out var owner)
                        && ReferenceEquals(owner, m_Owner)
                    )
                        s_Inference.Remove(body);
            }
        }
    }
}
