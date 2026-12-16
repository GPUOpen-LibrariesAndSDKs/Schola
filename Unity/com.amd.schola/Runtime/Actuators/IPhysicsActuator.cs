// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Linq;
using UnityEngine;

namespace AMD.Schola
{
    /// <summary>Held commands applied before every physics tick, including action repeats.</summary>
    public interface IPhysicsActuator
    {
        /// <summary>Owned Rigidbody, available before InitActuator so ownership can be checked first.</summary>
        Rigidbody Body { get; }
        void ApplyPhysics(float deltaTime);
        void ClearPhysicsAction();
    }

    [Flags]
    public enum ActuatorAxes
    {
        X = 1,
        Y = 2,
        Z = 4,
    }

    internal static class ActuatorInput
    {
        public static int Count(ActuatorAxes axes)
        {
            if (axes == 0 || ((int)axes & ~7) != 0)
                throw new ArgumentException("Select at least one valid axis.");
            return ((axes & ActuatorAxes.X) != 0 ? 1 : 0)
                + ((axes & ActuatorAxes.Y) != 0 ? 1 : 0)
                + ((axes & ActuatorAxes.Z) != 0 ? 1 : 0);
        }

        public static BoxSpace Space(ActuatorAxes axes)
        {
            var space = new BoxSpace();
            for (var i = 0; i < Count(axes); i++)
                space.Dimensions.Add(new BoxSpaceDimension(-1, 1));
            return space;
        }

        public static Vector3 Read(Point point, ActuatorAxes axes)
        {
            var count = Count(axes);
            if (
                !(point is BoxPoint box)
                || box.Values == null
                || box.Values.Count != count
                || (box.Shape.Count != 0 && (box.Shape.Count != 1 || box.Shape[0] != count))
                || box.Values.Any(v => float.IsNaN(v) || float.IsInfinity(v) || Mathf.Abs(v) > 1)
            )
                throw new ArgumentException(
                    "Expected a finite, normalized Box action matching enabled axes."
                );
            return Expand(box.Values.ToArray(), axes);
        }

        public static Vector3 Expand(float[] values, ActuatorAxes axes)
        {
            var result = Vector3.zero;
            var index = 0;
            for (var axis = 0; axis < 3; axis++)
                if (((int)axes & (1 << axis)) != 0)
                    result[axis] = values[index++];
            return result;
        }

        public static void Validate(string key, float scale)
        {
            if (
                string.IsNullOrWhiteSpace(key)
                || float.IsNaN(scale)
                || float.IsInfinity(scale)
                || scale < 0
            )
                throw new ArgumentException(
                    "An action key and finite non-negative scale are required."
                );
        }
    }
}
