// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Debug = UnityEngine.Debug;

namespace AMD.Schola.Training
{
    /// <summary>A script owned by Unity, including connected Unix wrapper descendants.</summary>
    public sealed class LaunchableScript
    {
        Process m_Process;
        volatile bool m_Killed;

        // Keep identities after an incomplete stop so the next stop can retry safely.
        readonly Dictionary<int, DateTime> m_UnixProcesses = new Dictionary<int, DateTime>();
        Action<Process> m_StartOutput = StartOutput;
        Action<int, int> m_SendSignal = SendSignal;
        Func<int, Process> m_GetProcessById = Process.GetProcessById;

        public LaunchableScript(string scriptUrl, string args)
        {
            ScriptUrl = scriptUrl;
            Args = args ?? "";
        }

        public string ScriptUrl { get; }
        public string Args { get; private set; }
        public string LastError { get; private set; }
        public bool IsRunning => m_Process != null && !m_Process.HasExited;
        public bool HasPendingCleanup => IsRunning || m_UnixProcesses.Count > 0;

        public void AppendArgs(string additionalArgs)
        {
            if (!string.IsNullOrEmpty(additionalArgs))
                Args = string.IsNullOrEmpty(Args) ? additionalArgs : Args + " " + additionalArgs;
        }

        /// <returns>False, with the reason logged, if startup or prior cleanup failed.</returns>
        public bool LaunchScript()
        {
            if (IsRunning)
            {
                Debug.LogWarning($"{nameof(LaunchableScript)}: Script already running.");
                return false;
            }
            KillScript(); // Dispose a completed instance, or retry an incomplete tree cleanup.
            if (HasPendingCleanup)
                return false;
            LastError = null;
            if (string.IsNullOrEmpty(ScriptUrl))
            {
                LastError = "No script or Python path set.";
                Debug.LogError($"{nameof(LaunchableScript)}: {LastError}");
                return false;
            }

            var startInfo = new ProcessStartInfo(ScriptUrl, Args)
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                WorkingDirectory = Directory.GetCurrentDirectory(),
            };
            startInfo.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            var process = new Process { StartInfo = startInfo, EnableRaisingEvents = true };
            process.OutputDataReceived += (_, e) => LogLine(e.Data);
            process.ErrorDataReceived += (_, e) => LogLine(e.Data);
            process.Exited += (_, __) => LogExit(process);
            m_Killed = false;
            m_Process = process;
            bool started = false;
            try
            {
                Debug.Log($"{nameof(LaunchableScript)}: Launching {ScriptUrl} {Args}");
                started = process.Start();
                if (!started)
                    throw new InvalidOperationException(
                        "The operating system did not start a process."
                    );
                // Ownership already exists if either asynchronous reader fails to initialize.
                m_StartOutput(process);
                return true;
            }
            catch (Exception error)
            {
                if (started)
                    KillScript();
                else
                {
                    process.Dispose();
                    m_Process = null;
                }
                LastError =
                    $"Could not launch {ScriptUrl}: {error.Message}"
                    + (
                        HasPendingCleanup
                            ? " Process cleanup is incomplete; stop again to retry."
                            : ""
                    );
                Debug.LogError($"{nameof(LaunchableScript)}: {LastError}");
                return false;
            }
        }

        static void StartOutput(Process process)
        {
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
        }

        public void KillScript()
        {
            if (m_Process == null && m_UnixProcesses.Count == 0)
                return;
            m_Killed = true;
            try
            {
                KillTree(m_Process);
                LastError = null;
            }
            catch (Exception error)
            {
                LastError = "Could not stop script: " + error.Message;
                Debug.LogWarning($"{nameof(LaunchableScript)}: {LastError}");
            }
            finally
            {
                if (m_Process != null && m_Process.HasExited && m_UnixProcesses.Count == 0)
                {
                    m_Process.Dispose();
                    m_Process = null;
                }
            }
        }

        void KillTree(Process process)
        {
            if (Environment.OSVersion.Platform == PlatformID.Win32NT)
            {
                if (process == null || process.HasExited)
                    return;
                using (
                    var taskkill = Process.Start(
                        new ProcessStartInfo("taskkill", $"/T /F /PID {process.Id}")
                        {
                            UseShellExecute = false,
                            CreateNoWindow = true,
                        }
                    )
                )
                {
                    if (taskkill == null || !taskkill.WaitForExit(5000) || taskkill.ExitCode != 0)
                        throw new IOException("Windows process-tree termination did not complete.");
                }
                if (!process.WaitForExit(1000))
                    throw new IOException("The launcher is still running.");
                return;
            }

            // Snapshot recursively before signalling any parent. pkill -P alone misses grandchildren.
            var order = new List<int>();
            if (process != null && !process.HasExited)
            {
                using (
                    var ps = Process.Start(
                        new ProcessStartInfo("/bin/ps", "-axo pid=,ppid=")
                        {
                            UseShellExecute = false,
                            RedirectStandardOutput = true,
                            CreateNoWindow = true,
                        }
                    )
                )
                {
                    if (ps == null)
                        throw new IOException("Could not inspect the owned process tree.");
                    var output = ps.StandardOutput.ReadToEndAsync();
                    if (!ps.WaitForExit(2000))
                    {
                        ps.Kill();
                        throw new IOException("Timed out inspecting the owned process tree.");
                    }
                    if (ps.ExitCode != 0 || !output.Wait(1000))
                        throw new IOException("Could not inspect the owned process tree.");
                    var children = new Dictionary<int, List<int>>();
                    foreach (var line in output.Result.Split('\n'))
                    {
                        var fields = line.Split(
                            (char[])null,
                            StringSplitOptions.RemoveEmptyEntries
                        );
                        if (
                            fields.Length != 2
                            || !int.TryParse(fields[0], out var pid)
                            || !int.TryParse(fields[1], out var parent)
                        )
                            continue;
                        if (!children.TryGetValue(parent, out var list))
                            children[parent] = list = new List<int>();
                        list.Add(pid);
                    }
                    CollectDescendants(process.Id, children, new HashSet<int>(), order);
                }
            }
            foreach (var pid in m_UnixProcesses.Keys)
                if (!order.Contains(pid))
                    order.Add(pid);
            var timer = Stopwatch.StartNew();
            foreach (var pid in order)
            {
                if (!IsOwnedProcessAlive(pid))
                {
                    m_UnixProcesses.Remove(pid);
                    continue;
                }
                m_SendSignal(pid, 15); // SIGTERM lets wrappers reap their children first.
                var deadline = Math.Min(1500, timer.ElapsedMilliseconds + 100);
                while (IsOwnedProcessAlive(pid) && timer.ElapsedMilliseconds < deadline)
                    Thread.Sleep(10);
                if (!IsOwnedProcessAlive(pid))
                    m_UnixProcesses.Remove(pid);
            }
            foreach (var pid in order)
                if (m_UnixProcesses.ContainsKey(pid) && IsOwnedProcessAlive(pid))
                    m_SendSignal(pid, 9); // SIGKILL only for the same surviving process identity.
            while (m_UnixProcesses.Count > 0 && timer.ElapsedMilliseconds < 2500)
            {
                foreach (var pid in new List<int>(m_UnixProcesses.Keys))
                    if (!IsOwnedProcessAlive(pid))
                        m_UnixProcesses.Remove(pid);
                if (m_UnixProcesses.Count > 0)
                    Thread.Sleep(10);
            }
            if (m_UnixProcesses.Count > 0)
                throw new IOException(
                    "Owned processes are still stopping; cleanup can be retried."
                );
        }

        void CollectDescendants(
            int pid,
            Dictionary<int, List<int>> children,
            HashSet<int> visited,
            List<int> order
        )
        {
            if (!visited.Add(pid))
                return;
            var alive = false;
            try
            {
                using (var process = m_GetProcessById(pid))
                    if (!process.HasExited)
                    {
                        if (!m_UnixProcesses.ContainsKey(pid))
                            m_UnixProcesses[pid] = process.StartTime.ToUniversalTime();
                        alive = true;
                    }
            }
            catch (Exception error)
                when (error is ArgumentException
                    || error is InvalidOperationException
                    || error is Win32Exception
                )
            {
                // The wrapper exited or cannot be queried; still visit its snapshot children.
            }
            if (children.TryGetValue(pid, out var descendants))
                foreach (var child in descendants)
                    CollectDescendants(child, children, visited, order);
            if (alive)
                order.Add(pid);
        }

        bool IsOwnedProcessAlive(int pid)
        {
            if (!m_UnixProcesses.TryGetValue(pid, out var started))
                return false;
            try
            {
                using (var process = m_GetProcessById(pid))
                    return !process.HasExited && process.StartTime.ToUniversalTime() == started;
            }
            catch (Exception error)
                when (error is ArgumentException
                    || error is InvalidOperationException
                    || error is Win32Exception
                )
            {
                return false;
            }
        }

        [DllImport("libc", EntryPoint = "kill", SetLastError = true)]
        static extern int UnixKill(int pid, int signal);

        static void SendSignal(int pid, int signal)
        {
            if (UnixKill(pid, signal) != 0 && Marshal.GetLastWin32Error() != 3) // ESRCH: exited meanwhile.
                throw new Win32Exception(Marshal.GetLastWin32Error());
        }

        static void LogLine(string line)
        {
            if (!string.IsNullOrEmpty(line))
                Debug.Log("[Schola script] " + line);
        }

        void LogExit(Process process)
        {
            if (m_Killed || process != m_Process)
                return;
            try
            {
                if (process.ExitCode != 0)
                    Debug.LogError(
                        $"{nameof(LaunchableScript)}: Script {ScriptUrl} exited with code {process.ExitCode}"
                    );
            }
            catch (InvalidOperationException) { } // A concurrent stop already disposed the process.
        }
    }
}
