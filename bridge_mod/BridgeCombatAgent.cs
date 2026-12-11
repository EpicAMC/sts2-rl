// BridgeCombatAgent.cs -- which Python combat agent the mode window selected.
//
// The dropdown writes Agent. The server sends that id when a client connects
// and again when the value changes. The runner keeps its startup agent until
// it receives an id other than "default".

using System;
using System.Threading;

namespace STS2BridgeMod;

public static class BridgeCombatAgent
{
    public const string Default = "default";
    public const string Random = "random";
    public const string MinimumOverblock = "minimum_overblock";
    public const string MinimumUnderblock = "minimum_underblock";
    public const string Trained = "trained";

    private static string _agent = Default;

    public static string Agent
    {
        get => Volatile.Read(ref _agent);
        set
        {
            string next = string.IsNullOrWhiteSpace(value) ? Default : value;
            string previous = Interlocked.Exchange(ref _agent, next);
            if (!string.Equals(previous, next, StringComparison.Ordinal))
            {
                Publish();
            }
        }
    }

    public static void Publish()
    {
        BridgeServer.Instance.SendCombatAgent(Agent);
    }

    /// <summary>
    /// The list is still on the runner's startup agent. With no client, combat
    /// may play a random legal card. A named agent waits for the runner.
    /// </summary>
    public static bool UsesLocalFallback =>
        string.Equals(Agent, Default, StringComparison.Ordinal);
}
