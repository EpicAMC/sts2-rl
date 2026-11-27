// BridgeAutomation.cs -- which parts of a run the bridge is allowed to drive.
//
// The floating mode window writes Mode. RlAutoSlayer reads it and cancels the
// in-progress operation when the value changes.

using System;
using System.Threading;

namespace STS2BridgeMod;

public enum BridgeAutomationMode
{
    /// <summary>Suggest actions and wait. Space plays each one.</summary>
    Manual,

    /// <summary>Play fights only. The player embarks and chooses the map.</summary>
    CombatOnly,

    /// <summary>Play fights, rooms, and the map once a run is underway.</summary>
    PathingAndCombat,

    /// <summary>Start Silent at ascension 10, play the run, then restart.</summary>
    EmbarkPathingAndCombat,
}

public static class BridgeAutomation
{
    private static int _mode = (int)BridgeAutomationMode.Manual;

    public static event Action? ModeChanged;

    public static BridgeAutomationMode Mode
    {
        get => (BridgeAutomationMode)Volatile.Read(ref _mode);
        set
        {
            int next = (int)value;
            int previous = Interlocked.Exchange(ref _mode, next);
            if (previous != next)
            {
                ModeChanged?.Invoke();
            }
        }
    }
}
