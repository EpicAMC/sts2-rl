// BridgeActionGate.cs -- holds an agent suggestion until Space commits it.
//
// Manual mode waits for a Space key press. The other modes play the suggestion
// as soon as it arrives. A press before the suggestion is ready is ignored, so
// it does not commit that suggestion when it arrives. A key that merely reads
// as held does not count: that was committing every action immediately.

using System.Threading;
using System.Threading.Tasks;

namespace STS2BridgeMod;

public enum BridgeActionPhase
{
    Idle,
    Computing,
    Ready,
}

public static class BridgeActionGate
{
    private static int _phase = (int)BridgeActionPhase.Idle;
    private static int _commit;

    public static BridgeActionPhase Phase =>
        (BridgeActionPhase)Volatile.Read(ref _phase);

    public static void RequestCommit()
    {
        if (Phase != BridgeActionPhase.Ready)
        {
            return;
        }
        Interlocked.Exchange(ref _commit, 1);
    }

    public static void BeginCompute()
    {
        Volatile.Write(ref _phase, (int)BridgeActionPhase.Computing);
    }

    public static void SetIdle()
    {
        Volatile.Write(ref _phase, (int)BridgeActionPhase.Idle);
    }

    public static async Task<string?> HoldUntilCommitAsync(string? action, CancellationToken ct)
    {
        if (BridgeAutomation.Mode == BridgeAutomationMode.Manual)
            BridgeSuggestionHighlight.Arm(action);
        // Drop a Space press that arrived while this suggestion was still computing.
        Interlocked.Exchange(ref _commit, 0);
        Volatile.Write(ref _phase, (int)BridgeActionPhase.Ready);
        try
        {
            if (BridgeAutomation.Mode != BridgeAutomationMode.Manual)
            {
                Interlocked.Exchange(ref _commit, 0);
                return action;
            }

            Logger.Log("[BridgeMode] Suggestion ready. Waiting for Space.");
            RlAutoSlayer.CurrentWatchdog?.Reset("Waiting for Space");
            while (true)
            {
                ct.ThrowIfCancellationRequested();
                if (BridgeAutomation.Mode != BridgeAutomationMode.Manual)
                {
                    return action;
                }

                if (Interlocked.Exchange(ref _commit, 0) == 1)
                {
                    Logger.Log("[BridgeMode] Space committed the suggested action");
                    return action;
                }

                RlAutoSlayer.CurrentWatchdog?.Reset("Waiting for Space");
                await Task.Delay(20, ct).ConfigureAwait(false);
            }
        }
        finally
        {
            Volatile.Write(ref _phase, (int)BridgeActionPhase.Idle);
            BridgeSuggestionHighlight.Arm(null);
        }
    }
}
