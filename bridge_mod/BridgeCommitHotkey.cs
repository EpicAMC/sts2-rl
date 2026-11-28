// BridgeCommitHotkey.cs -- Space commits the agent's suggestion from the game window.
//
// The game handles Space in _UnhandledInput (peek / select). _Input runs first,
// so a ready in-combat suggestion takes the key before that peek. Outside
// combat the key is left for the game. A press before the suggestion is ready
// does not latch a commit.

using Godot;
using MegaCrit.Sts2.Core.Combat;

namespace STS2BridgeMod;

public partial class BridgeCommitHotkey : Node
{
    private bool _spaceWasDown;

    public override void _Ready()
    {
        ProcessMode = ProcessModeEnum.Always;
    }

    public override void _Process(double delta)
    {
        bool down = Input.IsPhysicalKeyPressed(Key.Space);
        if (down && !_spaceWasDown && AcceptsCommit())
        {
            BridgeActionGate.RequestCommit();
        }
        _spaceWasDown = down;
    }

    public override void _Input(InputEvent @event)
    {
        if (!TryTakeSpace(@event))
        {
            return;
        }
        GetViewport().SetInputAsHandled();
    }

    internal static bool TryTakeSpace(InputEvent @event)
    {
        if (@event is not InputEventKey key || key.Keycode != Key.Space)
        {
            return false;
        }
        if (!InCombat())
        {
            return false;
        }
        bool take = BridgeAutomation.Mode == BridgeAutomationMode.Manual
            || BridgeActionGate.Phase != BridgeActionPhase.Idle;
        if (!take)
        {
            return false;
        }
        if (key.Pressed && !key.Echo && AcceptsCommit())
        {
            BridgeActionGate.RequestCommit();
        }
        return true;
    }

    private static bool AcceptsCommit()
    {
        return InCombat()
            && BridgeAutomation.Mode == BridgeAutomationMode.Manual
            && BridgeActionGate.Phase == BridgeActionPhase.Ready;
    }

    private static bool InCombat()
    {
        return CombatManager.Instance.IsInProgress;
    }
}
