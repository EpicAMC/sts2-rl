// BridgeCommitHotkey.cs -- Space commits the agent's suggestion from the game window.
//
// The game handles Space in _UnhandledInput (peek / select). _Input runs first,
// so a pending suggestion takes the key before that peek.

using Godot;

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
        bool watch = BridgeAutomation.Mode == BridgeAutomationMode.Manual
            || BridgeActionGate.Phase != BridgeActionPhase.Idle;
        bool down = Input.IsPhysicalKeyPressed(Key.Space);
        if (watch && down && !_spaceWasDown)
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
        bool take = BridgeAutomation.Mode == BridgeAutomationMode.Manual
            || BridgeActionGate.Phase != BridgeActionPhase.Idle;
        if (!take)
        {
            return false;
        }
        if (key.Pressed && !key.Echo)
        {
            BridgeActionGate.RequestCommit();
        }
        return true;
    }
}
