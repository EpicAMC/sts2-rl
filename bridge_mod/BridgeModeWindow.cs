// BridgeModeWindow.cs -- small always-on-top window for the automation mode.
//
// A borderless native window (or an embedded one, if the game embeds
// subwindows) with a title bar the player can drag. The rest of the screen
// still belongs to the game.

using Godot;

namespace STS2BridgeMod;

public partial class BridgeModeWindow : Window
{
    private static readonly Color WindowColor = new(0.07f, 0.08f, 0.11f);
    private static readonly Color TitleColor = new(0.13f, 0.17f, 0.24f);
    private static readonly Color BorderColor = new(0.34f, 0.52f, 0.72f);
    private static readonly Color TextColor = new(0.91f, 0.94f, 0.97f);
    private static readonly Color HintColor = new(0.62f, 0.70f, 0.80f);
    private static readonly Color TitleTextColor = new(0.74f, 0.85f, 1f);
    private static readonly Color IdleBlinkColor = new(0.28f, 0.30f, 0.34f);
    private static readonly Color ReadyBlinkColor = new(0.30f, 0.86f, 0.42f);
    private static readonly Color ComputeDimColor = new(0.45f, 0.28f, 0.05f);
    private static readonly Color ComputeBrightColor = new(1f, 0.75f, 0.16f);

    private static readonly (string Label, string Id)[] CombatAgents =
    {
        ("Runner default", BridgeCombatAgent.Default),
        ("Random", BridgeCombatAgent.Random),
        ("Minimum overblock", BridgeCombatAgent.MinimumOverblock),
        ("Minimum underblock", BridgeCombatAgent.MinimumUnderblock),
        ("Trained model", BridgeCombatAgent.Trained),
    };

    private PanelContainer? _panel;
    private ButtonGroup? _modes;
    private Label? _hint;
    private Button? _agentToggle;
    private Label? _agentName;
    private Label? _agentMark;
    private VBoxContainer? _agentList;
    private Label? _agentHint;
    private ColorRect? _blinker;
    private bool _dragging;
    private bool _acceptInput;
    private Vector2I _dragMouseStart;
    private Vector2I _dragWindowStart;

    public override void _Ready()
    {
        Title = "STS2 Bridge";
        AlwaysOnTop = true;
        Borderless = true;
        Unresizable = true;
        Exclusive = false;
        Transient = false;
        PopupWindow = false;
        ProcessMode = ProcessModeEnum.Always;
        MinSize = new Vector2I(390, 220);
        Size = new Vector2I(420, 300);
        CloseRequested += () => Callable.From(Show).CallDeferred();

        BuildUi();
        Callable.From(PlaceNearGameWindow).CallDeferred();
    }

    public override void _Process(double delta)
    {
        UpdateBlinker();
        if (!_dragging)
        {
            return;
        }
        if (!Input.IsMouseButtonPressed(MouseButton.Left))
        {
            _dragging = false;
            return;
        }

        Vector2I mouse = DisplayServer.MouseGetPosition();
        Vector2I next = _dragWindowStart + (mouse - _dragMouseStart);
        if (next != Position)
        {
            Position = next;
        }
    }

    private void PlaceNearGameWindow()
    {
        AlwaysOnTop = true;
        if (IsEmbedded())
        {
            Position = new Vector2I(28, 28);
            Logger.Log("[BridgeMode] Mode window is embedded in the game view");
            return;
        }

        Vector2I origin = DisplayServer.WindowGetPosition((int)DisplayServer.MainWindowId);
        Position = origin + new Vector2I(28, 28);
        Logger.Log("[BridgeMode] Mode window is a native always-on-top window");
    }

    private void BuildUi()
    {
        var backdrop = new StyleBoxFlat();
        backdrop.BgColor = WindowColor;
        backdrop.BorderColor = BorderColor;
        backdrop.SetBorderWidthAll(1);
        backdrop.SetCornerRadiusAll(6);
        backdrop.ContentMarginLeft = 10;
        backdrop.ContentMarginTop = 8;
        backdrop.ContentMarginRight = 10;
        backdrop.ContentMarginBottom = 8;

        var titleStyle = new StyleBoxFlat();
        titleStyle.BgColor = TitleColor;
        titleStyle.SetCornerRadiusAll(4);
        titleStyle.ContentMarginLeft = 8;
        titleStyle.ContentMarginTop = 4;
        titleStyle.ContentMarginRight = 8;
        titleStyle.ContentMarginBottom = 4;

        _panel = new PanelContainer();
        _panel.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect);
        _panel.AddThemeStyleboxOverride("panel", backdrop);
        AddChild(_panel);
        PanelContainer panel = _panel;

        var box = new VBoxContainer();
        box.AddThemeConstantOverride("separation", 6);
        panel.AddChild(box);

        var titleBar = new PanelContainer();
        titleBar.AddThemeStyleboxOverride("panel", titleStyle);
        titleBar.MouseFilter = Control.MouseFilterEnum.Stop;
        titleBar.MouseDefaultCursorShape = Control.CursorShape.Move;
        titleBar.GuiInput += (@event) => OnTitleGuiInput(titleBar, @event);
        box.AddChild(titleBar);

        var titleRow = new HBoxContainer();
        titleBar.AddChild(titleRow);

        var title = new Label { Text = "STS2 Bridge" };
        title.MouseFilter = Control.MouseFilterEnum.Ignore;
        title.AddThemeColorOverride("font_color", TitleTextColor);
        title.AddThemeFontSizeOverride("font_size", 15);
        title.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        titleRow.AddChild(title);

        var drag = new Label { Text = "drag" };
        drag.MouseFilter = Control.MouseFilterEnum.Ignore;
        drag.AddThemeColorOverride("font_color", HintColor);
        drag.AddThemeFontSizeOverride("font_size", 12);
        drag.HorizontalAlignment = HorizontalAlignment.Right;
        titleRow.AddChild(drag);

        _modes = new ButtonGroup { AllowUnpress = false };
        AddManualChoice(box);
        AddChoice(box, "Auto combat only", BridgeAutomationMode.CombatOnly, pressed: false);
        AddChoice(box, "Auto pathing + auto combat", BridgeAutomationMode.PathingAndCombat, pressed: false);
        AddChoice(
            box,
            "Auto embark + pathing + combat",
            BridgeAutomationMode.EmbarkPathingAndCombat,
            pressed: false);

        _hint = new Label
        {
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            Text = HintFor(BridgeAutomation.Mode),
        };
        _hint.AddThemeColorOverride("font_color", HintColor);
        _hint.AddThemeFontSizeOverride("font_size", 12);
        box.AddChild(_hint);

        var spaceHint = new Label
        {
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            Text = "Space commits the next suggested action.",
        };
        spaceHint.AddThemeColorOverride("font_color", HintColor);
        spaceHint.AddThemeFontSizeOverride("font_size", 12);
        box.AddChild(spaceHint);
        AddCombatAgentPicker(box);
        FitToContents();
        Callable.From(() => _acceptInput = true).CallDeferred();
        Callable.From(FitToContents).CallDeferred();
    }

    private void FitToContents()
    {
        if (_panel == null)
        {
            return;
        }

        Vector2 contents = _panel.GetCombinedMinimumSize();
        if (contents.Y < 40)
        {
            return;
        }

        var next = new Vector2I(
            Mathf.Max(420, Mathf.CeilToInt(contents.X)),
            Mathf.CeilToInt(contents.Y));
        MinSize = next;
        Size = next;
    }

    private void AddCombatAgentPicker(VBoxContainer box)
    {
        var label = new Label { Text = "Combat agent" };
        label.AddThemeColorOverride("font_color", TitleTextColor);
        label.AddThemeFontSizeOverride("font_size", 13);
        box.AddChild(label);

        _agentToggle = new Button
        {
            Text = "",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 28),
            Alignment = HorizontalAlignment.Left,
        };
        StyleAgentToggle(_agentToggle);
        _agentToggle.Pressed += ToggleAgentList;
        box.AddChild(_agentToggle);

        var header = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        header.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect);
        header.OffsetLeft = 8;
        header.OffsetTop = 2;
        header.OffsetRight = -8;
        header.OffsetBottom = -2;
        _agentToggle.AddChild(header);

        _agentName = new Label
        {
            Text = CombatAgents[0].Label,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        _agentName.AddThemeColorOverride("font_color", TextColor);
        _agentName.AddThemeFontSizeOverride("font_size", 14);
        header.AddChild(_agentName);

        _agentMark = new Label
        {
            Text = "v",
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _agentMark.AddThemeColorOverride("font_color", HintColor);
        _agentMark.AddThemeFontSizeOverride("font_size", 14);
        header.AddChild(_agentMark);

        _agentList = new VBoxContainer { Visible = false };
        _agentList.AddThemeConstantOverride("separation", 2);
        var agents = new ButtonGroup { AllowUnpress = false };
        for (int i = 0; i < CombatAgents.Length; i++)
        {
            int index = i;
            var choice = new CheckBox
            {
                Text = CombatAgents[i].Label,
                ButtonGroup = agents,
                ButtonPressed = i == 0,
            };
            choice.AddThemeColorOverride("font_color", TextColor);
            choice.AddThemeColorOverride("font_hover_color", Colors.White);
            choice.AddThemeColorOverride("font_pressed_color", TitleTextColor);
            choice.AddThemeFontSizeOverride("font_size", 14);
            choice.Toggled += pressed =>
            {
                if (!_acceptInput || !pressed)
                {
                    return;
                }
                SelectCombatAgent(index);
            };
            _agentList.AddChild(choice);
        }
        box.AddChild(_agentList);

        _agentHint = new Label
        {
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            Text = AgentHint(BridgeCombatAgent.Default),
        };
        _agentHint.AddThemeColorOverride("font_color", HintColor);
        _agentHint.AddThemeFontSizeOverride("font_size", 12);
        box.AddChild(_agentHint);
    }

    private static void StyleAgentToggle(Button button)
    {
        var normal = new StyleBoxFlat();
        normal.BgColor = TitleColor;
        normal.SetCornerRadiusAll(4);
        normal.ContentMarginLeft = 8;
        normal.ContentMarginTop = 4;
        normal.ContentMarginRight = 8;
        normal.ContentMarginBottom = 4;
        var hover = new StyleBoxFlat();
        hover.BgColor = new Color(0.18f, 0.24f, 0.34f);
        hover.SetCornerRadiusAll(4);
        hover.ContentMarginLeft = 8;
        hover.ContentMarginTop = 4;
        hover.ContentMarginRight = 8;
        hover.ContentMarginBottom = 4;
        button.AddThemeStyleboxOverride("normal", normal);
        button.AddThemeStyleboxOverride("hover", hover);
        button.AddThemeStyleboxOverride("pressed", hover);
        button.AddThemeStyleboxOverride("focus", normal);
    }

    private void ToggleAgentList()
    {
        if (_agentList == null)
        {
            return;
        }

        _agentList.Visible = !_agentList.Visible;
        if (_agentMark != null)
        {
            _agentMark.Text = _agentList.Visible ? "^" : "v";
        }
        FitToContents();
    }

    private void SelectCombatAgent(int index)
    {
        if (index < 0 || index >= CombatAgents.Length)
        {
            return;
        }

        string id = CombatAgents[index].Id;
        BridgeCombatAgent.Agent = id;
        if (_agentName != null)
        {
            _agentName.Text = CombatAgents[index].Label;
        }
        if (_agentHint != null)
        {
            _agentHint.Text = AgentHint(id);
        }
        if (_agentList != null)
        {
            _agentList.Visible = false;
        }
        if (_agentMark != null)
        {
            _agentMark.Text = "v";
        }
        Logger.Log($"[BridgeMode] Combat agent {id}");
        FitToContents();
    }

    private static string AgentHint(string id)
    {
        return id switch
        {
            BridgeCombatAgent.Random =>
                "Uniform legal plays. A card menu takes the first required cards.",
            BridgeCombatAgent.MinimumOverblock =>
                "Blocks only while more than half of that block prevents damage, then attacks.",
            BridgeCombatAgent.MinimumUnderblock =>
                "Blocks while any of it prevents damage, then attacks.",
            BridgeCombatAgent.Trained =>
                "Uses the zip this runner was started with.",
            _ =>
                "Keeps the agent the runner started with.",
        };
    }

    private void AddManualChoice(VBoxContainer box)
    {
        var row = new HBoxContainer();
        row.AddThemeConstantOverride("separation", 8);
        CheckBox choice = CreateChoice("Manual only", BridgeAutomationMode.Manual, pressed: true);
        choice.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        row.AddChild(choice);

        var slot = new CenterContainer
        {
            CustomMinimumSize = new Vector2(16, 16),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        slot.SizeFlagsVertical = Control.SizeFlags.ShrinkCenter;
        _blinker = new ColorRect
        {
            CustomMinimumSize = new Vector2(12, 12),
            Color = IdleBlinkColor,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            TooltipText = "Amber blinks while the choice is computing. Green means it is ready, and the suggested cards glow green.",
        };
        slot.AddChild(_blinker);
        row.AddChild(slot);
        box.AddChild(row);
    }

    public override void _Input(InputEvent @event)
    {
        if (!BridgeCommitHotkey.TryTakeSpace(@event))
        {
            return;
        }
        SetInputAsHandled();
    }

    private void UpdateBlinker()
    {
        BridgeSuggestionHighlight.Maintain();
        if (_blinker == null)
        {
            return;
        }

        switch (BridgeActionGate.Phase)
        {
            case BridgeActionPhase.Ready:
                _blinker.Color = ReadyBlinkColor;
                break;
            case BridgeActionPhase.Computing:
                bool lit = (Time.GetTicksMsec() / 160) % 2 == 0;
                _blinker.Color = lit ? ComputeBrightColor : ComputeDimColor;
                break;
            default:
                _blinker.Color = IdleBlinkColor;
                break;
        }
    }

    private void AddChoice(VBoxContainer box, string text, BridgeAutomationMode mode, bool pressed)
    {
        box.AddChild(CreateChoice(text, mode, pressed));
    }

    private CheckBox CreateChoice(string text, BridgeAutomationMode mode, bool pressed)
    {
        var choice = new CheckBox
        {
            Text = text,
            ButtonGroup = _modes,
            ButtonPressed = pressed,
        };
        choice.AddThemeColorOverride("font_color", TextColor);
        choice.AddThemeColorOverride("font_hover_color", Colors.White);
        choice.AddThemeColorOverride("font_pressed_color", TitleTextColor);
        choice.AddThemeFontSizeOverride("font_size", 14);
        choice.Toggled += isPressed =>
        {
            if (!_acceptInput || !isPressed)
            {
                return;
            }
            BridgeAutomation.Mode = mode;
            if (_hint != null)
            {
                _hint.Text = HintFor(mode);
            }
            FitToContents();
            Logger.Log($"[BridgeMode] Selected {mode}");
        };
        return choice;
    }

    private void OnTitleGuiInput(Control titleBar, InputEvent @event)
    {
        if (@event is not InputEventMouseButton mouse || mouse.ButtonIndex != MouseButton.Left)
        {
            return;
        }

        if (mouse.Pressed)
        {
            _dragging = true;
            _dragMouseStart = DisplayServer.MouseGetPosition();
            _dragWindowStart = Position;
        }
        else
        {
            _dragging = false;
        }
        titleBar.AcceptEvent();
    }

    private static string HintFor(BridgeAutomationMode mode)
    {
        return mode switch
        {
            BridgeAutomationMode.Manual =>
                "Suggests each action and card choice. Space commits.",
            BridgeAutomationMode.CombatOnly =>
                "Plays fights only. You start the run and choose the path.",
            BridgeAutomationMode.PathingAndCombat =>
                "Plays fights, rooms, and the map. You start the run.",
            _ =>
                "Starts Silent at ascension 10, plays the run, then restarts.",
        };
    }
}
