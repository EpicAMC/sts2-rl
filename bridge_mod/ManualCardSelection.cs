// ManualCardSelection.cs -- Space-commit for combat card menus.
//
// Manual mode does not install a card selector, so discard, exhaust, pile,
// and choose-a-card prompts stay on the game's own screens. This drives those
// screens: ask the agent, glow the suggestion while the clicker is green, and
// apply it when Space commits.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;

namespace STS2BridgeMod;

public static class ManualCardSelection
{
    private static readonly TimeSpan AgentTimeout = TimeSpan.FromSeconds(30);
    private const int AfterPlayStableMs = 600;
    private const int AfterPlayDeadlineMs = 2000;

    public static bool IsOpen()
    {
        if (BridgeAutomation.Mode != BridgeAutomationMode.Manual)
            return false;
        return CurrentPrompt() != null;
    }

    /// <summary>
    /// Scroll a pile grid so a suggested card can glow while Space is pending.
    /// </summary>
    public static void Reveal(CardModel card)
    {
        if (CurrentPrompt() is not Node prompt
            || prompt is NPlayerHand
            || prompt is NChooseACardSelectionScreen)
        {
            return;
        }
        NCardGrid? grid = prompt.GetNodeOrNull<NCardGrid>("%CardGrid");
        if (grid == null || grid.GetCardHolder(card) != null)
            return;
        ScrollToward(grid, IndexOf(ReadCards(prompt), card));
    }

    public static bool TryReadChoice(
        string? json, int optionCount, out List<int> indexes, out bool skip)
    {
        indexes = new List<int>();
        skip = false;
        if (string.IsNullOrEmpty(json))
            return false;
        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            JsonElement root = doc.RootElement;
            string action = root.TryGetProperty("action", out JsonElement actionProp)
                ? actionProp.GetString() ?? ""
                : "";
            if (action == NonCombatBridgeProtocol.SkipAction)
            {
                skip = true;
                return true;
            }
            if (action != NonCombatBridgeProtocol.ChooseAction)
                return false;

            if (root.TryGetProperty("indexes", out JsonElement many)
                && many.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement elem in many.EnumerateArray())
                {
                    int index = elem.GetInt32();
                    if ((uint)index < (uint)optionCount && !indexes.Contains(index))
                        indexes.Add(index);
                }
                if (indexes.Count == 0)
                    skip = true;
                return true;
            }

            if (root.TryGetProperty("index", out JsonElement one))
            {
                int index = one.GetInt32();
                if ((uint)index >= (uint)optionCount)
                {
                    skip = true;
                    return true;
                }
                indexes.Add(index);
                return true;
            }

            skip = true;
            return true;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Logger.Log($"[ManualSelect] Could not read the card choice: {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// After a card or potion is played, wait for a selection menu that the
    /// card is about to open. Returns once play is stable and no menu is up,
    /// or after the menu has been committed.
    /// </summary>
    public static async Task WaitAfterPlayAsync(CancellationToken ct)
    {
        if (BridgeAutomation.Mode != BridgeAutomationMode.Manual)
            return;

        ulong deadline = Now() + AfterPlayDeadlineMs;
        ulong? stableSince = null;
        while (!ct.IsCancellationRequested && Now() < deadline)
        {
            RlAutoSlayer.CurrentWatchdog?.Reset("Waiting for a card menu");
            if (!CombatManager.Instance.IsInProgress)
                return;
            if (IsOpen())
            {
                await DrainAsync(ct, 0);
                return;
            }
            if (IsPlayPhase())
            {
                stableSince ??= Now();
                if (Now() - stableSince.Value >= (ulong)AfterPlayStableMs)
                    return;
            }
            else
            {
                stableSince = null;
            }
            await Task.Delay(40, ct);
        }

        if (IsOpen())
            await DrainAsync(ct, 0);
    }

    public static async Task DrainAsync(CancellationToken ct, int settleMs)
    {
        if (BridgeAutomation.Mode != BridgeAutomationMode.Manual)
            return;

        ulong quietSince = Now();
        while (!ct.IsCancellationRequested
            && BridgeAutomation.Mode == BridgeAutomationMode.Manual)
        {
            if (!IsOpen())
            {
                if (settleMs <= 0 || Now() - quietSince >= (ulong)settleMs)
                    return;
                await Task.Delay(40, ct);
                continue;
            }

            quietSince = Now();
            RlAutoSlayer.CurrentWatchdog?.Reset("Card selection");
            await DriveOnceAsync(ct);
            if (IsOpen())
                await Task.Delay(400, ct);
        }
    }

    private static async Task DriveOnceAsync(CancellationToken ct)
    {
        Node? prompt = CurrentPrompt();
        if (prompt == null)
            return;

        await WaitUntilReadyAsync(prompt, ct);
        if (!SamePrompt(prompt))
            return;

        List<CardModel> cards = ReadCards(prompt);
        ReadBounds(prompt, out int minSelect, out int maxSelect, out bool manualConfirm);
        if (cards.Count == 0 && minSelect > 0)
        {
            Logger.Log("[ManualSelect] Card menu has no cards yet");
            return;
        }

        Logger.Log(
            $"[ManualSelect] Card menu ready. Choose {minSelect}-{maxSelect} of {cards.Count}.");
        string stateJson = BuildState(cards, minSelect, maxSelect);
        BridgeSuggestionHighlight.SetCandidates(cards);
        try
        {
            string? response = await RequestChoiceAsync(
                stateJson, cards.Count, minSelect, maxSelect, ct);
            if (!SamePrompt(prompt))
                return;

            List<CardModel> chosen = Interpret(response, cards, minSelect, maxSelect);
            LogChoice(chosen);
            BridgeSuggestionHighlight.Release();
            await ApplyAsync(prompt, cards, chosen, manualConfirm, minSelect, maxSelect, ct);
        }
        finally
        {
            BridgeSuggestionHighlight.SetCandidates(null);
        }
    }

    private static async Task<string?> RequestChoiceAsync(
        string stateJson, int optionCount, int minSelect, int maxSelect, CancellationToken ct)
    {
        bool announced = false;
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            if (BridgeServer.Instance.IsClientConnected)
            {
                return await BridgeServer.Instance.SendStateAndWaitForActionAsync(
                    stateJson, AgentTimeout, ct);
            }

            if (BridgeCombatAgent.UsesLocalFallback)
            {
                Logger.Log("[ManualSelect] No agent connected");
                string fallback = ChoiceJson(FallbackIndexes(optionCount, minSelect, maxSelect));
                return await BridgeActionGate.HoldUntilCommitAsync(fallback, ct);
            }

            if (!announced)
            {
                Logger.Log(
                    $"[ManualSelect] {BridgeCombatAgent.Agent} needs the Python runner on 127.0.0.1:9002. Waiting.");
                announced = true;
            }
            RlAutoSlayer.CurrentWatchdog?.Reset("Waiting for the Python combat runner");
            await Task.Delay(500, ct);
        }
    }

    private static async Task ApplyAsync(
        Node prompt,
        IReadOnlyList<CardModel> options,
        IReadOnlyList<CardModel> chosen,
        bool manualConfirm,
        int minSelect,
        int maxSelect,
        CancellationToken ct)
    {
        if (prompt is NPlayerHand hand)
        {
            await ApplyHandAsync(hand, chosen, minSelect, ct);
            return;
        }
        if (prompt is NChooseACardSelectionScreen choose)
        {
            ApplyChoose(choose, chosen);
            return;
        }
        if (prompt is NCardGridSelectionScreen)
        {
            await ApplyGridAsync(
                prompt, options, chosen, manualConfirm, minSelect, maxSelect, ct);
        }
    }

    private static async Task ApplyHandAsync(
        NPlayerHand hand, IReadOnlyList<CardModel> chosen, int minSelect, CancellationToken ct)
    {
        var holders = new List<NHandCardHolder>();
        foreach (CardModel card in chosen)
        {
            NHandCardHolder? holder = hand.ActiveHolders.FirstOrDefault(
                candidate => candidate.CardNode?.Model == card);
            if (holder != null)
                holders.Add(holder);
        }

        foreach (NHandCardHolder holder in holders)
        {
            if (!hand.IsInCardSelection || !GodotObject.IsInstanceValid(holder))
                return;
            holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
            await Task.Delay(40, ct);
        }

        if (!hand.IsInCardSelection || holders.Count < minSelect)
            return;
        hand.GetNodeOrNull<NConfirmButton>("%SelectModeConfirmButton")?.ForceClick();
    }

    private static void ApplyChoose(NChooseACardSelectionScreen screen, IReadOnlyList<CardModel> chosen)
    {
        if (!GodotObject.IsInstanceValid(screen))
            return;
        if (chosen.Count == 0)
        {
            screen.GetNodeOrNull<NChoiceSelectionSkipButton>("SkipButton")?.ForceClick();
            return;
        }

        Control? row = screen.GetNodeOrNull<Control>("CardRow");
        if (row == null)
            return;
        foreach (NGridCardHolder holder in row.GetChildren().OfType<NGridCardHolder>())
        {
            if (holder.CardModel != chosen[0])
                continue;
            holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
            return;
        }
    }

    private static async Task ApplyGridAsync(
        Node screen,
        IReadOnlyList<CardModel> options,
        IReadOnlyList<CardModel> chosen,
        bool manualConfirm,
        int minSelect,
        int maxSelect,
        CancellationToken ct)
    {
        NCardGrid? grid = screen.GetNodeOrNull<NCardGrid>("%CardGrid");
        if (grid == null)
            return;

        int clicked = 0;
        foreach (CardModel card in chosen)
        {
            if (!SamePrompt(screen))
                return;
            NGridCardHolder? holder = await EnsureHolderAsync(grid, options, card, ct);
            if (holder == null)
            {
                Logger.Log($"[ManualSelect] Could not find {card.Id.Entry} on the card grid");
                continue;
            }
            grid.EmitSignal(NCardGrid.SignalName.HolderPressed, holder);
            clicked++;
            await Task.Delay(40, ct);
        }

        if (clicked < minSelect)
            return;
        bool needsConfirm = manualConfirm || chosen.Count < maxSelect;
        if (!needsConfirm || !SamePrompt(screen) || screen is not CanvasItem canvas || !canvas.IsVisibleInTree())
            return;
        screen.GetNodeOrNull<NConfirmButton>("%Confirm")?.ForceClick();
    }

    private static async Task<NGridCardHolder?> EnsureHolderAsync(
        NCardGrid grid, IReadOnlyList<CardModel> options, CardModel card, CancellationToken ct)
    {
        for (int attempt = 0; attempt < 8; attempt++)
        {
            NGridCardHolder? holder = grid.GetCardHolder(card);
            if (holder?.CardNode != null)
                return holder;
            ScrollToward(grid, IndexOf(options, card));
            await Task.Delay(50, ct);
        }
        return grid.GetCardHolder(card);
    }

    private static void ScrollToward(NCardGrid grid, int index)
    {
        if (index < 0)
            return;
        int columns = 5;
        if (ReadMember(grid, "Columns") is int readColumns && readColumns > 0)
            columns = readColumns;
        float rowHeight = NCard.defaultSize.Y * NCardHolder.smallScale.Y + 40f;
        grid.SetScrollPosition(-(index / columns) * rowHeight);
        Control? scroll = grid.GetNodeOrNull<Control>("%ScrollContainer");
        if (scroll != null)
            scroll.Position = new Vector2(scroll.Position.X, scroll.Position.Y + 3f);
    }

    private static async Task WaitUntilReadyAsync(Node prompt, CancellationToken ct)
    {
        int minimumMs = prompt switch
        {
            NChooseACardSelectionScreen => 500,
            NPlayerHand => 80,
            _ => 120,
        };
        ulong seen = Time.GetTicksMsec();
        while (!ct.IsCancellationRequested && GodotObject.IsInstanceValid(prompt))
        {
            ulong elapsed = Time.GetTicksMsec() - seen;
            bool aged = elapsed >= (ulong)minimumMs;
            if (aged && prompt.IsNodeReady() && (ReadCards(prompt).Count > 0 || elapsed >= 400))
                return;
            if (elapsed > 2000)
                return;
            await Task.Delay(40, ct);
        }
    }

    private static List<CardModel> ReadCards(Node prompt)
    {
        try
        {
            if (prompt is NPlayerHand hand)
            {
                return hand.ActiveHolders
                    .Select(holder => holder.CardNode?.Model)
                    .OfType<CardModel>()
                    .ToList();
            }
            if (prompt is NChooseACardSelectionScreen choose)
            {
                Control? row = choose.GetNodeOrNull<Control>("CardRow");
                if (row == null)
                    return new List<CardModel>();
                return row.GetChildren().OfType<NGridCardHolder>()
                    .Select(holder => holder.CardModel)
                    .OfType<CardModel>()
                    .ToList();
            }

            NCardGrid? grid = prompt.GetNodeOrNull<NCardGrid>("%CardGrid");
            if (grid == null)
                return new List<CardModel>();
            if (ReadMember(grid, "_cards") is IEnumerable<CardModel> listed)
                return listed.Where(card => card != null).ToList();
            return grid.CurrentlyDisplayedCards.ToList();
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Logger.Log($"[ManualSelect] Could not read the card menu: {ex.Message}");
            return new List<CardModel>();
        }
    }

    private static void ReadBounds(
        Node prompt, out int minSelect, out int maxSelect, out bool manualConfirm)
    {
        if (prompt is NChooseACardSelectionScreen choose)
        {
            NChoiceSelectionSkipButton? skip =
                choose.GetNodeOrNull<NChoiceSelectionSkipButton>("SkipButton");
            bool canSkip = skip != null && skip.Visible && skip.IsEnabled;
            minSelect = canSkip ? 0 : 1;
            maxSelect = 1;
            manualConfirm = false;
            return;
        }
        if (ReadMember(prompt, "_prefs") is CardSelectorPrefs prefs)
        {
            minSelect = prefs.MinSelect;
            maxSelect = Math.Max(prefs.MaxSelect, prefs.MinSelect);
            manualConfirm = prefs.RequireManualConfirmation;
            return;
        }
        minSelect = 1;
        maxSelect = 1;
        manualConfirm = true;
    }

    private static string BuildState(IReadOnlyList<CardModel> cards, int minSelect, int maxSelect)
    {
        var listed = new List<Dictionary<string, object>>();
        for (int i = 0; i < cards.Count; i++)
        {
            Dictionary<string, object> cardData = RlCombatHandler.SerializeCard(cards[i]);
            cardData["index"] = i;
            listed.Add(cardData);
        }
        return JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["type"] = NonCombatBridgeProtocol.CardSelectState,
            ["snapshot_version"] = RlCombatHandler.SnapshotVersion,
            ["cards"] = listed,
            ["min_select"] = minSelect,
            ["max_select"] = maxSelect,
        });
    }

    private static List<CardModel> Interpret(
        string? response, IReadOnlyList<CardModel> cards, int minSelect, int maxSelect)
    {
        if (TryReadChoice(response, cards.Count, out List<int> indexes, out bool skip)
            && indexes.Count >= minSelect
            && indexes.Count <= maxSelect
            && (indexes.Count > 0 || minSelect <= 0 || skip))
        {
            if (skip && indexes.Count == 0 && minSelect <= 0)
                return new List<CardModel>();
            if (!skip)
                return indexes.Select(index => cards[index]).ToList();
        }

        Logger.Log("[ManualSelect] Choice was empty or illegal. Using the first legal cards.");
        return FallbackIndexes(cards.Count, minSelect, maxSelect)
            .Select(index => cards[index])
            .ToList();
    }

    private static List<int> FallbackIndexes(int optionCount, int minSelect, int maxSelect)
    {
        var indexes = new List<int>();
        if (optionCount == 0 || maxSelect <= 0 || minSelect <= 0)
            return indexes;
        int count = Math.Min(minSelect, Math.Min(maxSelect, optionCount));
        for (int i = 0; i < count; i++)
            indexes.Add(i);
        return indexes;
    }

    private static string ChoiceJson(List<int> indexes)
    {
        if (indexes.Count == 0)
        {
            return JsonSerializer.Serialize(new Dictionary<string, object>
            {
                ["action"] = NonCombatBridgeProtocol.SkipAction,
            });
        }
        if (indexes.Count == 1)
        {
            return JsonSerializer.Serialize(new Dictionary<string, object>
            {
                ["action"] = NonCombatBridgeProtocol.ChooseAction,
                ["index"] = indexes[0],
            });
        }
        return JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["action"] = NonCombatBridgeProtocol.ChooseAction,
            ["indexes"] = indexes,
        });
    }

    private static void LogChoice(IReadOnlyList<CardModel> chosen)
    {
        if (chosen.Count == 0)
        {
            Logger.Log("[ManualSelect] Suggesting no cards");
            return;
        }
        string names = string.Join(", ", chosen.Select(card => card.Id.Entry));
        Logger.Log($"[ManualSelect] Suggesting {names}");
    }

    private static Node? CurrentPrompt()
    {
        try
        {
            if (Overlay() is Node overlay
                && GodotObject.IsInstanceValid(overlay)
                && overlay.IsInsideTree()
                && overlay is NCombatPileCardSelectScreen
                    or NSimpleCardSelectScreen
                    or NChooseACardSelectionScreen)
            {
                return overlay;
            }

            NPlayerHand? hand = Hand();
            if (hand != null && GodotObject.IsInstanceValid(hand) && hand.IsInCardSelection)
                return hand;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Logger.Log($"[ManualSelect] Could not inspect the card menu: {ex.Message}");
        }
        return null;
    }

    private static bool SamePrompt(Node prompt)
    {
        return GodotObject.IsInstanceValid(prompt) && ReferenceEquals(CurrentPrompt(), prompt);
    }

    private static ulong Now() => Time.GetTicksMsec();

    private static bool IsPlayPhase()
    {
        try
        {
            return RunManager.Instance.ActionQueueSynchronizer.CombatState
                == ActionSynchronizerCombatState.PlayPhase;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return false;
        }
    }

    private static NPlayerHand? Hand()
    {
        try
        {
            return NPlayerHand.Instance;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return null;
        }
    }

    private static Node? Overlay()
    {
        try
        {
            return NOverlayStack.Instance?.Peek() as Node;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return null;
        }
    }

    private static int IndexOf(IReadOnlyList<CardModel> cards, CardModel card)
    {
        for (int i = 0; i < cards.Count; i++)
        {
            if (cards[i] == card)
                return i;
        }
        return -1;
    }

    private static object? ReadMember(object target, string name)
    {
        for (Type? type = target.GetType(); type != null; type = type.BaseType)
        {
            FieldInfo? field = type.GetField(
                name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (field != null)
                return field.GetValue(target);
            PropertyInfo? property = type.GetProperty(
                name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (property != null)
                return property.GetValue(target);
        }
        return null;
    }
}
