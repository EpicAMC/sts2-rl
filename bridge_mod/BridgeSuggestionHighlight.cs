// BridgeSuggestionHighlight.cs -- green glow on the cards a manual suggestion will use.
//
// The mode-window light and these glows share BridgeActionGate.Phase. While
// that phase is Ready, the suggested play or the suggested discard, exhaust,
// or pile pick glows green. Leaving Ready restores the card's own highlight.
//
// A playable card already outlines itself at shader width 0.075 (a flash peaks
// at 0.15). The suggestion keeps its own material copy and drives that width
// much higher, with a brighter green, so the pick stays obvious in a full hand.

using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Threading;
using Godot;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Runs;

namespace STS2BridgeMod;

public static class BridgeSuggestionHighlight
{
    public static readonly Color SuggestColor = new(0.05f, 1.25f, 0.08f, 1f);
    private static readonly Color SuggestPeakColor = new(0.28f, 1.85f, 0.16f, 1f);
    private static readonly StringName WidthParam = new("width");

    // NCardHighlight.AnimShow settles at 0.075 and AnimFlash peaks at 0.15.
    private const float WidthFloor = 0.20f;
    private const float WidthPeak = 0.38f;

    private static string? _actionJson;
    private static List<CardModel>? _candidates;
    private static readonly List<NCard> _lit = new();
    private static readonly Dictionary<NCardHighlight, ShaderMaterial> _originalMaterials = new();
    private static bool _loggedFailure;

    public static void Arm(string? actionJson)
    {
        Volatile.Write(ref _actionJson, actionJson);
    }

    public static void SetCandidates(IReadOnlyList<CardModel>? cards)
    {
        List<CardModel>? next = cards == null ? null : new List<CardModel>(cards);
        Volatile.Write(ref _candidates, next);
    }

    public static void Maintain()
    {
        try
        {
            DropFreedMaterials();
            bool show = BridgeActionGate.Phase == BridgeActionPhase.Ready
                && BridgeAutomation.Mode == BridgeAutomationMode.Manual;
            if (!show)
            {
                if (_lit.Count > 0)
                    Release();
                return;
            }

            List<NCard> wanted = new();
            foreach (CardModel model in ResolveModels())
            {
                NCard? node = FindNode(model);
                if (node == null)
                {
                    ManualCardSelection.Reveal(model);
                    node = FindNode(model);
                }
                if (node?.CardHighlight == null || !GodotObject.IsInstanceValid(node))
                    continue;
                if (!wanted.Contains(node))
                    wanted.Add(node);
            }

            for (int i = _lit.Count - 1; i >= 0; i--)
            {
                NCard node = _lit[i];
                if (!wanted.Contains(node) || !GodotObject.IsInstanceValid(node))
                {
                    Restore(node);
                    _lit.RemoveAt(i);
                }
            }

            float pulse = 0.5f + 0.5f * Mathf.Sin(Time.GetTicksMsec() * 0.011f);
            Color color = SuggestColor.Lerp(SuggestPeakColor, pulse);
            float width = Mathf.Lerp(WidthFloor, WidthPeak, pulse);
            foreach (NCard node in wanted)
            {
                Show(node.CardHighlight, color, width);
                if (!_lit.Contains(node))
                    _lit.Add(node);
            }
            _loggedFailure = false;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            if (!_loggedFailure)
            {
                _loggedFailure = true;
                Logger.Log($"[BridgeMode] Card highlight failed: {ex.Message}");
            }
        }
    }

    public static void Release()
    {
        foreach (NCard node in _lit)
            Restore(node);
        _lit.Clear();
        DropFreedMaterials();
    }

    private static void Show(NCardHighlight highlight, Color color, float width)
    {
        highlight.Modulate = color;
        if (!_originalMaterials.ContainsKey(highlight) && highlight.Material is ShaderMaterial source)
        {
            var local = (ShaderMaterial)source.Duplicate();
            _originalMaterials[highlight] = source;
            highlight.Material = local;
        }
        if (highlight.Material is ShaderMaterial shader)
            shader.SetShaderParameter(WidthParam, width);
    }

    private static void RestoreMaterial(NCardHighlight highlight)
    {
        if (!GodotObject.IsInstanceValid(highlight))
            return;
        if (!_originalMaterials.Remove(highlight, out ShaderMaterial? original))
            return;
        highlight.Material = original;
    }

    private static void DropFreedMaterials()
    {
        if (_originalMaterials.Count == 0)
            return;
        List<NCardHighlight>? dead = null;
        foreach (NCardHighlight highlight in _originalMaterials.Keys)
        {
            if (!GodotObject.IsInstanceValid(highlight))
                (dead ??= new List<NCardHighlight>()).Add(highlight);
        }
        if (dead == null)
            return;
        foreach (NCardHighlight highlight in dead)
            _originalMaterials.Remove(highlight);
    }

    private static IEnumerable<CardModel> ResolveModels()
    {
        List<CardModel>? candidates = Volatile.Read(ref _candidates);
        string? actionJson = Volatile.Read(ref _actionJson);
        if (candidates != null)
            return CardsForChoice(actionJson, candidates);
        return CardsForPlay(actionJson);
    }

    private static List<CardModel> CardsForChoice(string? actionJson, IReadOnlyList<CardModel> options)
    {
        var chosen = new List<CardModel>();
        if (!ManualCardSelection.TryReadChoice(actionJson, options.Count, out List<int> indexes, out _))
            return chosen;
        foreach (int index in indexes)
        {
            if ((uint)index >= (uint)options.Count)
                continue;
            CardModel card = options[index];
            if (!chosen.Contains(card))
                chosen.Add(card);
        }
        return chosen;
    }

    private static List<CardModel> CardsForPlay(string? actionJson)
    {
        var chosen = new List<CardModel>();
        if (string.IsNullOrEmpty(actionJson))
            return chosen;
        try
        {
            using JsonDocument doc = JsonDocument.Parse(actionJson);
            JsonElement root = doc.RootElement;
            string action = root.TryGetProperty("action", out JsonElement actionProp)
                ? actionProp.GetString() ?? ""
                : "";
            if (!action.Equals("play", StringComparison.OrdinalIgnoreCase))
                return chosen;
            if (!root.TryGetProperty("card_index", out JsonElement indexProp))
                return chosen;
            int cardIndex = indexProp.GetInt32();
            if (cardIndex < 0)
                return chosen;

            Player? player = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
            if (player == null)
                return chosen;
            IReadOnlyList<CardModel> hand = PileType.Hand.GetPile(player).Cards;
            if (cardIndex >= hand.Count)
                return chosen;
            chosen.Add(hand[cardIndex]);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Logger.Log($"[BridgeMode] Could not read the suggested play: {ex.Message}");
        }
        return chosen;
    }

    private static NCard? FindNode(CardModel model)
    {
        NCard? handCard = Hand()?.GetCard(model);
        if (handCard != null && GodotObject.IsInstanceValid(handCard))
            return handCard;

        if (Overlay() is not Node overlay)
            return null;
        foreach (NCardHolder holder in UiNodes.FindHolders(overlay))
        {
            if (holder.CardModel == model && holder.CardNode != null
                && GodotObject.IsInstanceValid(holder.CardNode))
                return holder.CardNode;
        }
        return null;
    }

    private static void Restore(NCard node)
    {
        if (!GodotObject.IsInstanceValid(node) || node.CardHighlight == null)
            return;
        RestoreMaterial(node.CardHighlight);
        node.CardHighlight.Modulate = NCardHighlight.playableColor;
        if (node.Model != null
            && Hand()?.GetCardHolder(node.Model) is NHandCardHolder holder
            && GodotObject.IsInstanceValid(holder))
        {
            holder.UpdateCard();
            return;
        }
        node.CardHighlight.AnimHide();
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
}
