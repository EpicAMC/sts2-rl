// UiNodes.cs -- small tree walks used by the manual card highlight and menus.

using System.Collections.Generic;
using Godot;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;

namespace STS2BridgeMod;

internal static class UiNodes
{
    public static List<NCardHolder> FindHolders(Node root)
    {
        var found = new List<NCardHolder>();
        if (GodotObject.IsInstanceValid(root))
            Walk(root, found);
        return found;
    }

    private static void Walk(Node node, List<NCardHolder> found)
    {
        if (!GodotObject.IsInstanceValid(node))
            return;
        if (node is NCardHolder holder)
            found.Add(holder);
        foreach (Node child in node.GetChildren())
            Walk(child, found);
    }
}
