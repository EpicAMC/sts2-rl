"""Powers added or reworked in the 0.111.1 client."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sts2_env.core.enums import (
    CardType,
    CombatSide,
    PowerId,
    PowerStackType,
    PowerType,
    ValueProp,
)
from sts2_env.core.creature import register_power_class
from sts2_env.powers.base import PowerInstance
from sts2_env.powers.turn_effects import TemporaryDexterityPower

if TYPE_CHECKING:
    from sts2_env.core.combat import CombatState
    from sts2_env.core.creature import Creature


class AmbergrisPower(PowerInstance):
    """The owner takes one extra turn, then this power decrements.

    C# AmbergrisPower: hidden counter. ShouldTakeExtraTurn when Amount > 0
    and the acting player is the owner. AfterTakingExtraTurn decrements.
    """

    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def __init__(self, amount: int = 1):
        super().__init__(PowerId.AMBERGRIS, amount)

    def should_take_extra_turn(self, owner: Creature, combat: CombatState) -> bool:
        return self.amount > 0

    def after_taking_extra_turn(self, owner: Creature, combat: CombatState) -> None:
        self.amount -= 1


class CacophonyPower(PowerInstance):
    """Every 33 cards drawn, deal Amount unpowered damage to a random enemy.

    The power amount is the damage. The card counter is separate and resets
    to 33 after each burst.
    """

    power_type = PowerType.BUFF
    stack_type = PowerStackType.SINGLE
    CARD_INTERVAL = 33

    def __init__(self, amount: int):
        super().__init__(PowerId.CACOPHONY, amount)
        self._cards_remaining = self.CARD_INTERVAL

    def on_card_drawn(
        self,
        owner: Creature,
        card: object,
        from_hand_draw: bool,
        combat: CombatState,
    ) -> None:
        self._cards_remaining -= 1
        if self._cards_remaining > 0:
            return
        self._cards_remaining = self.CARD_INTERVAL
        enemies = [enemy for enemy in combat.hittable_enemies if enemy.is_alive]
        if not enemies:
            return
        target = combat.combat_targets_rng.choice(enemies)
        combat.deal_damage(
            dealer=owner,
            target=target,
            amount=self.amount,
            props=ValueProp.UNPOWERED,
        )


class ConcoctPower(PowerInstance):
    """Powered attacks from the owner that deal unblocked damage apply Poison.

    Removed at the end of the side that is not the owner's.
    """

    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def __init__(self, amount: int):
        super().__init__(PowerId.CONCOCT, amount)

    def after_damage_given(
        self,
        owner: Creature,
        dealer: Creature | None,
        target: Creature,
        damage: int,
        props: ValueProp,
        combat: CombatState,
    ) -> None:
        if dealer is not owner or damage <= 0 or not props.is_powered_attack():
            return
        if target is None or not target.is_alive:
            return
        combat.apply_power_to(target, PowerId.POISON, self.amount, applier=owner)

    def after_turn_end(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side != owner.side:
            owner.powers.pop(self.power_id, None)


class FadePower(TemporaryDexterityPower):
    """Temporary dexterity from Fade. Expires at the end of the owner's side."""

    def __init__(self, amount: int):
        PowerInstance.__init__(self, PowerId.FADE, amount)


class HibernatePower(PowerInstance):
    """Marker that makes Frost orbs also block the owner's other allies.

    Decrements at the start of the owner's next player turn.
    """

    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def __init__(self, amount: int = 1):
        super().__init__(PowerId.HIBERNATE, amount)

    def after_player_turn_start(self, owner: Creature, combat: CombatState) -> None:
        self.amount -= 1
        if self.amount <= 0:
            owner.powers.pop(self.power_id, None)


class HyperbeamFocusDownPower(PowerInstance):
    """Temporary negative Focus. Restored at the end of the owner's side.

    The stored amount is positive. Applying the power applies -amount Focus.
    """

    power_type = PowerType.DEBUFF
    stack_type = PowerStackType.COUNTER
    is_temporary = True

    def __init__(self, amount: int):
        super().__init__(PowerId.HYPERBEAM_FOCUS_DOWN, amount)

    def after_power_amount_changed(
        self,
        owner: Creature,
        target: Creature,
        power_id: PowerId,
        amount: int,
        applier: Creature | None,
        source: object | None,
        combat: CombatState,
    ) -> None:
        if owner is target and power_id == self.power_id and amount != 0 and not self.consume_ignore_next_instance():
            owner.apply_power(PowerId.FOCUS, -amount, applier=applier, source=source)

    def after_turn_end(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side != owner.side or self.amount == 0:
            return
        owner.apply_power(PowerId.FOCUS, self.amount, applier=owner)
        self.amount = 0
        owner.powers.pop(self.power_id, None)


class ImitationLearningPower(PowerInstance):
    """When the targeted ally plays a Power, autoplay a clone of it.

    Applied to the card's owner. ``target_player`` is the ally. A second
    copy aimed at the same ally adds to the amount instead.
    """

    power_type = PowerType.BUFF
    stack_type = PowerStackType.SINGLE

    def __init__(self, amount: int):
        super().__init__(PowerId.IMITATION_LEARNING, amount)
        self.target_player: Creature | None = None

    def after_card_played(self, owner: Creature, card: object, combat: CombatState) -> None:
        target = self.target_player
        if target is None or self.amount <= 0:
            return
        if getattr(card, "owner", None) is not target:
            return
        if getattr(card, "card_type", None) != CardType.POWER:
            return
        starts = getattr(combat, "_card_play_starts_this_turn", ())
        if not starts or starts[-1].card is not card or not starts[-1].is_first_in_series:
            return
        from sts2_env.cards.base import new_card_instance_id

        clone = card.clone(new_card_instance_id())
        clone.owner = owner
        clone.combat_vars["_is_clone"] = 1
        self.amount -= 1
        if self.amount <= 0:
            owner.powers.pop(self.power_id, None)
        combat.auto_play_card(clone)


class OneForAllPower(PowerInstance):
    """0-cost powered attacks from the owner gain Amount damage.

    X-cost attacks are excluded. The card is the active card source.
    """

    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def __init__(self, amount: int):
        super().__init__(PowerId.ONE_FOR_ALL, amount)

    def modify_damage_additive(
        self, owner: Creature, dealer: Creature | None, target: Creature, props: ValueProp
    ) -> int:
        if not props.is_powered_attack():
            return 0
        combat = getattr(owner, "combat_state", None)
        card = getattr(combat, "active_card_source", None) if combat is not None else None
        if card is None or getattr(card, "owner", None) is not owner:
            return 0
        if getattr(card, "has_energy_cost_x", False):
            return 0
        cost = getattr(card, "cost", None)
        if cost is None or cost != 0:
            return 0
        return self.amount


class SoulboundPower(PowerInstance):
    """Souls created by the applier also add Amount Souls to this owner's draw."""

    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def __init__(self, amount: int = 1):
        super().__init__(PowerId.SOULBOUND, amount)

    def after_card_generated_for_combat(
        self,
        owner: Creature,
        card: object,
        added_by_player: bool,
        combat: CombatState,
    ) -> None:
        if getattr(card, "combat_vars", {}).get("_soulbound_extra"):
            return
        from sts2_env.cards.status import is_soul, make_soul

        if not is_soul(card):
            return
        applier = self.applier
        if applier is None or getattr(card, "owner", None) is not applier:
            return
        for _ in range(self.amount):
            soul = make_soul()
            soul.combat_vars["_soulbound_extra"] = 1
            combat.add_generated_card_to_creature_draw_pile(
                owner,
                soul,
                random_position=True,
            )


class UnderworldPower(PowerInstance):
    """Allied powered attacks (not the owner's, not the owner's pet) apply Doom.

    Doom equals the attack's total damage times Amount. Removed when the
    enemy side ends.
    """

    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def __init__(self, amount: int = 1):
        super().__init__(PowerId.UNDERWORLD, amount)

    def after_damage_given(
        self,
        owner: Creature,
        dealer: Creature | None,
        target: Creature,
        damage: int,
        props: ValueProp,
        combat: CombatState,
    ) -> None:
        if dealer is None or dealer.side != owner.side or dealer is owner:
            return
        if getattr(dealer, "pet_owner", None) is owner:
            return
        if not props.is_powered_attack():
            return
        result = getattr(combat, "_active_damage_result", None)
        total = result.total_damage if result is not None else damage
        if total <= 0 or target is None or not target.is_alive:
            return
        combat.apply_power_to(target, PowerId.DOOM, total * self.amount, applier=owner)

    def after_turn_end(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.ENEMY:
            owner.powers.pop(self.power_id, None)


for _power_id, _power_cls in (
    (PowerId.AMBERGRIS, AmbergrisPower),
    (PowerId.CACOPHONY, CacophonyPower),
    (PowerId.CONCOCT, ConcoctPower),
    (PowerId.FADE, FadePower),
    (PowerId.HIBERNATE, HibernatePower),
    (PowerId.HYPERBEAM_FOCUS_DOWN, HyperbeamFocusDownPower),
    (PowerId.IMITATION_LEARNING, ImitationLearningPower),
    (PowerId.ONE_FOR_ALL, OneForAllPower),
    (PowerId.SOULBOUND, SoulboundPower),
    (PowerId.UNDERWORLD, UnderworldPower),
):
    register_power_class(_power_id, _power_cls)
