"""Behavior checks for the 0.111.1 content port."""

import sts2_env.powers  # noqa: F401

from sts2_env.cards.content_0111 import make_sidestep, sidestep
from sts2_env.cards.factory import is_multiplayer_only_card
from sts2_env.cards.silent import expertise, make_expertise, make_outbreak, outbreak
from sts2_env.core.card_pools import SILENT_CARD_POOL
from sts2_env.core.enums import CardId, CombatSide, PowerId, ValueProp
from sts2_env.powers.remaining_c import TankPower, TrackingPower
from sts2_env.powers.turn_effects import WellLaidPlansPower
from sts2_env.relics.base import RelicId
from sts2_env.relics.registry import create_relic, load_all_relics
from sts2_env.run.rest_site import CookOption


def test_silent_pool_replaces_scare_with_sidestep():
    assert CardId.SIDESTEP in SILENT_CARD_POOL
    assert CardId.SCARE not in SILENT_CARD_POOL
    assert is_multiplayer_only_card(CardId.BLADE_SYMPHONY)
    assert is_multiplayer_only_card(CardId.CONCOCT)
    assert is_multiplayer_only_card(CardId.FADE)
    assert not is_multiplayer_only_card(CardId.SIDESTEP)


def test_sidestep_grants_energy_next_turn(simple_combat):
    card = make_sidestep()
    card.owner = simple_combat.player
    sidestep(card, simple_combat, None)
    assert simple_combat.player.get_power_amount(PowerId.ENERGY_NEXT_TURN) == 1

    upgraded = make_sidestep(upgraded=True)
    upgraded.owner = simple_combat.player
    sidestep(upgraded, simple_combat, None)
    assert simple_combat.player.get_power_amount(PowerId.ENERGY_NEXT_TURN) == 3


def test_expertise_retains_the_cards_it_draws(simple_combat):
    card = make_expertise()
    card.owner = simple_combat.player
    before = len(simple_combat.hand)
    expertise(card, simple_combat, None)
    assert len(simple_combat.hand) == before + 2
    assert simple_combat.hand[-1].single_turn_retain
    assert simple_combat.hand[-2].single_turn_retain


def test_outbreak_applies_poison_and_triggers_it(simple_combat):
    enemy = simple_combat.enemies[0]
    before = enemy.current_hp
    card = make_outbreak()
    card.owner = simple_combat.player
    outbreak(card, simple_combat, None)
    assert enemy.get_power_amount(PowerId.POISON) == 8
    assert enemy.current_hp == before - 9


def test_well_laid_plans_keeps_the_owners_hand(simple_combat):
    power = WellLaidPlansPower(1)
    assert power.should_flush(simple_combat.player, simple_combat.player, simple_combat) is False
    assert power.should_flush(simple_combat.player, simple_combat.enemies[0], simple_combat) is None


def test_tracking_and_tank_use_the_one_and_a_half_multiplier(simple_combat):
    enemy = simple_combat.enemies[0]
    simple_combat.apply_power_to(enemy, PowerId.WEAK, 1)
    tracking = TrackingPower(50)
    assert tracking.modify_damage_multiplicative(
        simple_combat.player, simple_combat.player, enemy, ValueProp.MOVE
    ) == 1.5
    tank = TankPower(1)
    assert tank.modify_damage_multiplicative(
        simple_combat.player, enemy, simple_combat.player, ValueProp.MOVE
    ) == 1.5


def test_diamond_diadem_blocks_and_blurs_on_turn_one(simple_combat):
    load_all_relics()
    relic = create_relic(RelicId.DIAMOND_DIADEM)
    before = simple_combat.player.block
    relic.after_side_turn_start(simple_combat.player, CombatSide.PLAYER, simple_combat)
    assert simple_combat.player.block == before + 20
    assert simple_combat.player.get_power_amount(PowerId.BLUR) == 1


def test_cook_rest_site_grants_five_max_hp():
    assert CookOption.MAX_HP == 5
