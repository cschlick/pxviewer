"""The random default-color cycler (pxviewer.palettes)."""

from __future__ import absolute_import, division, print_function

import colorsys
import sys

from libtbx.test_utils import raises

from pxviewer.palettes import PaletteCycler, load_palettes, suggested_colors
from pxviewer.regression.tst_utils import _exercise_selected

def palettes_as_sets():
    return [set(group) for group in load_palettes()]


def exercise_a_block_of_four_comes_from_one_random_group():
    """Each run of four objects draws from a single palette group; the fifth rolls a new
    one. That is the whole algorithm: pick a group, hand out random colors from it, and
    change group every four objects."""
    groups = palettes_as_sets()
    cyc = PaletteCycler(seed=1)
    colors = [cyc.next_color() for _ in range(12)]

    for i in range(3):
        block = colors[i * 4:(i + 1) * 4]
        assert any(set(block) <= g for g in groups), \
            "block %d spans palettes: %s" % (i, block)


def exercise_no_two_objects_in_a_row_share_a_color():
    """A random pick could repeat the previous color and make two objects identical; the
    cycler avoids the immediately-previous one so neighbors always differ."""
    cyc = PaletteCycler(seed=7)
    colors = [cyc.next_color() for _ in range(40)]
    assert all(a != b for a, b in zip(colors, colors[1:]))


def exercise_every_color_is_a_real_palette_color():
    valid = set(c for group in load_palettes() for c in group)
    cyc = PaletteCycler(seed=3)
    assert all(cyc.next_color() in valid for _ in range(30))


def exercise_the_group_changes_across_a_session():
    """Over enough objects, more than one group is used -- colors are not stuck on the
    first palette."""
    groups = palettes_as_sets()
    cyc = PaletteCycler(seed=2)
    used = set()
    for _ in range(24):
        c = cyc.next_color()
        used |= set(i for i, g in enumerate(groups) if c in g)
    assert len(used) > 4    # several distinct palettes touched, not just one group of four


def exercise_suggested_colors_come_from_the_inventory_and_spread_by_hue():
    """The hand-pick swatches are drawn from the same bundled palettes the automatic
    defaults come from -- hex, distinct, and spread around the hue circle so neighboring
    swatches are not three versions of the same pink."""
    inventory = set(c for group in load_palettes() for c in group)
    picks = suggested_colors(8)

    assert len(picks) == 8
    assert len(set(picks)) == 8                     # no duplicates
    assert all(c in inventory for c in picks)       # every one from the inventory
    assert all(c.startswith("#") for c in picks)    # hex, not CSS names

    def hue(c):
        r, g, b = (int(c[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
        return colorsys.rgb_to_hsv(r, g, b)[0]

    hues = [hue(c) for c in picks]
    assert hues == sorted(hues)                     # walks the circle in order
    assert hues[-1] - hues[0] > 0.5                 # and covers most of it


def exercise_asking_for_more_suggestions_than_exist_returns_them_all():
    inventory = set(c for group in load_palettes() for c in group)
    assert len(suggested_colors(10000)) == len(inventory)


def exercise_suggestion_counts_and_cycler_seeds_are_checked():
    """A suggestion count is an integer, never a bool, float, string or
    negative; a cycler seed, when given, is likewise an integer."""
    for call in (
        lambda: suggested_colors(True), lambda: suggested_colors(0),
        lambda: suggested_colors(1.5), lambda: suggested_colors(-1),
        lambda: suggested_colors("4"), lambda: PaletteCycler(seed=True),
        lambda: PaletteCycler(seed=1.5), lambda: PaletteCycler(seed="3"),
    ):
        with raises(ValueError):
            call()
    assert PaletteCycler(seed=None) is not None


def exercise_different_sessions_get_different_colors():
    """No seed -> entropy: two fresh cyclers almost never open on the same color."""
    firsts = set(PaletteCycler().next_color() for _ in range(20))
    assert len(firsts) > 1      # not a fixed deterministic sequence


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
