"""North Pole Snowboard Cross: how the shared wardrobe (wardrobe.glb) fits each rider. The single source of these
numbers: rider_wardrobe.py writes them into wardrobe.json for the game, and every character script uses them to place
its own hat and scarf bones, so the floppy hats and scarf tails bend about the right points.

All numbers are in the game's axes (glTF: x toward the toes, y up, z back up the hill), metres.
A piece authored for the elf is fitted to a character by
    M = T(P + offset) * S(scale) * T(-P)
where P is the rest position of the slot's bone (FIT_BONES) in the rig's space: scale about that point, then move.
A per-piece entry in OVERRIDES replaces the slot's entry for that piece on that character.
"""

FIT_BONES = {'hat': 'head', 'scarf': 'neck', 'goggles': 'head'}

PIECES = {
    'hat': ['hat_pom', 'hat_elf', 'hat_tophat', 'hat_earmuffs', 'hat_helmet', 'hat_santa'],
    'scarf': ['scarf_striped', 'scarf_plain', 'scarf_bandana'],
    'goggles': ['goggles_classic', 'goggles_visor', 'goggles_star'],
    'board': ['board_stripe', 'board_flame', 'board_star', 'board_plain'],
}

# (head centre is 0.27 m above the head bone: scaling a hat by s about the bone and then lifting it by (1 - s) * 0.27
# is the same as scaling it about the head's centre)
FIT = {
    'elf': {
        'hat': {'scale': [1, 1, 1], 'offset': [0, 0, 0]},
        'scarf': {'scale': [1, 1, 1], 'offset': [0, 0, 0]},
        'goggles': {'scale': [1, 1, 1], 'offset': [0, 0, 0]},
    },
    'polar_bear': {
        'hat': {'scale': [1.1, 0.96, 1.1], 'offset': [0, 0.03, -0.01]},
        'scarf': {'scale': [1.35, 1.15, 1.35], 'offset': [0, -0.01, 0]},
        'goggles': {'scale': [1.1, 0.96, 1.1], 'offset': [0, 0.03, -0.01]},
    },
    'penguin': {
        'hat': {'scale': [0.98, 0.93, 0.98], 'offset': [0, 0.01, 0]},
        'scarf': {'scale': [1.16, 1.05, 1.18], 'offset': [0, 0.005, 0]},
        'goggles': {'scale': [0.98, 0.95, 0.98], 'offset': [0, 0.03, 0]},
    },
    'snowman': {
        'hat': {'scale': [0.94, 0.9, 0.98], 'offset': [0, 0.0, 0]},
        'scarf': {'scale': [1.12, 1.0, 1.11], 'offset': [0, 0.005, 0]},
        'goggles': {'scale': [0.94, 0.92, 0.98], 'offset': [0, 0.06, 0]},
    },
    'gingerbread': {
        'hat': {'scale': [1.02, 0.97, 0.66], 'offset': [0, 0.0, 0.0]},
        'scarf': {'scale': [0.95, 1.0, 0.95], 'offset': [-0.02, 0, 0]},
        'goggles': {'scale': [1.02, 0.97, 0.66], 'offset': [0, 0.06, 0]},
    },
    'reindeer': {
        'hat': {'scale': [0.58, 0.58, 0.58], 'offset': [0, 0.23, 0.0]},
        'scarf': {'scale': [1.05, 1.0, 1.07], 'offset': [0, 0.005, 0]},
        'goggles': {'scale': [0.95, 0.94, 0.96], 'offset': [0, 0.05, 0]},
    },
}

OVERRIDES = {
    # (his body is a flat biscuit: the bandana's front would stand off it)
    'gingerbread': {'scarf_bandana': {'scale': [0.72, 1.0, 0.72], 'offset': [-0.02, 0, 0]}},
}

DEFAULTS = {
    'elf': {'hat': 'hat_elf', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_stripe'},
    'polar_bear': {'hat': 'hat_pom', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_flame'},
    'penguin': {'hat': 'hat_pom', 'scarf': 'scarf_plain', 'goggles': 'goggles_classic', 'board': 'board_star'},
    'snowman': {'hat': 'hat_tophat', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_plain'},
    'gingerbread': {'hat': 'hat_pom', 'scarf': 'scarf_striped', 'goggles': 'goggles_star', 'board': 'board_star'},
    'reindeer': {'hat': 'hat_pom', 'scarf': 'scarf_bandana', 'goggles': 'goggles_classic', 'board': 'board_stripe'},
}


def fit_of(character, slot, piece=None):
    """The {'scale': [x, y, z], 'offset': [x, y, z]} that applies to a piece (its override if it has one)."""
    o = OVERRIDES.get(character, {}).get(piece) if piece else None
    f = o or FIT[character][slot]
    s = f['scale']
    s = [s, s, s] if isinstance(s, (int, float)) else list(s)
    return {'scale': s, 'offset': list(f['offset'])}
