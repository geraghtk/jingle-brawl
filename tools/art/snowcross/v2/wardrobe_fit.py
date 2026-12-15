"""North Pole Snowboard Cross, v2: how the shared wardrobe (v2/rider_wardrobe.py) fits each v2 rider. The single source
of these numbers: rider_wardrobe.py writes them into wardrobe.json for the game, and every v2 character script places
its own hat and scarf bones from them (`chains`), so a pointed hat and a scarf tail bend about the right points.

Plain Python (no Blender): the hat's centre line and the scarf's tail are worked out here from a few numbers.

Fit numbers are in the game's axes (glTF: x toward the toes, y up, z back up the hill), metres. A piece authored on
the elf is fitted to a character by
    M = T(P + offset) * S(scale) * T(-P)
where P is the rest position of the slot's bone (FIT_BONES) in the rig's space: scale about that point, then move.
A per-piece entry in OVERRIDES replaces the slot's entry for that piece on that character.
Chain points (HAT_CHAIN, SCARF_CHAIN) are in Blender's axes (x toes, y down the hill, z up), as the rigs are built.
"""
import math

FIT_BONES = {'hat': 'head', 'scarf': 'neck', 'goggles': 'head'}
BONE_HEADS = {'head': (0.03, 0.01, 1.16), 'neck': (0.02, 0.0, 1.08), 'chest': (-0.02, 0.0, 0.86)}   # (rider_common J)

PIECES = {
    'hat': ['hat_pom', 'hat_elf', 'hat_tophat', 'hat_earmuffs', 'hat_helmet', 'hat_santa'],
    'scarf': ['scarf_striped', 'scarf_plain', 'scarf_bandana'],
    'goggles': ['goggles_classic', 'goggles_visor', 'goggles_star'],
    'board': ['board_stripe', 'board_flame', 'board_star', 'board_plain'],
}

# ---------------------------------------------------------------- the hat's frame and centre line (Blender axes)
HC = (0.03, 0.02, 1.43)               # the head's centre (rider_common HC)
HAT_TILT = 12.0                       # degrees: every hat leans back, its front edge up
HAT_BASE = 0.03                      # the cuff's bottom, up the hat's axis from the head's centre
# the pointed elf hat: its centre line rises HAT_TIP up the axis and bends back (and a little to the head's left)
HAT_TIP = 0.6
HAT_BEND = 0.13
HAT_BEND_BACK, HAT_BEND_LEFT = 0.95, 0.3     # it bends back, and a touch toward the head's left (the heel side)


def _rot_x(v, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return (v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c)


def _add(*vs):
    return tuple(sum(c) for c in zip(*vs))


def _mul(v, k):
    return tuple(c * k for c in v)


def _norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


HAT_U = _rot_x((0.0, 0.0, 1.0), HAT_TILT)     # the hat's axis (tilted back: toward -y)
HAT_F = _rot_x((0.0, 1.0, 0.0), HAT_TILT)     # its front (the face's way, +y, lifted)
HAT_L = (-1.0, 0.0, 0.0)                      # its left (the head's left: the heel side)
HAT_O = _add(HC, _mul(HAT_U, HAT_BASE))       # the cuff's bottom, on the axis
HAT_BK = _norm(_add(_mul(HAT_F, -HAT_BEND_BACK), _mul(HAT_L, HAT_BEND_LEFT)))


def hat_axis(t):
    """A point on the pointed hat's centre line, t from 0 (the cuff's bottom) to 1 (the tip, under the pom)."""
    return _add(HAT_O, _mul(HAT_U, 0.02 + (HAT_TIP - 0.02) * t), _mul(HAT_BK, HAT_BEND * t ** 2.2))


# the hat bones: hat1 from the first point to the second, hat2, hat3 (the pom rides on hat3)
HAT_CHAIN = [hat_axis(0.18), hat_axis(0.45), hat_axis(0.72), hat_axis(1.0)]

# the scarf tail: from behind the knot (toe side, front) streaming back up the hill (as rider_common's scarf_path)
SCARF_CHAIN = [(0.12496, -0.13856, 1.12), (0.23827, -0.45659, 1.18434), (0.32464, -0.70336, 1.20409), (0.40524, -0.93365, 1.30787)]

# ---------------------------------------------------------------- the fit of each v2 rider
FIT = {
    'elf': {
        'hat': {'scale': [1, 1, 1], 'offset': [0, 0, 0]},
        'scarf': {'scale': [1, 1, 1], 'offset': [0, 0, 0]},
        'goggles': {'scale': [1, 1, 1], 'offset': [0, 0, 0]},
    },
    'polar_bear': {
        'hat': {'scale': [1.13, 0.98, 1.1], 'offset': [0, 0.03, -0.01]},
        'scarf': {'scale': [1.35, 1.15, 1.35], 'offset': [0, -0.01, 0]},
        'goggles': {'scale': [1.13, 0.98, 1.1], 'offset': [0, 0.03, -0.01]},
    },
    'penguin': {
        'hat': {'scale': [0.98, 0.93, 0.98], 'offset': [0, 0.01, 0]},
        'scarf': {'scale': [1.16, 1.05, 1.18], 'offset': [0, 0.005, 0]},
        'goggles': {'scale': [0.98, 0.93, 0.98], 'offset': [0, 0.01, 0]},
    },
    'snowman': {
        'hat': {'scale': [0.95, 0.94, 0.97], 'offset': [0, 0.02, 0.015]},
        'scarf': {'scale': [1, 1, 1], 'offset': [0, 0, 0]},
        'goggles': {'scale': [0.95, 0.94, 0.97], 'offset': [0, 0.02, 0.015]},
    },
    'gingerbread': {
        'hat': {'scale': [1.02, 0.97, 0.66], 'offset': [0, 0.0, 0.0]},
        'scarf': {'scale': [0.95, 1.0, 0.95], 'offset': [-0.02, 0, 0]},
        'goggles': {'scale': [1.02, 0.97, 0.66], 'offset': [0, 0.0, 0.0]},
    },
    'reindeer': {
        'hat': {'scale': [1.0, 0.98, 1.0], 'offset': [0, 0.045, -0.005]},
        'scarf': {'scale': [0.92, 1.0, 0.92], 'offset': [0, 0, 0]},
        'goggles': {'scale': [1.0, 0.98, 1.0], 'offset': [0, 0.045, -0.005]},
    },
}
# The classic goggles sit up on the hat, so a rider's goggles fit is its hat fit. The visor and the star goggles are
# worn over the eyes, so each rider has them moved to its own eyes: scaled to its face, raised to its eye line.
OVERRIDES = {
    'polar_bear': {'goggles_visor': {'scale': [1.15, 1, 1.18], 'offset': [0, 0.09, -0.01]},
                   'goggles_star': {'scale': [1.15, 1, 1.18], 'offset': [0, 0.09, -0.01]},
                   # (a broad head with full cheeks: the muffs and the helmet's sides stand wider)
                   'hat_earmuffs': {'scale': [1.22, 0.98, 1.1], 'offset': [0, 0.02, 0.07]},
                   'hat_helmet': {'scale': [1.2, 0.98, 1.13], 'offset': [0, 0.03, -0.01]}},
    'penguin': {'goggles_visor': {'scale': [1.0, 1, 1.04], 'offset': [0, 0.04, 0.0]},
                'goggles_star': {'scale': [1.0, 1, 1.04], 'offset': [0, 0.04, 0.0]},
                # (a lower, narrower crown than the elf's: the band comes down onto it)
                'hat_earmuffs': {'scale': [0.96, 0.89, 0.98], 'offset': [0, 0.0, 0]},
                # (no neck: the head flows into the body, and the bandana has to sit out on it)
                'scarf_bandana': {'scale': [1.4, 1.0, 1.4], 'offset': [0, 0.01, 0]}},
    'snowman': {'goggles_classic': {'scale': [0.92, 0.92, 0.92], 'offset': [0, 0.012, 0.012]},
                'goggles_visor': {'scale': [0.95, 1, 0.92], 'offset': [0, 0.105, 0.0]},
                'goggles_star': {'scale': [0.95, 1, 0.92], 'offset': [0, 0.105, 0.0]},
                'hat_earmuffs': {'scale': [0.87, 0.935, 0.95], 'offset': [0, 0.0, 0]},
                'hat_helmet': {'scale': [0.89, 0.9, 0.9], 'offset': [0, 0.02, 0.015]},
                'hat_santa': {'scale': [0.79, 0.86, 0.80], 'offset': [0, 0.095, 0.015]},
                # (no neck: the bandana sits down on the top of the body)
                'scarf_bandana': {'scale': [0.95, 1.0, 0.95], 'offset': [0, -0.03, 0]}},
    'gingerbread': {'goggles_visor': {'scale': [1.05, 1, 0.73], 'offset': [0, -0.05, 0.0]},
                    'goggles_star': {'scale': [1.05, 1, 0.73], 'offset': [0, -0.015, 0.0]},
                    'hat_earmuffs': {'scale': [1.05, 0.93, 0.66], 'offset': [0, 0.0, 0]},
                    # (his body is a flat biscuit: the bandana's front would stand off it)
                    'scarf_bandana': {'scale': [0.72, 1.0, 0.72], 'offset': [-0.02, 0, 0]}},
    'reindeer': {'goggles_classic': {'scale': [0.95, 0.89, 0.85], 'offset': [0, 0.015, -0.02]},
                 'goggles_visor': {'scale': [0.98, 1, 0.96], 'offset': [0, 0.07, -0.005]},
                 'goggles_star': {'scale': [0.98, 1, 0.96], 'offset': [0, 0.045, -0.005]},
                 # (big eyes set high: the helmet's brow comes up off them)
                 'hat_helmet': {'scale': [1.0, 0.98, 1.0], 'offset': [0, 0.075, -0.005]}},
}

DEFAULTS = {
    'elf': {'hat': 'hat_elf', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_stripe'},
    'polar_bear': {'hat': 'hat_earmuffs', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_flame'},
    'penguin': {'hat': 'hat_helmet', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_star'},
    'snowman': {'hat': 'hat_tophat', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_plain'},
    'gingerbread': {'hat': 'hat_santa', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_star'},
    'reindeer': {'hat': '', 'scarf': 'scarf_striped', 'goggles': 'goggles_classic', 'board': 'board_stripe'},
}


def fit_of(character, slot, piece=None):
    """The {'scale': [x, y, z], 'offset': [x, y, z]} that applies to a piece (its override if it has one)."""
    o = OVERRIDES.get(character, {}).get(piece) if piece else None
    f = o or FIT[character][slot]
    s = f['scale']
    s = [s, s, s] if isinstance(s, (int, float)) else list(s)
    return {'scale': s, 'offset': list(f['offset'])}


def fit_point(character, slot, p, piece=None):
    """A point (Blender axes) moved as the fit moves the slot's pieces: scaled about the slot's bone, then offset."""
    f = fit_of(character, slot, piece)
    sx, sy, sz = f['scale']                       # game x, y (up), z (back)
    ox, oy, oz = f['offset']
    P = BONE_HEADS[FIT_BONES[slot]]
    return (P[0] + ox + sx * (p[0] - P[0]), P[1] - oz + sz * (p[1] - P[1]), P[2] + oy + sy * (p[2] - P[2]))


def chains(character):
    """The character's own hat and scarf bone chains (Blender axes): the reference chains with its slot fits applied."""
    return ([fit_point(character, 'hat', p) for p in HAT_CHAIN],
            [fit_point(character, 'scarf', p) for p in SCARF_CHAIN])
