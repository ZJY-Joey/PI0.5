"""Verified data revisions, including the requested intermediate collection at the manual save."""

PAUSED = 4610
STEPS = (4000, PAUSED, *range(5000, 8001, 500))
STARTS = STEPS[:-1]


def through(step):
    return list(STEPS[: STEPS.index(step) + 1])


def before(step):
    return through(step)[-2]


def after(step):
    return STEPS[STEPS.index(step) + 1]
