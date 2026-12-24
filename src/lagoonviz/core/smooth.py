# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Smooth playing and smooth films in words: the speeds to choose from, how long a film gets,
and what to expect of the pictures between the outputs before any is drawn.

The pictures themselves: :mod:`lagoonviz.core.data.between` (surfaces) and
:mod:`lagoonviz.core.data.volume_between` (CFD).
"""

from __future__ import annotations

import logging

from lagoonviz.core.playback import span

log = logging.getLogger("lagoon.smooth")

#: outputs a wave period needs for the water between them to follow the waves
PER_WAVE = 6
#: the speeds offered, times the one that suits the run
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)


def speed_name(speed: float) -> str:
    """ "Real speed", "Slow motion, 4 × slower", "2000 × faster"."""
    if abs(speed - 1.0) < 1e-9:
        return "Real speed"
    if speed < 1.0:
        return f"Slow motion, {float(f'{1 / speed:.3g}'):g} × slower"
    return f"{speed:g} × faster"


def speeds(fit: float = 1.0) -> list[tuple[float, str]]:
    """The speeds to choose from, with their names, around the one that suits the run
    (``fit``, :func:`lagoonviz.core.playback.fitting_speed`)."""
    values = {float(f"{fit * s:.6g}") for s in SPEEDS} | ({1.0} if fit < 100 else set())
    return [
        (v, speed_name(v) + (" (suits this run)" if v == fit != 1.0 else ""))
        for v in sorted(values)
        if v >= 0.001
    ]


def why_not(session) -> str:
    """Why nothing can be drawn between the outputs of what is open; empty if it can."""
    times, _, unit = session.data.timeline()
    if len(times) < 2:
        return "there is only one output"
    if unit != "s":
        return "the times of the outputs are not known (give the case's Output interval)"
    return ""


def wave_period(session, case_id: str) -> float | None:
    """The period of the waves a case makes (ctrl.txt; the peak period of a sea), None where
    it does not say."""
    from lagoonviz.core.data.setup import read_setup
    from lagoonviz.core.nwt import generated_waves

    try:
        setup = read_setup(session.scene.get(case_id).properties["path"])
        depth = setup.ctrl.value("F 60") or setup.ctrl.value("B 94") or 0.0
        waves = generated_waves(setup, float(depth))
    except Exception:  # noqa: BLE001 (a word of advice less)
        log.debug("no wave period of %s", case_id, exc_info=True)
        return None
    return waves.period if waves is not None and waves.period > 0 else None


def advice(session) -> list[str]:
    """What to know before a smooth film: too few outputs for the waves, and what only
    moves from output to output."""
    data = session.data
    said: list[str] = []
    cases = {}
    for item_id in data.shown_items():
        case, dataset = data.case_item(item_id), data.dataset(item_id)
        if case is not None and dataset is not None:
            cases.setdefault(case.id, []).append((item_id, dataset))
    for case_id, shown in cases.items():
        steps = [data.usual_step(d) for _, d in shown if len(d.frames) > 1]
        step = max((s for s in steps if s > 0), default=0.0)
        period = wave_period(session, case_id) if step else None
        name = f"{session.scene.get(case_id).name}: " if len(cases) > 1 else ""
        if period and period / step < PER_WAVE - 0.05:
            said.append(
                f"{name}{period / step:.2g} outputs per wave (every {span(step)}, waves of "
                f"{period:.3g} s): the water between them is a guess. {PER_WAVE} or more follow "
                f"the waves: P 30 {float(f'{period / PER_WAVE:.2g}'):g} in ctrl.txt."
            )
        still = [session.scene.get(i).name for i, _ in shown if not data.goes_between(i)]
        if still:
            said.append(f"{name}{', '.join(still)}: from output to output, not between.")
    return said


__all__ = ["PER_WAVE", "advice", "speed_name", "speeds", "wave_period", "why_not"]
