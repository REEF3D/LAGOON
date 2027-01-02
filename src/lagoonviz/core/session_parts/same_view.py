# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The view of a run for another run (:mod:`lagoonviz.core.same_view`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lagoonviz.core import same_view
from lagoonviz.core.commands import Batch, RemoveItem
from lagoonviz.core.coupling import model_folders
from lagoonviz.core.same_view import Applied


class SameViewPart:
    """A part of :class:`Session` (module doc)."""

    def view_of(self, case: str | None = None, look: str = "") -> dict[str, Any]:
        """What is shown of a case (default: the first) and how, as plain values: its items
        with their colours and cuts, the camera, the light, captions and shots. A coupled
        run's models go together."""
        return same_view.view_of(self, self.cases_together(case), look)

    def save_view(self, path: str | Path, case: str | None = None, look: str = "") -> Path:
        """:meth:`view_of` as a file (``*.lagoonview``), for :meth:`use_view`."""
        return same_view.save(self.view_of(case, look), path)

    def use_view(
        self,
        view: str | Path | dict,
        case: str | None = None,
        colours: str = "same",
        compute: bool = True,
        progress=None,
    ) -> Applied:
        """Show a case (default: the first) as a saved view does. ``colours``: "same": a range
        that was automatic is fixed as it was there, "own": it is this run's. Returns what
        came of it, ``notes`` saying what did not fit. ``compute=False``: placed sections and
        statistics are left to the ``work`` of it. One undo step."""
        found = same_view.checked(view) if isinstance(view, dict) else same_view.read(view)
        cases = self.cases_together(case)
        told = repr(view if isinstance(view, dict) else str(view))
        script = f"session.use_view({told}, {cases[0]!r}, {colours!r}"
        with self.stack.as_one(script + ")", "Same view") as step:
            fit = same_view.Fit(self, found, cases, colours)
            applied = fit.run()
        return self._read_for_view(fit, applied, step, script, compute, progress)

    def same_view(
        self,
        source: str,
        target: str,
        colours: str = "same",
        compute: bool = True,
        progress=None,
        time: float | None = None,
    ) -> Applied:
        """Show an open case as another open one is shown. With ``colours`` "same" the ranges
        are fixed in both. As :meth:`use_view`."""
        if time is not None:
            self.set_time(time)
        of, to = self.cases_together(source), self.cases_together(target)
        if set(of) & set(to):
            raise ValueError("a case cannot take its own view")
        script = f"session.same_view({source!r}, {target!r}, {colours!r}, time={self.scene.time!r}"
        with self.stack.as_one(script + ")", "Same view") as step:
            view = same_view.view_of(self, of)
            fit = same_view.Fit(self, view, to, colours)
            applied = fit.run()
            self._ranges_fixed(view, colours)
        return self._read_for_view(fit, applied, step, script, compute, progress)

    def show_run(
        self,
        path: str | Path,
        beside: bool = False,
        of: str | None = None,
        colours: str = "same",
        compute: bool = True,
        progress=None,
        time: float | None = None,
    ) -> Applied:
        """Open another run with the view of the one shown (``of``: a case item, default the
        first): in its place, or ``beside`` it to compare them (then the ranges of colours are
        fixed in both). As :meth:`use_view`; one undo step brings back what was."""
        if time is not None:
            self.set_time(time)
        cases = self.cases_together(of)
        script = f"session.show_run({str(path)!r}, {bool(beside)!r}, {cases[0]!r}, {colours!r}"
        script += f", time={self.scene.time!r}"
        with self.stack.as_one(script + ")", "Another run") as step:
            view = same_view.view_of(self, cases)
            there = {i.id for i in self.scene}
            self.open_case(path)
            new = [i.id for i in self.scene if i.kind == "case" and i.id not in there]
            fit = same_view.Fit(self, view, new, colours)
            applied = fit.run()
            if beside:
                self._ranges_fixed(view, colours)
            else:
                # (also the items that name no case: they would show the new one)
                gone = [i.id for c in cases for i in same_view._items_of(self, c)]
                gone = [i for i in gone if not self.scene.get(i).properties.get("case")]
                self.stack.execute(Batch([RemoveItem(i) for i in [*gone, *cases]], "", "Close"))
        return self._read_for_view(fit, applied, step, script, compute, progress)

    def cases_together(self, case: str | None = None) -> list[str]:
        """A case item (default: the first) and, of a coupled run, its other models' that
        are open."""
        cases = [i.id for i in self.scene if i.kind == "case"]
        if not cases:
            raise ValueError("no case is open")
        case = case or cases[0]
        if case not in cases:
            raise ValueError(f"no case {case!r}")
        folder = self.data.case_folder(case)
        models = {Path(p) for p in model_folders(folder.parent)} if folder else set()
        if folder not in models:
            return [case]
        return [c for c in cases if self.data.case_folder(c) in models]

    def _ranges_fixed(self, view: dict, colours: str) -> None:
        """The automatic ranges of the run the view is of, fixed as the other run has them."""
        if colours != "same":
            return
        for one in (i for c in view["cases"] for i in c["items"]):
            low, high = one.get("range") or (0.0, 0.0)
            if high > low and one["visible"] and one["properties"].get("variable") != "none":
                self.set_properties(one["id"], auto_range=False, vmin=low, vmax=high)

    def _read_for_view(self, fit, applied: Applied, step, script, compute, progress) -> Applied:
        """What the view needs of the outputs read now (``compute``), or kept as ``work``."""
        if not fit.tasks:
            return applied
        work = same_view.Work(self, fit.tasks, applied)
        work.step, work.script = step, script + ")"
        if not len(work):
            return work.finish()
        applied.work = work
        if compute:
            work.run(progress)
            work.finish()
        return applied
