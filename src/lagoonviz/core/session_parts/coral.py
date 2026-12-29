# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""REEF3D::CORAL models and long-term fatigue."""

from __future__ import annotations

from pathlib import Path

from lagoonviz.core.commands import Batch


class CoralPart:
    """A part of :class:`Session` (module doc)."""

    # ------------------------------------------------------------- REEF3D::CORAL
    def coral_text(self, case: str | None = None) -> str | None:
        """A case's coral.txt as it is in its folder (None: it has none)."""
        folder = self.data.case_folder(self._case_id(case))
        path = folder / "coral.txt" if folder is not None else None
        if path is None or not path.is_file():
            return None
        return path.read_text(encoding="utf-8", errors="replace")

    def coral_model(self, case: str | None = None):
        """The CORAL model of a case (``lagoonviz.core.coral``): the template's (a
        monopile, floating or jacket turbine, a wave energy converter, moored boats)
        when the builder wrote its coral.txt, else its parts (any coral.txt, also one
        written by hand: :class:`~lagoonviz.core.coral.parts.Parts`); None: no
        coral.txt."""
        from lagoonviz.core.coral import read

        text = self.coral_text(case)
        return read(text) if text is not None else None

    def coral_default(self, case: str | None = None, kind: str = "monopile"):
        """A new model of the builder for a case (``kind``: one of
        ``lagoonviz.core.coral.KINDS``, an example of it) standing in the middle of the
        domain in the case's water (its depth from the still water F 60 down to the
        domain's bottom), CORAL's run as long as REEF3D's (N 41), the fluid's
        gradients in the plane in a 2D case."""
        from lagoonviz.core.coral import KINDS

        if kind not in KINDS:
            raise ValueError(f"unknown kind of CORAL model {kind!r}: one of {', '.join(KINDS)}")
        model = KINDS[kind].example()
        model.x = model.y = float("nan")  # the middle of the domain
        self.place_coral(model, case)
        return model

    def place_coral(self, model, case: str | None = None) -> list[str]:
        """Fit a builder's model to its case: the still water's height (F 60) and the
        water depth down to the domain's bottom (the model follows: a pile reaches
        the seabed, anchors lie on it), a 2D case's plane, the end of the run
        (N 41), the model in the domain. Returns what was changed, for the user."""
        notes: list[str] = []
        setup = self.data.case_setup(self._case_id(case))
        if setup is None:
            return notes
        setup.refresh()
        domain = setup.domain
        if setup.water_level is not None:
            model.swl = float(setup.water_level)
            if domain is not None and setup.water_level - domain[4] > 0:
                depth = round(float(setup.water_level - domain[4]), 6)
                if abs(depth - model.water_depth) > 1e-6:
                    notes.append(
                        f"water depth {depth:g} m, the case's (was {model.water_depth:g} m)"
                    )
                    notes += model.fit_depth(depth)
        inside = (
            domain is not None
            and domain[0] <= model.x <= domain[1]
            and domain[2] <= model.y <= domain[3]
        )
        if domain is not None and not inside:
            model.x = round(0.5 * (domain[0] + domain[1]), 3)
            model.y = round(0.5 * (domain[2] + domain[3]), 3)
        if hasattr(model, "loads"):
            model.loads.plane = bool(setup.two_d)
        end = setup.ctrl.value("N 41") if setup.ctrl else None
        if end:
            model.end = float(end)
        return notes

    def set_coral_model(self, model, case: str | None = None) -> None:
        """Give a case the CORAL model of the builder (a model of
        ``lagoonviz.core.coral`` or its dict; None removes coral.txt): coral.txt
        written at once (REEF3D reads it from the case folder) with the files it
        names that lie elsewhere copied into the case's coral_files and, for waves
        from REEF3D, Z 40 1 in ctrl.txt (kept until :meth:`save_inputs`); one undo
        step."""
        from lagoonviz.core.coral import from_dict

        if isinstance(model, dict):
            model = from_dict(model)
        case_id = self._case_id(case)
        data = model.to_dict() if model is not None else None
        script = f"session.set_coral_model({data!r}" + (f", case={case!r})" if case else ")")
        label = "Set CORAL model" if model is not None else "Remove CORAL model"
        copies = []
        if model is not None and model.outside():
            model, copies = self._coral_files(model, case_id)
        text = model.text() if model is not None else None
        if text == self.coral_text(case_id) and not copies:
            return
        commands = [*copies, self._case_file(case_id, "coral.txt", text, script, label)]
        if self.data.case_setup(case_id) is not None and self.input_file("ctrl.txt", case_id):
            on = model is not None and model.uses_reef3d()
            switch = None
            if on:
                switch = self._input_edit(
                    "ctrl.txt", case_id, lambda f: f.set("Z 40", [1]), "", "Z 40"
                )
            elif model is None or model.kind != "parts":
                # a model of parts that does not take the fluid keeps Z 40 as it is
                switch = self._input_edit(
                    "ctrl.txt", case_id, lambda f: f.remove("Z 40"), "", "Z 40"
                )
            if switch is not None:
                commands.append(switch)
        self.stack.execute(commands[0] if len(commands) == 1 else Batch(commands, script, label))

    def _coral_files(self, model, case_id: str):
        """The model's files found elsewhere (an import: polars, blades, hydrodynamic
        databases) copied into the case's coral_files folder: the model with them
        there, and the commands that write them (one undo step with coral.txt)."""
        from lagoonviz.core.coral.base import FILES_FOLDER, one_word

        moved: dict[str, str] = {}
        taken: set[str] = set()
        commands = []
        for source in model.outside():
            base = one_word(Path(source).name)
            while base in taken:
                base = "_" + base
            taken.add(base)
            moved[source] = f"{FILES_FOLDER}/{base}"
            for path in map(Path, model.expand(source)):
                if not path.is_file():
                    raise ValueError(f"the file {path} is not there")
                relative = f"{FILES_FOLDER}/{base}{path.name[len(Path(source).name) :]}"
                text = path.read_text(encoding="utf-8", errors="replace")
                commands.append(self._case_file(case_id, relative, text, "", relative))
        return model.relocate(moved), commands

    def check_coral(self, model=None, case: str | None = None, executable=None):
        """Run CORAL on a builder's model (default: the case's), standalone in still
        water: its static equilibrium and first modes (a
        :class:`lagoonviz.core.coral.run.CoralCheck`)."""
        from lagoonviz.core.coral import from_dict
        from lagoonviz.core.coral.run import check_model

        if isinstance(model, dict):
            model = from_dict(model)
        if model is None:
            model = self.coral_model(case)
        if model is None:
            raise ValueError("the case has no coral.txt of the CORAL builder")
        try:
            folder = self.data.case_folder(self._case_id(case))
        except ValueError:  # no case: the model's files as they are
            folder = None
        return check_model(model, executable, files=str(folder) if folder else "")

    def read_coral(self, model=None, case: str | None = None, executable=None):
        """CORAL reads a model's coral.txt without running it (default: the case's;
        ``CORAL coral.txt check``): a :class:`lagoonviz.core.coral.run.CoralRead`
        with the item it stops at and its message, the files relative to the case
        folder."""
        from lagoonviz.core.coral import from_dict
        from lagoonviz.core.coral.parts import Parts
        from lagoonviz.core.coral.run import read_parts

        if isinstance(model, dict):
            model = from_dict(model)
        if model is None:
            model = self.coral_model(case)
        if model is None:
            raise ValueError("the case has no coral.txt")
        if not isinstance(model, Parts):
            model = Parts.from_model(model)
        try:
            folder = self.data.case_folder(self._case_id(case))
        except ValueError:
            folder = None
        return read_parts(model, executable, files=str(folder) if folder else "")

    # ---- long-term fatigue from a scatter diagram (lagoonviz.core.coral.longterm)
    def coral_scatter(self, case: str | None = None):
        """The case's scatter diagram of sea states (``coral_scatter.csv``; None: it has
        none)."""
        from lagoonviz.core.coral import longterm as lt

        folder = self.data.case_folder(self._case_id(case))
        path = folder / lt.SCATTER if folder is not None else None
        if path is None or not path.is_file():
            return None
        return lt.read_csv(path.read_text(encoding="utf-8", errors="replace"))

    def set_coral_scatter(self, scatter, case: str | None = None) -> None:
        """Give a case its scatter diagram (a ``longterm.Scatter``, the text of a table,
        or None to remove it): ``coral_scatter.csv`` in the case folder; one undo step."""
        from lagoonviz.core.coral import longterm as lt

        case_id = self._case_id(case)
        if isinstance(scatter, str):
            scatter = lt.read_csv(scatter)
        text = lt.write_csv(scatter) if scatter is not None else None
        script = f"session.set_coral_scatter({text!r}" + (f", case={case!r})" if case else ")")
        label = "Set scatter diagram" if scatter is not None else "Remove scatter diagram"
        self.stack.execute(self._case_file(case_id, lt.SCATTER, text, script, label))

    def coral_scatter_from_hindcast(
        self,
        first_year: int,
        last_year: int,
        case: str | None = None,
        hs_bin: float = 1.0,
        tp_bin: float = 2.0,
        sectors: int = 8,
        least: float = 1.0e-3,
        source: str | None = None,
        progress=None,
    ):
        """A scatter diagram binned from the hindcast's hourly waves and wind at the
        CORAL model's place (NORA3 or ERA5, as :meth:`find_storms`), from
        ``first_year`` to ``last_year``: Hs in bins of ``hs_bin``, Tp of ``tp_bin``,
        ``sectors`` directions turned into the model's frame, the mean wind of each bin
        at 10 m (scaled to the hub by the model's shear when it has a rotor). Not set:
        :meth:`set_coral_scatter`. The case needs a georeference."""
        import datetime as dt

        from lagoonviz.core import sea
        from lagoonviz.core.coral import longterm as lt

        case_id = self._case_id(case)
        model = self.coral_model(case)
        where = sea.frame(self, case_id)
        if model is not None and hasattr(model, "x"):
            lon, lat = where.lonlat(model.x, model.y)
        else:
            spot = sea.place(self, case_id, where)
            lon, lat = spot.lon, spot.lat
        source = sea._source(self, case_id, source)
        start = dt.datetime(first_year, 1, 1, tzinfo=dt.UTC)
        end = min(dt.datetime(last_year, 12, 31, 23, tzinfo=dt.UTC), dt.datetime.now(dt.UTC))
        series = sea._waves(source, float(lat), float(lon), start, end, progress)
        import numpy as np

        c = series.columns
        wind = np.asarray(c.get("wind", np.zeros_like(c["Hs"])), float)
        rotor = getattr(model, "rotor", None) if model is not None else None
        if rotor is not None:  # from 10 m to the hub by the power law
            hub = float(model.tower_top) + rotor.apex[1]  # above the still water
            if hub > 10:
                wind = wind * (hub / 10.0) ** rotor.shear
        return lt.from_series(
            c["Hs"], c["Tp"], c["dir_from"], wind, where.to_model, hs_bin, tp_bin, sectors,
            least, f"{series.source} {first_year}-{last_year}",
        )  # fmt: skip

    def coral_longterm_cases(self, case: str | None = None):
        """The case's CORAL model run in every sea state of its scatter diagram:
        the folders written in ``CORAL_longterm`` of the case folder (a folder that is
        written the same is kept with its run)."""
        from lagoonviz.core.coral import longterm as lt

        case_id = self._case_id(case)
        model, scatter = self._longterm_inputs(case)
        folder = self.data.case_folder(case_id)
        return lt.write_cases(model, scatter, folder / lt.FOLDER, files=str(folder))

    def run_coral_longterm(
        self, case: str | None = None, progress=None, stop=None, executable=None
    ):
        """Run CORAL in every sea state not run yet (in parallel: the scatter's
        ``cores``), then :meth:`coral_longterm`. Returns (the long-term result, the
        runs' problems)."""
        from lagoonviz.core.coral import longterm as lt

        _model, scatter = self._longterm_inputs(case)
        cases = self.coral_longterm_cases(case)
        problems = lt.run_cases(cases, executable, scatter.settings.cores, progress, stop)
        return self.coral_longterm(case), problems

    def coral_longterm(self, case: str | None = None):
        """The long-term fatigue from the runs there are (``longterm.LongTerm``: damage
        per year and life of every hot spot, each sea state's part)."""
        from lagoonviz.core.coral import longterm as lt

        model, scatter = self._longterm_inputs(case)
        folder = self.data.case_folder(self._case_id(case))
        return lt.evaluate(model, scatter, folder / lt.FOLDER)

    def _longterm_inputs(self, case):
        model = self.coral_model(case)
        if model is None or model.kind not in ("monopile", "jacket", "floating"):
            raise ValueError("long-term fatigue needs a turbine of the CORAL builder")
        scatter = self.coral_scatter(case)
        if scatter is None or not scatter.states:
            raise ValueError("the case has no scatter diagram of sea states")
        return model, scatter

    def coral_fatigue(self, output=None, case: str | None = None, from_time: float | None = None):
        """The fatigue of the joints of a case's jacket from a CORAL run (a
        :class:`lagoonviz.core.coral.fatigue.JacketFatigue`): ``output`` CORAL's output
        file (default: the run's, REEF3D_CORAL/<name>.dat in the case folder, else
        <name>.dat there)."""
        from lagoonviz.core.coral.fatigue import jacket_fatigue

        model = self.coral_model(case)
        if model is None or model.kind != "jacket":
            raise ValueError("the case's coral.txt is not a jacket of the CORAL builder")
        if output is None:
            folder = self.data.case_folder(self._case_id(case))
            found = [folder / "REEF3D_CORAL" / f"{model.name}.dat", folder / f"{model.name}.dat"]
            output = next((p for p in found if p.is_file()), None)
            if output is None:
                raise ValueError(f"no CORAL output {model.name}.dat in the case: run it first")
        return jacket_fatigue(model, output, from_time)
