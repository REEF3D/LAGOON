# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The input files: values, texts, structures, checks, DIVEMesh."""

from __future__ import annotations

from pathlib import Path

from lagoonviz.core.commands import EditInput


class InputsPart:
    """A part of :class:`Session` (module doc)."""

    # ------------------------------------------------------------- input files
    def input_file(self, file: str, case: str | None = None):
        """A case's ``ctrl.txt`` or ``control.txt`` as it is being edited (a
        :class:`~lagoonviz.core.data.controlfile.ControlFile`; empty if the file does
        not exist yet). ``case``: the case item (default: the first)."""
        case_id = self._case_id(case)
        setup = self.data.case_setup(case_id, create=True)  # none yet: written on save
        if setup is None:
            raise ValueError(f"{case_id}: no case folder")
        if file == "ctrl.txt":
            return setup.ctrl
        if file == "control.txt":
            return setup.control
        raise ValueError(f"file must be 'ctrl.txt' or 'control.txt', got {file!r}")

    def _case_id(self, case: str | None) -> str:
        if case:
            if case not in self.scene or self.scene.get(case).kind != "case":
                raise ValueError(f"{case!r} is not a case item")
            return case
        found = next((i.id for i in self.scene if i.kind == "case"), None)
        if found is None:
            raise ValueError("open a case first")
        return found

    def _edit_input(self, file: str, case: str | None, change, script: str, label: str) -> None:
        command = self._input_edit(file, case, change, script, label)
        if command is not None:
            self.stack.execute(command)

    def _input_edit(self, file: str, case: str | None, change, script: str, label: str):
        """The command that changes an input file (None: no change)."""
        case_id = self._case_id(case)
        current = self.input_file(file, case_id)
        changed = current.copy()
        change(changed)
        if changed.text() == current.text():
            return None
        call = script + (f", case={case!r})" if case else ")")
        return EditInput(
            lambda: self.input_file(file, case_id), case_id, changed.text(), call, label
        )

    def set_input(
        self, file: str, code: str, values, occurrence: int = 0, case: str | None = None
    ) -> None:
        """Give a command of an input file new values: its ``occurrence``-th line (a
        new line if there are fewer), e.g. ``set_input("ctrl.txt", "P 51", [1.0, 0.5],
        occurrence=1)`` moves the second wave gauge. Edits are kept until
        :meth:`save_inputs`."""
        values = [float(v) if not isinstance(v, str) else v for v in values]
        script = f"session.set_input({file!r}, {code!r}, {values!r}"
        if occurrence:
            script += f", occurrence={occurrence}"
        self._edit_input(
            file,
            case,
            lambda f: f.set(code, values, occurrence),
            script,
            f"Set {code}",
        )

    def add_input(self, file: str, code: str, values, case: str | None = None) -> int:
        """One more line of a command (another gauge, solid, ...); returns its
        occurrence."""
        values = [float(v) if not isinstance(v, str) else v for v in values]
        self._edit_input(
            file,
            case,
            lambda f: f.add(code, values),
            f"session.add_input({file!r}, {code!r}, {values!r}",
            f"Add {code}",
        )
        return len(self.input_file(file, case).entries(code)) - 1

    def remove_input(
        self, file: str, code: str, occurrence: int | None = None, case: str | None = None
    ) -> None:
        """Remove a command's line (all its lines with ``occurrence`` None)."""
        script = f"session.remove_input({file!r}, {code!r}"
        if occurrence is not None:
            script += f", occurrence={occurrence}"
        self._edit_input(file, case, lambda f: f.remove(code, occurrence), script, f"Remove {code}")

    def add_structure(self, code: str, values=None, case: str | None = None) -> int:
        """A porous structure or a solid, one undo step: ``code`` one of
        :data:`lagoonviz.core.structures.KINDS` - porous (ctrl.txt): B 270 box, B 274
        cylinder, B 281/B 282 wedges, B 291 plate for CFD, B 210 - B 218 for NHFLOW;
        solids: DIVEMesh's S 10 box, S 32/S 33 cylinders, S 51 sphere, S 61/S 62
        wedges (control.txt), NHFLOW's direct forcing A 581 - A 588 (ctrl.txt).
        ``values``: its line (default: :meth:`structure_default`). NHFLOW's porous
        material B 201 is added too when the case has none. Returns the structure's
        occurrence."""
        from lagoonviz.core import structures

        kind = structures.BY_CODE.get(code)
        if kind is None:
            raise ValueError(f"{code!r} is not a structure ({', '.join(structures.BY_CODE)})")
        case_id = self._case_id(case)
        if values is None:
            values = self.structure_default(code, case_id)
        values = [float(v) for v in values]
        if len(values) != kind.count:
            raise ValueError(f"{code} takes {kind.count} values, got {len(values)}")

        def change(f):
            material = structures.NHFLOW_MATERIAL
            if kind.material == material and material not in f:
                f.add(material, list(structures.DEFAULT_MATERIAL))
            f.add(code, values)

        self._edit_input(
            kind.file,
            case,
            change,
            f"session.add_structure({code!r}, {values!r}",
            f"Add {kind.phrase()}",
        )
        return len(self.input_file(kind.file, case_id).entries(code)) - 1

    def add_refinement_box(
        self, box=None, level: int | None = None, area=None, case: str | None = None
    ) -> int:
        """A box of the mesh refinement, one undo step: ``box`` xs, xe, ys, ye (SFLOW,
        FNPF, NHFLOW, SEASTATE: G 10) or xs, xe, ys, ye, zs, ze (CFD: G 15); default
        the middle of the domain, or over a plan ``area`` (x0, x1, y0, y1). ``level``
        (CFD): only up to that level (G 16). Without refined levels yet one is added
        (G 1 1). Returns the box's occurrence."""
        from lagoonviz.core.data.refinement import SOLVERS, default_box

        case_id = self._case_id(case)
        setup = self.data.case_setup(case_id, create=True)
        solver = setup.solver
        if solver not in SOLVERS:
            raise ValueError(f"{solver or 'the case'} has no mesh refinement")
        cfd = solver == "CFD"
        if level is not None and not cfd:
            raise ValueError("only CFD has boxes of a level of their own (G 16)")
        values = [float(v) for v in (default_box(setup, area) if box is None else box)]
        count = 6 if cfd else 4
        if len(values) != count:
            raise ValueError(f"{solver}'s boxes take {count} values, got {len(values)}")
        code = "G 10" if not cfd else "G 15" if level is None else "G 16"
        line = values if level is None else [int(level), *values]

        def change(f):
            if f.int("G 1", 0) <= 0:
                f.set("G 1", [int(level or 1)])
            f.add(code, line)

        script = f"session.add_refinement_box({values!r}"
        if level is not None:
            script += f", level={int(level)}"
        self._edit_input("ctrl.txt", case, change, script, "Add refinement box")
        return len(self.input_file("ctrl.txt", case_id).entries(code)) - 1

    def structure_default(self, code: str, case: str | None = None, area=None) -> list[float]:
        """The line of a structure ``code`` over a plan area (x0, x1, y0, y1; default
        the middle of the domain), from the bed (the domain's bottom) up: a porous one
        to the still water level (F 60), of rubble; a solid to the domain's top (for
        NHFLOW's σ-grid, half the water depth above the still water)."""
        from lagoonviz.core import structures
        from lagoonviz.core.data.setup import SIGMA_SOLVERS

        kind = structures.BY_CODE[code]
        setup = self.data.case_setup(self._case_id(case), create=True)
        domain = setup.domain if setup is not None else None
        if domain is None:
            domain = (0.0, 10.0, 0.0, 1.0, 0.0, 1.0)
        bottom, top = domain[4], domain[5]
        water = setup.water_level if setup is not None else None
        if water is not None and water > bottom:
            if kind.group == "porous":
                top = water
            elif setup.solver in SIGMA_SOLVERS:
                top = round(water + 0.5 * (water - bottom), 6)
        two_d = bool(setup is not None and setup.two_d)
        area = area if area is not None else structures.default_area(domain, two_d)
        return structures.from_area(kind, area, (bottom, top))

    def set_input_text(self, file: str, text: str, case: str | None = None) -> None:
        """Replace the whole text of an input file (the text editor)."""
        self._edit_input(
            file,
            case,
            lambda f: f.set_text(text),
            f"session.set_input_text({file!r}, {text!r}",
            f"Edit {file}",
        )

    def save_inputs(self, case: str | None = None) -> list[Path]:
        """Write the edited input files of a case (the first by default); returns
        the files written. Not an undo step."""
        case_id = self._case_id(case)
        written = []
        for name in ("control.txt", "ctrl.txt"):
            file = self.input_file(name, case_id)
            if file.modified:
                written.append(file.write())
        if written:
            self.scene.inputs_changed(case_id)
        return written

    def inputs_modified(self, case: str | None = None) -> list[str]:
        """The input files of a case with edits not saved yet."""
        case_id = self._case_id(case)
        modified = []
        for name in ("control.txt", "ctrl.txt"):
            try:
                if self.input_file(name, case_id).modified:
                    modified.append(name)
            except (OSError, ValueError):  # no case folder (its path changed): none
                continue
        return modified

    def run_divemesh(
        self,
        case_id: str | None = None,
        executable: str | Path | None = None,
        on_line=None,
    ) -> int:
        """Run DIVEMesh on a case (the first by default) and show what it made: its
        grid, solids and bed. Edits of control.txt not saved yet are written first
        (DIVEMesh reads the file). Returns DIVEMesh's exit code."""
        from lagoonviz.core.divemesh_run import run_divemesh

        if case_id is None:
            case_id = next((i.id for i in self.scene if i.kind == "case"), None)
        if case_id is None:
            raise ValueError("open a case first")
        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")
        setup = self.data.case_setup(case_id)
        if setup is not None and setup.control.modified:
            setup.control.write()
        code = run_divemesh(folder, executable, on_line)
        self.divemesh_done(case_id)
        return code

    def check_input(self, case_id: str | None = None):
        """Check a case's input before a run (the first case by default): ctrl.txt
        and control.txt together, DIVEMesh's grid for them, and what the run will
        cost; a :class:`lagoonviz.core.input_check.InputReport` (``print(report.text())``).
        Edits not saved yet are checked as they are on disk."""
        from lagoonviz.core.input_check import check_case

        if case_id is None:
            case_id = next((i.id for i in self.scene if i.kind == "case"), None)
        if case_id is None:
            raise ValueError("open a case first")
        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")
        return check_case(folder)

    def divemesh_done(self, case_id: str) -> None:
        """After DIVEMesh has run on a case: read its outputs again and give the case a
        grid item if it has none (the GUI runs DIVEMesh itself and calls this)."""
        self.data.reload(case_id)
        missing = [a for a in self._missing_setup_items(case_id) if a.kind == "grid"]
        for add in missing:
            self.add_item("grid", **add.overrides)
        case = self.data.case(case_id)
        topo = case.datasets.get("divemesh_topo") if case is not None else None
        shown = {str(i.properties.get("dataset", "")) for i in self.scene if i.kind == "bathymetry"}
        if topo is not None and topo.key not in shown and case.setup_only:
            self.add_item("bathymetry", case=case_id, dataset=topo.key)  # DIVEMesh's bed
        self.scene.data_changed()
