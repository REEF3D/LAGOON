# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Solids built from parts (``core.solid_builder``): solids.json, the STL files made from
it, and the commands that read them."""

from __future__ import annotations

from pathlib import Path

from lagoonviz.core.commands import Batch, refuse_to_write


class SolidsPart:
    """A part of :class:`Session` (module doc)."""

    def solids(self, case: str | None = None):
        """A case's built solids (:class:`lagoonviz.core.solid_builder.Solids`); None: it
        has none."""
        from lagoonviz.core.solid_builder import Solids

        folder = self.data.case_folder(self._case_id(case))
        return Solids.read(folder) if folder is not None else None

    def set_solids(self, solids, case: str | None = None, label: str = "") -> list[str]:
        """Give a case its built solids (a Solids or its dict as in solids.json; None
        removes them), one undo step: solids.json and the STL files are written at once,
        and what reads them is switched on in the input files (S 1 in control.txt, A 590,
        B 230 or X 180 in ctrl.txt). The solids are in the case's coordinates, so the
        commands that would scale, move or turn them once more are taken out. Nothing is
        written when a solid cannot be built. Returns what was set, for the user."""
        from lagoonviz.core.solid_builder import Solids

        if isinstance(solids, dict):
            solids = Solids.from_dict(solids)
        data = solids.to_dict() if solids is not None and solids.recipes else None
        return self._put_solids(case, solids, f"session.set_solids({data!r}", label)

    def _put_solids(self, case, solids, script: str, label: str, more=()) -> list[str]:
        from lagoonviz.core import solid_builder as sb

        case_id = self._case_id(case)
        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")
        old = self.solids(case_id) or sb.Solids()
        new = solids.copy() if solids is not None else sb.Solids()
        new.recipes = {n: r for n, r in new.recipes.items() if r.parts}
        taken = {str(command.path) for command in more}
        texts: dict[str, str | None] = {n: None for n in old.recipes if n not in new.recipes}
        for name, recipe in new.recipes.items():
            path = Path(folder) / name
            if path.is_file() and not sb.made_here(path) and str(path) not in taken:
                raise ValueError(
                    f"{name} is there and was not built here: start from it "
                    f"(session.start_solid_from_file({name!r})), or rename it"
                )
            texts[name] = sb.stl_text(sb.built(recipe, folder).corners, Path(name).stem)
        label = label or ("Change solids" if new.recipes else "Remove solids")
        script += ("" if script.endswith("(") else ", ") + f"case={case!r})" if case else ")"
        commands = list(more)
        if new.recipes or old.recipes:
            text = new.text() if new.recipes else None
            if text != (old.text() if old.recipes else None):
                commands.append(self._case_file(case_id, sb.FILE, text, script, label))
        for name, text in texts.items():
            path = Path(folder) / name
            if text is None and not sb.made_here(path):
                continue  # (gone, or another file by now: it stays)
            if text is None or not path.is_file() or path.read_bytes() != text.encode():
                commands.append(self._case_file(case_id, name, text, "", name))
        done: list[str] = []
        for file in ("control.txt", "ctrl.txt"):
            edit = self._input_edit(
                file,
                case_id,
                lambda f, file=file: self._read_solids(f, file, old, new, folder, done),
                "",
                file,
            )
            if edit is not None:
                commands.append(edit)
        if commands:
            self.stack.execute(Batch(commands, script, label))
        return done

    @staticmethod
    def _read_solids(f, file: str, old, new, folder, done: list[str]) -> None:
        """The commands of one input file that read the solids, on and off."""
        from lagoonviz.core import solid_builder as sb
        from lagoonviz.core.structures import DEFAULT_MATERIAL, NHFLOW_MATERIAL

        def where(reader):
            return sb.READERS[reader][0] if reader in sb.READERS else "ctrl.txt"

        now = {r.reader for r in new.recipes.values()}
        for reader in {r.reader for r in old.recipes.values()} - now:
            if where(reader) == file and reader in f:
                f.remove(reader)
                done.append(f"{reader} taken out")
        for reader in sorted(now):
            if where(reader) != file:
                continue
            if (f.value(reader) or 0) != 1:
                f.set(reader, [1])
                done.append(f"{reader} 1")
            if reader == "B 230" and NHFLOW_MATERIAL not in f:
                f.add(NHFLOW_MATERIAL, list(DEFAULT_MATERIAL))
                done.append(f"{NHFLOW_MATERIAL} (the material)")
            placing = [c for c in sb.PLACING[reader] if c in f]
            if reader == sb.HULL_READER and placing:
                hulls = {p.name for p in Path(folder).glob("floating*.stl") if sb.is_target(p.name)}
                others = sorted(hulls - set(new.recipes))
                if others:  # (one command for all hulls: the others need it)
                    raise ValueError(
                        f"{', '.join(placing)} in ctrl.txt place every hull, {', '.join(others)} "
                        "too: a hull built here is in its place already. Take them out first"
                    )
            for code in placing:
                f.remove(code)
                done.append(f"{code} taken out")

    # ------------------------------------------------------------- one part
    def _recipe(self, case: str | None, file: str):
        """(solids, the recipe of ``file``), a copy to change."""
        from lagoonviz.core import solid_builder as sb

        solids = (self.solids(case) or sb.Solids()).copy()
        if file not in solids.recipes:
            solids.recipes[file] = sb.Recipe([], sb.HULL_READER if file != sb.SOLID else "S 1")
            solids = sb.Solids(solids.recipes)  # (checks the name)
        return solids, solids.recipes[file]

    def _part_at(self, recipe, index: int, file: str):
        if not 0 <= index < len(recipe.parts):
            raise ValueError(f"{file} has no part {index}")
        return recipe.parts[index]

    def solid_part_default(self, shape: str, case: str | None = None, area=None):
        """A part of usual size in a case (:func:`~lagoonviz.core.solid_builder.
        default_part`): from the bed to the domain's top (for NHFLOW's σ-grid, half the
        water depth above the still water), over a plan ``area`` when one is given. A
        template takes its levels from the still water (F 60)."""
        from lagoonviz.core import solid_builder as sb

        setup = self.data.case_setup(self._case_id(case), create=True)
        # (a box of the set-up knows the heights)
        box = self.structure_default("S 10", case)
        domain = setup.domain if setup is not None and setup.domain is not None else box
        two_d = bool(setup is not None and setup.two_d)
        ctrl = self.input_file("ctrl.txt", self._case_id(case))
        water = ctrl.value("F 60") if ctrl is not None else None
        return sb.default_part(shape, [*domain[:4], *box[4:6]], two_d, area, water)

    def solid_part_placed(
        self,
        shape: str,
        operation: str = "add",
        file: str = "solid.stl",
        case: str | None = None,
        target: int | None = None,
    ):
        """A part of usual size where one would put it: an added one beside those that are
        there, one that is cut out through the middle of part ``target`` (default: of the
        whole). Returns (the part, whether it stands free of the others)."""
        from lagoonviz.core import solid_builder as sb

        folder = self.data.case_folder(self._case_id(case))
        recipe = (self.solids(case) or sb.Solids()).recipes.get(file)
        whole = sb.built(recipe, folder) if recipe is not None and recipe.parts else None
        if whole is None:
            return self.solid_part_default(shape, case).changed(operation=operation), True
        setup = self.data.case_setup(self._case_id(case), create=True)
        if operation == "add":
            part = self.solid_part_default(shape, case)
            domain = setup.domain if setup is not None and setup.domain is not None else None
            stand = [
                corners
                for one, corners in zip(recipe.parts, whole.parts, strict=True)
                if one.operation == "add"  # (a hole takes no room)
            ]
            return sb.beside(part, stand, domain or whole.box[::3], folder)
        if target is not None and 0 <= target < len(whole.parts):
            points = whole.parts[target].reshape(-1, 3)
            (x0, y0, z0), (x1, y1, z1) = points.min(0).tolist(), points.max(0).tolist()
        else:
            x0, y0, z0, x1, y1, z1 = whole.box
        two_d = bool(setup is not None and setup.two_d)
        dx, dy = x1 - x0, 0.0 if two_d else y1 - y0
        if shape == "pipe":  # (lengthways through it)
            area = (x0 - 0.1 * dx, x1 + 0.1 * dx, y0 + 0.25 * dy, y1 - 0.25 * dy)
        else:
            area = (x0 + 0.25 * dx, x1 - 0.25 * dx, y0 + 0.25 * dy, y1 - 0.25 * dy)
        part = sb.default_part(shape, (x0, x1, y0, y1, z0, z1), two_d, area, z1)
        return part.changed(operation=operation), True

    def add_solid_part(
        self,
        shape: str,
        values=None,
        operation: str = "add",
        file: str = "solid.stl",
        case: str | None = None,
        **options,
    ) -> int:
        """One more part of a built solid, one undo step: ``shape`` "box", "cylinder",
        "cone", "pipe", "sphere", "wedge_x", "wedge_y", "outline", "profile" or "stl",
        or a whole structure, "ogee", "lock", "culvert", "caisson", "monopile" or "hull",
        with its ``values`` (default: :meth:`solid_part_default`), ``operation`` "add",
        "subtract" or "intersect", ``file`` the STL it is a part of (solid.stl,
        floating.stl, floating-1.stl ...); ``options``: ``name``, ``turn``, ``move``,
        ``copies`` and ``step``. Returns the part's index."""
        from lagoonviz.core import solid_builder as sb

        solids, recipe = self._recipe(case, file)
        if values is None:
            part = self.solid_part_default(shape, case).changed(operation=operation, **options)
        else:
            part = sb.Part(shape, dict(values), operation, **options)
        recipe.parts.append(part)
        words = f"{shape!r}, {part.to_dict()['values']!r}, {operation!r}"
        if file != sb.SOLID:
            words += f", file={file!r}"
        words += "".join(f", {k}={v!r}" for k, v in options.items())
        self._put_solids(case, solids, f"session.add_solid_part({words}", f"Add {part.title}")
        return len(recipe.parts) - 1

    def change_solid_part(
        self, index: int, file: str = "solid.stl", case: str | None = None, **changes
    ) -> None:
        """Change a part of a built solid: ``values`` (only those that change),
        ``operation``, ``name``, ``turn``, ``move``, ``copies``, ``step``."""
        solids, recipe = self._recipe(case, file)
        old = self._part_at(recipe, index, file)
        new = old.changed(**changes)
        if new == old:
            return
        recipe.parts[index] = new
        words = f"{int(index)}" + (f", file={file!r}" if file != "solid.stl" else "")
        words += "".join(f", {k}={v!r}" for k, v in changes.items())
        self._put_solids(case, solids, f"session.change_solid_part({words}", f"Change {new.title}")

    def remove_solid_part(
        self, index: int, file: str = "solid.stl", case: str | None = None
    ) -> None:
        """Take a part out of a built solid (the last one: the solid with it)."""
        solids, recipe = self._recipe(case, file)
        part = self._part_at(recipe, index, file)
        del recipe.parts[index]
        words = f"{int(index)}" + (f", file={file!r}" if file != "solid.stl" else "")
        self._put_solids(case, solids, f"session.remove_solid_part({words}", f"Remove {part.title}")

    def move_solid_part(
        self, index: int, to: int, file: str = "solid.stl", case: str | None = None
    ) -> None:
        """Put a part at another place of the list: the parts are added, subtracted and
        intersected in its order."""
        solids, recipe = self._recipe(case, file)
        part = self._part_at(recipe, index, file)
        self._part_at(recipe, to, file)
        recipe.parts.insert(to, recipe.parts.pop(index))
        words = f"{int(index)}, {int(to)}" + (f", file={file!r}" if file != "solid.stl" else "")
        self._put_solids(case, solids, f"session.move_solid_part({words}", f"Move {part.title}")

    def take_solid_part_apart(
        self, index: int, file: str = "solid.stl", case: str | None = None
    ) -> int:
        """A template (an ogee weir, a lock, ...) as the ordinary parts it is put together
        from, in its place of the list, to change each by itself. The solid stays as it
        is; where it would not, ValueError. Returns how many parts it became."""
        from lagoonviz.core import solid_builder as sb

        solids, recipe = self._recipe(case, file)
        part = self._part_at(recipe, index, file)
        pieces = part.pieces()
        if part.operation != "add" or any(part.turn) or part.copies > 1:
            raise ValueError(
                f"{part.title}: only one that is added, not turned and not copied can be "
                "taken apart"
            )
        folder = self.data.case_folder(self._case_id(case))
        before = sb.built(recipe, folder).volume
        recipe.parts[index : index + 1] = pieces
        if abs(sb.built(recipe, folder).volume - before) > 1e-9 * before:
            raise ValueError(
                f"{part.title}: what it cuts out would go through the parts before it too; "
                "move it to the top of the list first"
            )
        words = f"{int(index)}" + (f", file={file!r}" if file != "solid.stl" else "")
        self._put_solids(
            case,
            solids,
            f"session.take_solid_part_apart({words}",
            f"Take {part.title} apart",
        )
        return len(pieces)

    def set_solid_reader(self, reader: str, case: str | None = None) -> list[str]:
        """What reads solid.stl: "S 1" (DIVEMesh, every module), "A 590" (NHFLOW, direct
        forcing) or "B 230" (NHFLOW, porous). The one before is switched off."""
        from lagoonviz.core import solid_builder as sb

        solids, recipe = self._recipe(case, sb.SOLID)
        if reader not in sb.READERS:
            raise ValueError(f"{reader!r} does not read solid.stl ({', '.join(sb.READERS)})")
        if not recipe.parts:
            raise ValueError("no solid.stl built here yet")
        recipe.reader = reader
        return self._put_solids(
            case, solids, f"session.set_solid_reader({reader!r}", f"solid.stl read by {reader}"
        )

    # ------------------------------------------------------------- other STLs
    def import_solid_part(
        self,
        path: str | Path,
        operation: str = "add",
        file: str = "solid.stl",
        case: str | None = None,
    ) -> int:
        """An STL file from anywhere (ASCII or binary) as a part of a built solid: copied
        into the case folder as ASCII, its overlaps joined. ValueError when its surface
        is not closed. Returns the part's index."""
        from lagoonviz.core import solid_builder as sb
        from lagoonviz.core.data.divemesh import read_stl

        source = Path(path).expanduser()
        solid = sb.joined(read_stl(source), source.name)
        solids, recipe = self._recipe(case, file)
        name, copy = self._part_file(case, source.stem, sb._corners(solid))
        part = sb.Part("stl", {"file": name}, operation, source.stem)
        recipe.parts.append(part)
        words = f"{str(path)!r}, {operation!r}" + (f", file={file!r}" if file != sb.SOLID else "")
        self._put_with_file(
            case, solids, copy, f"session.import_solid_part({words}", f"Import {source.name}"
        )
        return len(recipe.parts) - 1

    def start_solid_from_file(self, file: str = "solid.stl", case: str | None = None) -> None:
        """Go on with an STL of the case that was made elsewhere: placed as the input
        files place it, it becomes the first part of a built solid (its own file is kept
        as ``<name>-part.stl``)."""
        from lagoonviz.core import solid_builder as sb

        case_id = self._case_id(case)
        folder = Path(self.data.case_folder(case_id))
        solids, recipe = self._recipe(case, file)
        if recipe.parts or sb.made_here(folder / file):
            raise ValueError(f"{file} was built here already")
        if not (folder / file).is_file():
            raise ValueError(f"{file}: not in the case folder")
        corners, reader = self._placed_stl(case_id, folder, file)
        recipe.reader = reader
        solid = sb.joined(corners, file)
        name, copy = self._part_file(case, Path(file).stem + "-part", sb._corners(solid))
        recipe.parts.append(sb.Part("stl", {"file": name}, name="as it was"))
        self._put_with_file(
            case,
            solids,
            copy,
            f"session.start_solid_from_file({file!r}",
            f"Start from {file}",
            instead=file,
        )

    def _placed_stl(self, case_id: str, folder: Path, file: str):
        """An STL of the case where the input files (as edited) put it, what reads it."""
        import math

        import numpy as np

        from lagoonviz.core import solid_builder as sb
        from lagoonviz.core.data.divemesh import read_stl
        from lagoonviz.core.data.forcing import place_stl

        corners = read_stl(folder / file)
        ctrl = self.input_file("ctrl.txt", case_id)
        control = self.input_file("control.txt", case_id)
        if file != sb.SOLID:
            reader = sb.HULL_READER
        else:
            on = [c for c in ("A 590", "B 230") if (ctrl.value(c) or 0) == 1]
            meshed = (control.value("S 1") or 0) == 1
            if len(on) + meshed > 1:
                raise ValueError(
                    f"{file} is read by {', '.join((['S 1'] if meshed else []) + on)}: "
                    "leave one of them on first"
                )
            reader = on[0] if on else "S 1"
        if reader == "S 1":
            corners = corners * float(control.value("S 4", 1.0))
            shift = control.values("S 7") or []
            if len(shift) >= 3:
                corners = corners + np.asarray(shift[:3], float)
            a = math.radians(float(control.value("S 8", 0.0)))
            turn = np.array(
                [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
            )
            return corners @ turn.T, reader
        # (X 181 - X 183 are to a hull what A 591 - A 593 are to solid.stl)
        placing = {
            to: list(ctrl.values(code) or [])
            for to, code in zip(("A 591", "A 592", "A 593"), sb.PLACING[reader], strict=True)
        }
        return place_stl(corners, placing), reader

    def _part_file(self, case, stem: str, corners):
        """A name free in the case folder for a part's STL, and the command that writes it."""
        from lagoonviz.core import solid_builder as sb

        case_id = self._case_id(case)
        folder = Path(self.data.case_folder(case_id))
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem) or "part"
        name, n = f"{stem}.stl", 1
        while sb.is_target(name) or (folder / name).exists():
            n += 1
            name = f"{stem}-part{n}.stl"
        return name, self._case_file(case_id, name, sb.stl_text(corners, stem), "", name)

    def _put_with_file(self, case, solids, copy, script: str, label: str, instead: str = ""):
        """As :meth:`_put_solids`, with a part's STL written first (building reads it);
        nothing stays when it fails. ``instead``: the file it takes the place of."""
        path = copy.path
        refuse_to_write(path)
        path.write_text(copy.after, encoding="utf-8")
        before = None
        copy._read = True  # (there was none before)
        try:
            if instead:
                before = path.parent / instead
                kept = self._case_file(self._case_id(case), instead, None, "", instead)
                kept.before, kept._read = before.read_bytes(), True
                self._put_solids(case, solids, script, label, more=[copy, kept])
            else:
                self._put_solids(case, solids, script, label, more=[copy])
        except Exception:
            path.unlink(missing_ok=True)
            raise
