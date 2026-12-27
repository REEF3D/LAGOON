# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Hydraulic structures, vegetation, water quality and mud, subgrid bathymetry: the
files REEF3D reads beside ctrl.txt (``core.block_files``, ``core.subgrid``)."""

from __future__ import annotations

from lagoonviz.core.commands import Batch


class BlockFilesPart:
    """A part of :class:`Session` (module doc)."""

    def block_file(self, file: str, case: str | None = None):
        """A case's ``structures.dat``, ``vegetation.dat`` or ``transport.dat`` as a
        :class:`lagoonviz.core.block_files.BlockFile`; None: it has none."""
        from lagoonviz.core.block_files import BlockFile

        folder = self.data.case_folder(self._case_id(case))
        return BlockFile.read(folder, file) if folder is not None else None

    def set_block_file(self, file: str, content, case: str | None = None, label="") -> list[str]:
        """Give a case its ``file`` (a BlockFile or its text; None or one without blocks
        removes it): written at once, and the command of ctrl.txt that makes REEF3D
        read it (A 238, A 239, A 245) set or taken out with it, one undo step. Hydraulic
        structures need the semi-implicit, hydrostatic step: A 210 11 and A 220 0 are set
        when the case has another one. Returns the commands set, for the user."""
        from lagoonviz.core import block_files as bf

        if file not in bf.KINDS:
            raise ValueError(f"unknown file {file!r}: one of {', '.join(bf.KINDS)}")
        if isinstance(content, str):
            content = bf.BlockFile.parse(content, file)
        text = content.text() if content is not None and content.blocks else None
        case_id = self._case_id(case)
        script = f"session.set_block_file({file!r}, {text!r}" + (
            f", case={case!r})" if case else ")"
        )
        label = label or (f"Change {file}" if text is not None else f"Remove {file}")
        old = self.block_file(file, case_id)
        commands = []
        if (old.text() if old is not None else None) != text:
            commands.append(self._case_file(case_id, file, text, script, label))
        done: list[str] = []

        def switch(f):
            code = bf.SWITCHES[file]
            if text is None:
                if code in f:
                    f.remove(code)
                return
            if not (f.value(code) or 0) > 0:
                f.set(code, [1])
                done.append(f"{code} 1")
            if file == bf.STRUCTURES:
                done.extend(self._semi_implicit(f))

        if self.input_file("ctrl.txt", case_id) is not None:
            edit = self._input_edit("ctrl.txt", case_id, switch, "", label)
            if edit is not None:
                commands.append(edit)
        if commands:
            self.stack.execute(
                commands[0]
                if len(commands) == 1 and text is not None and old is not None
                else Batch(commands, script, label)
            )
        return done

    @staticmethod
    def _semi_implicit(f) -> list[str]:
        """SFLOW's semi-implicit, hydrostatic step in ctrl.txt; what was set."""
        done = []
        if int(f.value("A 210") or 0) not in (11, 12, 13):
            f.set("A 210", [11])
            done.append("A 210 11")
        if "A 220" not in f or (f.value("A 220") or 0) != 0:
            f.set("A 220", [0])
            done.append("A 220 0")
        return done

    def make_subgrid(self, cell: float | None = None, case: str | None = None):
        """``subgrid-topo.asc`` from the case's geo.dat on cells of ``cell`` metres
        (default: the spacing of geo.dat's points), and A 237 1 with the semi-implicit
        step in ctrl.txt: the bed inside the cells of SFLOW. Returns
        (:class:`lagoonviz.core.subgrid.Raster`, commands set)."""
        from lagoonviz.core import subgrid

        case_id = self._case_id(case)
        setup = self.data.case_setup(case_id, create=True)
        if setup is None or setup.domain is None:
            raise ValueError("the case has no domain yet (B 10)")
        raster = subgrid.from_setup(setup, cell)
        script = f"session.make_subgrid({raster.cell!r}" + (f", case={case!r})" if case else ")")
        label = "Subgrid bathymetry"
        done: list[str] = []

        def switch(f):
            if not (f.value("A 237") or 0) > 0:
                f.set("A 237", [1])
                done.append("A 237 1")
            done.extend(self._semi_implicit(f))

        commands = [self._case_file(case_id, subgrid.FILE, raster.text(), script, label)]
        edit = self._input_edit("ctrl.txt", case_id, switch, "", label)
        if edit is not None:
            commands.append(edit)
        self.stack.execute(Batch(commands, script, label))
        return raster, done
