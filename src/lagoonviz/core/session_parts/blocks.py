# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Multi-block grids."""

from __future__ import annotations

from pathlib import Path

from lagoonviz.core.commands import AddItem, Batch, RemoveItem, WriteCaseFile
from lagoonviz.core.session_parts.common import _g54, _open_edges


class BlocksPart:
    """A part of :class:`Session` (module doc)."""

    def _replaying_multiblock(self, properties: dict) -> bool:
        """An item of blocks there are already (added by itself): just the item."""
        try:
            case_id = self._case_id(properties.get("case") or None)
        except ValueError:
            return True
        return self.multiblock(case_id) is not None and not self._multiblock_items(case_id)

    # ------------------------------------------------------------- multi-block grid
    def multiblock(self, case: str | None = None):
        """A case's multi-block grid (:class:`lagoonviz.core.multiblock.Topology`, from
        its blocks.json) or None."""
        setup = self.data.case_setup(self._case_id(case))
        return setup.multiblock if setup is not None else None

    def _multiblock_of(self, case_id: str):
        current = self.multiblock(case_id)
        if current is None:
            raise ValueError(f"{case_id}: no multi-block grid yet (start_multiblock)")
        return current

    def _multiblock_items(self, case_id: str) -> list[str]:
        """The "Multi-block grid" items of a case."""
        found = []
        for item in self.scene:
            if item.kind != "multiblock":
                continue
            owner = self.data.case_item(item.id)
            if owner is not None and owner.id == case_id:
                found.append(item.id)
        return found

    def _put_multiblock(self, case: str | None, topology, script: str, label: str) -> None:
        from lagoonviz.core import multiblock as mb

        case_id = self._case_id(case)
        if topology is not None:
            topology.check_size()  # a grid too large: said, not made
        text = topology.text() if topology is not None else None
        current = self.multiblock(case_id)
        if (current.text() if current is not None else None) == text:
            return
        if case:
            script += ("" if script.endswith("(") else ", ") + f"case={case!r}"
        script += ")"
        commands = [self._case_file(case_id, mb.FILE, text, script, label)]
        items = self._multiblock_items(case_id)
        if topology is not None and not items:  # the grid is an item of the scene
            commands.append(AddItem("multiblock", None, {"case": case_id}))
        elif topology is None:
            commands += [RemoveItem(i) for i in items]
        self.stack.execute(commands[0] if len(commands) == 1 else Batch(commands, script, label))

    def _change_multiblock(self, case, change, script: str, label: str) -> None:
        current = self._multiblock_of(self._case_id(case))
        self._put_multiblock(case, change(current), script, label)

    def set_multiblock(self, topology, case: str | None = None) -> None:
        """Give a case a multi-block grid (a Topology or its dict as in blocks.json;
        None removes it). Written to blocks.json at once; one undo step."""
        from lagoonviz.core import multiblock as mb

        if isinstance(topology, dict):
            topology = mb.Topology.from_dict(topology)
        data = topology.to_dict() if topology is not None else None
        self._put_multiblock(case, topology, f"session.set_multiblock({data!r}", "Set blocks")

    def add_multiblock(self, case: str | None = None) -> str:
        """A "Multi-block grid" item: the case's blocks, started first if it has none
        (from its river corridor, else one block over the domain). Returns its id."""
        case_id = self._case_id(case)
        if self.multiblock(case_id) is None:
            if self.corridor(case_id) is not None:
                self.multiblock_from_corridor(case=case)
            else:
                self.start_multiblock(case=case)
        items = self._multiblock_items(case_id)
        if items:
            return items[0]
        return self.add_item("multiblock", case=case_id)

    def start_multiblock(self, area=None, cells=None, case: str | None = None) -> None:
        """One block over a plan area (x0, x1, y0, y1; default the domain), i along x,
        ``cells`` (ni, nj) (default: about 40 along the longer side, square cells)."""
        from lagoonviz.core import multiblock as mb

        case_id = self._case_id(case)
        given = area
        if area is None:
            setup = self.data.case_setup(case_id, create=True)
            domain = setup.domain if setup is not None else None
            if domain is None:
                raise ValueError("no domain yet: give the area of the block")
            area = domain[:4]
        area = [round(float(v), 6) for v in area]
        if cells is None:
            lx, ly = abs(area[1] - area[0]), abs(area[3] - area[2])
            step = max(lx, ly) / 40.0 or 1.0
            cells = (max(4, round(lx / step)), max(4, round(ly / step)))
        cells = (int(cells[0]), int(cells[1]))
        script = "session.start_multiblock(" + (f"{area!r}, " if given is not None else "")
        script += f"cells={cells!r}"
        self._put_multiblock(case, mb.from_box(area, cells), script, "Start blocks")

    def multiblock_from_corridor(self, case: str | None = None) -> None:
        """The case's river corridor as block 0 of a multi-block grid (its banks the
        j faces, its ends the i faces; cells and smoothing of its grid)."""
        from lagoonviz.core import multiblock as mb

        case_id = self._case_id(case)
        made = mb.from_corridor(self._corridor_of(case_id))
        script = "session.multiblock_from_corridor("
        self._put_multiblock(case, made, script, "Blocks from corridor")

    def move_block_vertex(self, name: str, x: float, y: float, case: str | None = None) -> None:
        """Move a corner (vertex) of the blocks: every edge from it follows; an edge
        that follows the water is laid along it again (the corner onto it)."""
        script = f"session.move_block_vertex({name!r}, {float(x)!r}, {float(y)!r}"
        case_id = self._case_id(case)

        def change(t):
            moved = t.moved_vertex(name, x, y)
            for edge, e in t.edges.items():
                if e.water and name in (e.start, e.end):
                    moved = self._lay_along_water(moved, edge, case_id, **e.water)
            return moved

        self._change_multiblock(case, change, script, "Move block corner")

    def water_level(self, case: str | None = None) -> float:
        """The still water level of a case: F 60 of its ctrl.txt, else 0."""
        try:
            return float(self.input_file("ctrl.txt", self._case_id(case)).value("F 60", 0.0))
        except ValueError:
            return 0.0

    def _lay_along_water(
        self,
        topology,
        edge: str,
        case_id: str,
        margin: float = 0.0,
        radius: float = 0.0,
        level: float | None = None,
        corners: bool = True,
    ):
        from lagoonviz.core import waterline

        setup = self.data.case_setup(case_id)
        if setup is None or not (setup.path / "geo.dat").is_file():
            raise ValueError("following the water needs the bed: geo.dat in the case folder")
        points = setup.geo_points(limit=10**9)
        if level is None:
            level = self.water_level(case_id)
        e = topology.edges[edge]
        found = waterline.waterline(
            points,
            e.line(topology.vertices),
            float(level),
            float(margin),
            float(radius),
            corners=bool(corners),
        )
        water = {"margin": float(margin), "radius": float(radius)}
        if not corners:
            water["corners"] = False
        if level is not None and float(level) != self.water_level(case_id):
            water["level"] = float(level)
        length = float(waterline.curvi.lengths(found.line)[-1])
        count = int(min(max(round(2.0 * length / max(radius, 1e-9)) + 1, 3), 200))
        return topology.followed(edge, found.line, water, points=count)

    def follow_water(
        self,
        edge: str,
        margin: float = 0.0,
        radius: float = 0.0,
        level: float | None = None,
        corners: bool = True,
        case: str | None = None,
    ) -> None:
        """Lay an edge along the water (:mod:`lagoonviz.core.waterline`): on land
        ``margin`` m from the water below ``level`` (default F 60), bending no
        tighter than ``radius`` m, between the points of the shore nearest its two
        corners (they move there; ``corners`` False: they stay, the edge joining the
        shore from them), the way round nearer to where it is now. Needs geo.dat.
        Moving one of its corners later lays it again."""
        case_id = self._case_id(case)
        script = (
            f"session.follow_water({edge!r}, margin={float(margin)!r}, radius={float(radius)!r}"
        )
        if level is not None:
            script += f", level={float(level)!r}"
        if not corners:
            script += ", corners=False"
        self._change_multiblock(
            case,
            lambda t: self._lay_along_water(t, edge, case_id, margin, radius, level, corners),
            script,
            "Follow the water",
        )

    def set_block_spacing(
        self,
        edge: str,
        start: float | None,
        end: float | None = None,
        largest: float | None = None,
        growth: float | None = None,
        across: bool = True,
        case: str | None = None,
    ) -> None:
        """Space an edge's nodes by the cells at its ends (m; ``end`` default
        ``start``), growing evenly from one to the other, or, with a ``largest``
        cell, by ``growth`` from each end up to it; its cells follow from its length
        (and go on across the blocks). ``across``: the edges across the blocks from it
        without a spacing get it too. ``start`` None: no spacing."""
        spacing = None
        if start is not None:
            spacing = {"start": float(start), "end": float(end if end is not None else start)}
            if largest:
                spacing["max"] = float(largest)
                spacing["growth"] = float(growth or 1.1)
        words = f"{edge!r}, {start!r}"
        if start is not None:
            words += f", {spacing['end']!r}"
            if largest:
                words += f", largest={float(largest)!r}, growth={spacing['growth']!r}"
        if not across:
            words += ", across=False"
        self._change_multiblock(
            case,
            lambda t: t.with_spacing(edge, spacing, across),
            f"session.set_block_spacing({words}",
            "Space block edge",
        )

    def attach_river(
        self,
        edge: str,
        line=None,
        cells: int | None = None,
        width: float | None = None,
        step: float | None = None,
        discharge: float | None = None,
        case: str | None = None,
    ) -> None:
        """A river block on a part of an edge on the outline
        (:meth:`~lagoonviz.core.multiblock.Topology.attached_river`): along ``line``
        (upstream first; default the river drawn on the map, else the corridor's
        line), ``cells`` of the edge's cells wide (or about ``width`` m), cells about
        ``step`` m long, the ``discharge`` (m3/s) in at its upstream face."""
        case_id = self._case_id(case)
        given = line
        if line is None:
            line = self.river_line(case_id)
            if line is None:
                corridor = self.corridor(case_id)
                line = corridor.centreline() if corridor is not None else None
        if line is None:
            raise ValueError("draw the river first (River tab: Draw the river), or give its line")
        words = [repr(edge)]
        if given is not None:
            words.append(repr([[round(float(a), 3), round(float(b), 3)] for a, b in given]))
        for key, value in (("cells", cells), ("width", width), ("step", step)):
            if value is not None:
                words.append(f"{key}={value!r}")
        if discharge is not None:
            words.append(f"discharge={float(discharge)!r}")
        self._change_multiblock(
            case,
            lambda t: t.attached_river(edge, line, cells, width, step, discharge),
            "session.attach_river(" + ", ".join(words),
            "Attach river",
        )

    def processes(self, case: str | None = None) -> int:
        """The processes a case runs on: M 10 of ctrl.txt (else control.txt), else 1."""
        case_id = self._case_id(case)
        for file in ("ctrl.txt", "control.txt"):
            try:
                value = self.input_file(file, case_id).value("M 10")
            except ValueError:
                value = None
            if value:
                return max(int(value), 1)
        return 1

    def multiblock_balance(self, processes: int | None = None, case: str | None = None):
        """How the processes share the blocks' cells (:class:`~lagoonviz.core.
        multiblock.Balance`; default M 10's processes)."""
        from lagoonviz.core import multiblock as mb

        case_id = self._case_id(case)
        n = int(processes) if processes else self.processes(case_id)
        return mb.balance(self._multiblock_of(case_id), n)

    def balance_blocks(self, processes: int | None = None, case: str | None = None) -> None:
        """Cut the blocks 1.. into pieces so that the processes (default M 10) get about
        as many cells each (REEF3D puts each piece on one process, block 0 over all)."""
        from lagoonviz.core import multiblock as mb

        case_id = self._case_id(case)
        n = int(processes) if processes else self.processes(case_id)
        script = "session.balance_blocks(" + (f"{int(processes)}" if processes else "")
        self._change_multiblock(case, lambda t: mb.balanced(t, n), script, "Balance blocks")

    def fit_block_cells(self, case: str | None = None) -> None:
        """The cells of every edge with a spacing from its length as it is now (after
        corners were moved), carried across the blocks."""
        self._change_multiblock(
            case, lambda t: t.fitted_cells(), "session.fit_block_cells(", "Cells from spacing"
        )

    def import_blocks(
        self, path: str | Path | None = None, smoothing: int = 2000, case: str | None = None
    ) -> int:
        """A blocks.dat made elsewhere (default: the case's) as the case's blocks:
        their faces as edges of their own nodes, the interfaces where faces share
        nodes, the boundaries from control.txt (C 11 - C 14) and ctrl.txt (G 54),
        ``smoothing`` sweeps inside each block. Without geo.dat the nodes' bed is
        written as geo.dat, so Make grid gives it back. One undo step; returns the
        number of blocks."""
        import numpy as np

        from lagoonviz.core import multiblock as mb

        case_id = self._case_id(case)
        setup = self.data.case_setup(case_id, create=True)
        if setup is None:
            raise ValueError(f"{case_id}: no case folder")
        source = Path(path) if path else setup.path / mb.GRID_FILE
        nodes = mb.read_blocks(source)
        if not nodes:
            raise ValueError(f"{source}: not a blocks.dat (or no blocks in it)")
        bcs = mb.bcs_from_inputs(
            self.input_file("control.txt", case_id), self.input_file("ctrl.txt", case_id)
        )
        topology = mb.from_blocks(nodes, bcs=bcs, smoothing=int(smoothing))
        script = "session.import_blocks(" + (f"{str(path)!r}, " if path else "")
        script += f"smoothing={int(smoothing)}" + (f", case={case!r})" if case else ")")
        commands = [self._case_file(case_id, mb.FILE, topology.text(), script, "Import blocks")]
        geo = setup.path / "geo.dat"
        if not geo.is_file():
            rows = np.vstack(
                [np.column_stack([x.ravel(), y.ravel(), z.ravel()]) for x, y, z in nodes]
            )
            text = "\n".join(f"{a:.10g} {b:.10g} {c:.6g}" for a, b, c in rows) + "\n"
            commands.append(WriteCaseFile(geo, case_id, text, "", "geo.dat", setup.geo_changed))
        if not self._multiblock_items(case_id):
            commands.append(AddItem("multiblock", None, {"case": case_id}))
        self.stack.execute(Batch(commands, script, "Import blocks"))
        return len(nodes)

    def move_block_point(
        self, edge: str, index: int, x: float, y: float, case: str | None = None
    ) -> None:
        """Move a point that shapes an edge (index 0: the first after its start)."""
        script = f"session.move_block_point({edge!r}, {int(index)}, {float(x)!r}, {float(y)!r}"
        self._change_multiblock(
            case, lambda t: t.moved_point(edge, int(index), x, y), script, "Move edge point"
        )

    def set_block_edge(self, edge: str, case: str | None = None, **options) -> None:
        """Change an edge: ``cells`` (carried on to the opposite faces of the blocks),
        ``curve`` ("straight", "through", "bspline"), ``ratio`` (last cell / first)."""
        words = ", ".join(f"{k}={v!r}" for k, v in options.items())
        script = f"session.set_block_edge({edge!r}" + (f", {words}" if words else "")
        self._change_multiblock(
            case, lambda t: t.with_edge(edge, **options), script, "Change block edge"
        )

    def set_block_face(
        self, block: int, face: str, kind: str, value: float | None = None, case: str | None = None
    ) -> None:
        """The boundary of a face without an interface: "wall", "inflow" (a discharge
        in m3/s) or "outflow" (a water level in m)."""
        script = f"session.set_block_face({int(block)}, {face!r}, {kind!r}"
        if value is not None:
            script += f", {float(value)!r}"
        self._change_multiblock(
            case,
            lambda t: t.with_bc(int(block), face, kind, value),
            script,
            "Set block boundary",
        )

    def set_block_options(self, block: int, case: str | None = None, **options) -> None:
        """Change a block: ``name``, ``smoothing`` (Winslow sweeps)."""
        words = ", ".join(f"{k}={v!r}" for k, v in options.items())
        script = f"session.set_block_options({int(block)}" + (f", {words}" if words else "")
        self._change_multiblock(
            case, lambda t: t.with_block(int(block), **options), script, "Change block"
        )

    def extrude_block(
        self, edge: str, length: float, cells: int = 10, case: str | None = None
    ) -> None:
        """One more block outside a boundary edge, ``length`` m deep, ``cells`` cells."""
        script = f"session.extrude_block({edge!r}, {float(length)!r}, cells={int(cells)}"
        self._change_multiblock(
            case, lambda t: t.extruded(edge, length, int(cells)), script, "Add block"
        )

    def split_block_edge(self, edge: str, x: float, y: float, case: str | None = None) -> None:
        """Cut an edge in two at its node nearest to (x, y) (a block then meets only
        one part, e.g. a river entering a harbour)."""
        script = f"session.split_block_edge({edge!r}, {float(x)!r}, {float(y)!r}"
        self._change_multiblock(case, lambda t: t.split_edge(edge, x, y), script, "Cut block edge")

    def add_block(self, area, cells=(10, 10), case: str | None = None) -> None:
        """One more block over a rectangle (x0, x1, y0, y1), with its own edges."""
        area = [round(float(v), 6) for v in area]
        cells = (int(cells[0]), int(cells[1]))
        script = f"session.add_block({area!r}, cells={cells!r}"
        self._change_multiblock(case, lambda t: t.added_box(area, cells), script, "Add block")

    def remove_block(self, block: int, case: str | None = None) -> None:
        """Take a block out (with the edges and corners only it used)."""
        script = f"session.remove_block({int(block)}"
        self._change_multiblock(case, lambda t: t.removed_block(int(block)), script, "Remove block")

    def make_native_block(self, block: int, case: str | None = None) -> None:
        """Make a block block 0, the grid of the run (DIVEMesh's box)."""
        script = f"session.make_native_block({int(block)}"
        self._change_multiblock(case, lambda t: t.with_native(int(block)), script, "Block 0")

    def scale_multiblock(self, factor: float, case: str | None = None) -> None:
        """Every edge with ``factor`` times its cells (2: twice as fine)."""
        script = f"session.scale_multiblock({float(factor)!r}"
        self._change_multiblock(case, lambda t: t.scaled(float(factor)), script, "Scale blocks")

    def remove_multiblock(self, case: str | None = None) -> None:
        """Remove a case's blocks.json (blocks.dat and the input files stay)."""
        self._put_multiblock(case, None, "session.remove_multiblock(", "Remove blocks")

    def multiblock_check(self, case: str | None = None):
        """What DIVEMesh and REEF3D would say about the blocks: (issues, quality)
        (:func:`lagoonviz.core.multiblock.check`, :func:`~lagoonviz.core.multiblock.quality`)."""
        from lagoonviz.core import multiblock as mb

        topology = self._multiblock_of(self._case_id(case))
        issues = mb.check(topology)
        quality = None if any(i.level == "error" for i in issues) else mb.quality(topology)
        return issues, quality

    def make_multiblock_grid(self, case: str | None = None):
        """Write the blocks as blocks.dat and set the case up for them, one undo step:
        R 20 1 and the sides of block 0 (C 11 - C 14) in control.txt, its box (B 10's x
        and y; its heights and B 1 kept); G 50 1, the native in- and outflow (B 60 1,
        W 10, F 62) and the open faces of the other blocks (G 54) in ctrl.txt; blocks cut
        into pieces (for the processes) are written piece by piece, and the G 54 lines
        name the pieces. Refused while a rule is broken. Returns the grid's quality."""
        from lagoonviz.core import multiblock as mb

        case_id = self._case_id(case)
        topology = self._multiblock_of(case_id)
        issues = [i for i in mb.check(topology) if i.level == "error"]
        if issues:
            raise ValueError(
                "the blocks break a rule: "
                + issues[0].text
                + (f" (and {len(issues) - 1} more)" if len(issues) > 1 else "")
            )
        setup = self.data.case_setup(case_id)
        points = None
        if topology.bed == "geo" and setup is not None and (setup.path / "geo.dat").is_file():
            points = setup.geo_points(limit=10**9)
        nodes = []
        for _b, _k, x, y in topology.output():  # the pieces of cut blocks one by one
            nodes.append((x, y, mb.bed_heights(topology, x, y, points)))
        found = mb.settings(topology)
        control = self.input_file("control.txt", case_id)
        old = control.values("B 10") or [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        box = [*found.box, *(old + [0.0, 1.0])[4:6]]

        def divemesh(f):
            f.set("R 20", [1], kinds="int")
            f.set("B 10", box)
            if "B 1" not in f and "B 2" not in f:
                f.set("B 1", [mb.curvi.nice_step(found.spacing)])
            for code, kind in found.sides.items():
                f.set(code, [kind], kinds="int")

        def reef3d(f):
            f.set("G 50", [1], kinds="int")
            _g54(f, found.g54)
            if found.inflow is not None:
                f.set("B 60", [1], kinds="int")
                f.set("W 10", [found.inflow])
            if found.level is not None:
                f.set("F 62", [found.level])
            if found.tides:
                _open_edges(f, found.tides)

        commands = [self._case_file(case_id, mb.GRID_FILE, mb.blocks_text(nodes), "", "blocks.dat")]
        for file, change in (("ctrl.txt", reef3d), ("control.txt", divemesh)):
            command = self._input_edit(file, case_id, change, "", file)
            if command is not None:
                commands.append(command)
        script = "session.make_multiblock_grid(" + (f"case={case!r})" if case else ")")
        self.stack.execute(Batch(commands, script, "Make multi-block grid"))
        return mb.quality(topology)
