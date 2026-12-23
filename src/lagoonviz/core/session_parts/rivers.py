# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""River corridors: drawn, traced, carved, gridded."""

from __future__ import annotations

from pathlib import Path

from lagoonviz.core.commands import AddItem, Batch, RemoveItem, WriteCaseFile
from lagoonviz.core.session_parts.common import CARVE_BEFORE, _write_points


class RiversPart:
    """A part of :class:`Session` (module doc)."""

    def _replaying_corridor(self, properties: dict) -> bool:
        """An item of a corridor there is already (added by itself, e.g. by a script
        of an older session): just the item."""
        try:
            case_id = self._case_id(properties.get("case") or None)
        except ValueError:
            return True
        return self.corridor(case_id) is not None and not self._corridor_items(case_id)

    # ------------------------------------------------------------- river corridor
    def corridor(self, case: str | None = None):
        """A case's river corridor (:class:`lagoonviz.core.corridor.Corridor`, from its
        corridor.json) or None."""
        setup = self.data.case_setup(self._case_id(case))
        return setup.corridor if setup is not None else None

    def _case_file(self, case_id: str, name: str, text: str | None, script: str, label: str):
        folder = self.data.case_folder(case_id)
        if folder is None:
            raise ValueError(f"{case_id}: no case folder")
        setup = self.data.case_setup(case_id, create=True)

        def changed():
            if setup is not None:
                setup.files_changed()

        return WriteCaseFile(folder / name, case_id, text, script, label, changed)

    def set_corridor(self, corridor, case: str | None = None) -> None:
        """Give a case a river corridor (a Corridor or its dict as in corridor.json;
        None removes it). Written to corridor.json at once; one undo step."""
        from lagoonviz.core import corridor as corridors

        if isinstance(corridor, dict):
            corridor = corridors.Corridor.from_dict(corridor)
        data = corridor.to_dict() if corridor is not None else None
        self._put_corridor(case, corridor, f"session.set_corridor({data!r}", "Set river corridor")

    def _put_corridor(self, case: str | None, corridor, script: str, label: str) -> None:
        from lagoonviz.core import corridor as corridors

        case_id = self._case_id(case)
        if corridor is not None:
            corridor.check_size()  # a grid too large: said, not made
        text = corridor.text() if corridor is not None else None
        current = self.corridor(case_id)
        if (current.text() if current is not None else None) == text:
            return
        if case:
            script += ("" if script.endswith("(") else ", ") + f"case={case!r}"
        script += ")"
        commands = [self._case_file(case_id, corridors.FILE, text, script, label)]
        items = self._corridor_items(case_id)
        if corridor is not None and not items:  # the corridor is an item of the scene
            commands.append(AddItem("corridor", None, {"case": case_id}))
        elif corridor is None:
            commands += [RemoveItem(i) for i in items]
        self.stack.execute(commands[0] if len(commands) == 1 else Batch(commands, script, label))

    def _corridor_items(self, case_id: str) -> list[str]:
        """The "River corridor" items of a case."""
        found = []
        for item in self.scene:
            if item.kind != "corridor":
                continue
            owner = self.data.case_item(item.id)
            if owner is not None and owner.id == case_id:
                found.append(item.id)
        return found

    def add_corridor(self, case: str | None = None) -> str:
        """A "River corridor" item: the case's corridor, laid out first if it has
        none (along the thalweg with geo.dat, else straight along the domain).
        Returns the item's id."""
        case_id = self._case_id(case)
        if self.corridor(case_id) is None:
            setup = self.data.case_setup(case_id, create=True)
            if setup is not None and (setup.path / "geo.dat").is_file():
                self.auto_corridor(margin=5.0, case=case)
            else:
                self.start_corridor(case=case)
        items = self._corridor_items(case_id)
        if items:
            return items[0]
        return self.add_item("corridor", case=case_id)

    def reset_corridor(self, case: str | None = None) -> None:
        """Lay the corridor out again the way it was made (along the domain, over the
        area drawn, or along the thalweg with its margin): the dragged points are
        dropped, the grid's settings (cells, smoothing, curve, bed) kept."""
        from dataclasses import replace

        case_id = self._case_id(case)
        current = self._corridor_of(case_id)
        made = dict(current.extra.get("made") or {"how": "domain", "points": len(current.left)})
        how = made.get("how", "domain")
        if how == "thalweg":
            fresh = self._thalweg_corridor(
                case_id, **{k: v for k, v in made.items() if k != "how"}
            )[0]
        elif how == "line":
            fresh = self._traced_corridor(case_id, made["line"], made["width"], made["points"])
        elif how == "fitted":
            fresh = self._refitted_corridor(case_id, current, made)
        else:
            area = made.get("area") if how == "area" else None
            fresh = self._straight_corridor(case_id, area, int(made.get("points", 12)))
        keep = ("curve", "cells_along", "cells_across", "smoothing", "bed", "z_start", "slope")
        fresh = replace(fresh, **{k: getattr(current, k) for k in keep})
        fresh.extra = dict(current.extra)
        script = "session.reset_corridor("
        self._put_corridor(case, fresh, script, "Reset river corridor")

    def _refitted_corridor(self, case_id: str, current, made: dict):
        """A fitted corridor made again: the corridor it was fitted from (drawn, over
        an area, along the domain) laid out again and fitted to the bed."""
        from dataclasses import replace

        from lagoonviz.core import corridor as corridors

        source = dict(made.get("from") or {})
        how = source.get("how", "domain")
        if how == "line":
            start = self._traced_corridor(
                case_id, source["line"], source["width"], source["points"]
            )
        elif how == "thalweg":
            start = self._thalweg_corridor(
                case_id, **{k: v for k, v in source.items() if k != "how"}
            )[0]
        else:
            area = source.get("area") if how == "area" else None
            start = self._straight_corridor(case_id, area, int(source.get("points", 12)))
        keep = ("curve", "cells_along", "cells_across", "smoothing")
        start = replace(start, **{k: getattr(current, k) for k in keep})
        setup = self.data.case_setup(case_id, create=True)
        if setup is None or not (setup.path / "geo.dat").is_file():
            raise ValueError("fitting the river needs the bed: geo.dat (Map tab: Make geo.dat)")
        level = made.get("level", setup.water_level)
        fresh, _ = corridors.fit_to_bed(
            start, setup.geo_points(), level, float(made.get("margin", 0.0))
        )
        return fresh

    def _straight_corridor(self, case_id: str, area, points: int):
        from lagoonviz.core import corridor as corridors

        setup = self.data.case_setup(case_id, create=True)
        domain = setup.domain if setup is not None else None
        how = "area" if area is not None else "domain"
        if area is None:
            if domain is None:
                raise ValueError("no domain yet: give the area of the corridor")
            xs, xe, ys, ye = domain[:4]
            if xe - xs >= ye - ys:
                area = (xs, xe, ys + 0.1 * (ye - ys), ye - 0.1 * (ye - ys))
            else:
                area = (xs + 0.1 * (xe - xs), xe - 0.1 * (xe - xs), ys, ye)
        area = [round(float(v), 6) for v in area]
        options = {"z_start": float(domain[4])} if domain is not None else {}
        made = corridors.default(area, int(points), **options)
        made.extra["made"] = {"how": how, "points": int(points)} | (
            {"area": area} if how == "area" else {}
        )
        return made

    def _corridor_of(self, case_id: str):
        current = self.corridor(case_id)
        if current is None:
            raise ValueError(f"{case_id}: no river corridor yet (start_corridor)")
        return current

    def start_corridor(self, area=None, points: int = 12, case: str | None = None) -> None:
        """A straight river corridor over a plan area (x0, x1, y0, y1; default the
        domain without a tenth on each side across), flowing along its longer side,
        ``points`` points on each bank."""
        case_id = self._case_id(case)
        start = self._straight_corridor(case_id, area, int(points))
        given = start.extra["made"].get("area")
        script = "session.start_corridor(" + (f"{given!r}, " if given else "")
        script += f"points={int(points)}"
        self._put_corridor(case, start, script, "Start river corridor")

    def auto_corridor(
        self,
        margin: float = 0.0,
        level: float | None = None,
        points: int = 12,
        width: float | None = None,
        sides: tuple[int, int] | None = None,
        case: str | None = None,
    ):
        """A corridor that follows the thalweg of the bed (geo.dat): from the deepest
        point of the upstream side to the deepest of the downstream side (``sides``,
        default: the inflow and outflow sides, C 1x = 1 and 2, else the ends of the
        domain's longer axis), its banks where the water below ``level`` (default: F
        60, else halfway up the banks) reaches, plus ``margin`` m (or ``width`` m
        wide), ``points`` points on each bank. Returns the thalweg found."""
        case_id = self._case_id(case)
        made, thalweg = self._thalweg_corridor(case_id, margin, level, points, width, sides)
        words = [f"margin={float(margin)!r}"]
        if level is not None:
            words.append(f"level={float(level)!r}")
        words.append(f"points={int(points)}")
        if width is not None:
            words.append(f"width={float(width)!r}")
        if sides is not None:
            words.append(f"sides={tuple(int(v) for v in sides)!r}")
        script = "session.auto_corridor(" + ", ".join(words)
        self._put_corridor(case, made, script, "Corridor along the thalweg")
        return thalweg

    def _thalweg_corridor(
        self, case_id: str, margin=0.0, level=None, points=12, width=None, sides=None
    ):
        from lagoonviz.core import corridor as corridors

        setup = self.data.case_setup(case_id, create=True)
        if setup is None or not (setup.path / "geo.dat").is_file():
            raise ValueError("following the thalweg needs the bed: geo.dat (Map tab: Make geo.dat)")
        domain = setup.domain
        if domain is None:
            raise ValueError("no domain yet (B 10)")
        recipe = {"how": "thalweg", "margin": float(margin), "points": int(points)}
        if level is not None:
            recipe["level"] = float(level)
        if width is not None:
            recipe["width"] = float(width)
        if sides is not None:
            recipe["sides"] = [int(v) for v in sides]
        if sides is None:
            inflow = [k for k, v in setup.sides.items() if v == 1 and k <= 4]
            outflow = [k for k, v in setup.sides.items() if v == 2 and k <= 4]
            if inflow and outflow:
                sides = (inflow[0], outflow[0])
            else:
                sides = (1, 4) if domain[1] - domain[0] >= domain[3] - domain[2] else (3, 2)
        if level is None:
            level = setup.water_level
        thalweg = corridors.find_thalweg(
            setup.geo_points(), domain, level, int(sides[0]), int(sides[1])
        )
        made = corridors.from_thalweg(thalweg, float(margin), int(points), width)
        made.extra["made"] = recipe
        return made, thalweg

    # ------------------------------------------------------------- a river drawn first
    def river_line(self, case: str | None = None) -> list[tuple[float, float]] | None:
        """The river drawn on the map (river.json): its points, upstream first; else
        the line the case's corridor was made along; None if neither."""
        case_id = self._case_id(case)
        setup = self.data.case_setup(case_id, create=True)
        line = setup.river_line if setup is not None else None
        if line is not None:
            return [(float(x), float(y)) for x, y in line]
        current = self.corridor(case_id)
        made = dict(current.extra.get("made") or {}) if current is not None else {}
        if made.get("how") == "fitted":
            made = dict(made.get("from") or {})
        if made.get("how") != "line":
            return None
        return [(float(x), float(y)) for x, y in made["line"]]

    def draw_river(self, line, case: str | None = None) -> None:
        """The river drawn on the map: a line ((x, y) points, upstream first; None
        removes it), kept in river.json, one undo step. Then :meth:`corridor_domain`
        sets the domain around it (for geo.dat) and :meth:`create_river` makes the
        corridor and its grid along it."""
        import numpy as np

        from lagoonviz.core import corridor as corridors

        case_id = self._case_id(case)
        text = None
        if line is not None:
            points = np.asarray(line, float).reshape(-1, 2)
            keep = np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 1e-9])
            points = points[keep]
            if len(points) < 2:
                raise ValueError("a river needs two points at least")
            text = corridors.river_text(points)
            line = [[round(float(x), 4), round(float(y), 4)] for x, y in points]
        script = f"session.draw_river({line!r}"
        if case:
            script += f", case={case!r}"
        script += ")"
        label = "Draw the river" if line is not None else "Remove the river drawn"
        self.stack.execute(self._case_file(case_id, corridors.RIVER_FILE, text, script, label))

    def create_river(
        self,
        width: float,
        points: int = 12,
        margin: float = 0.0,
        level: float | None = None,
        smoothing: int = 20,
        case: str | None = None,
    ):
        """The river corridor and its grid along the river drawn (:meth:`draw_river`):
        ``width`` m wide, ``points`` points on each bank; with geo.dat fitted to the
        river in the bed (its thalweg from the upstream end to the downstream end,
        its banks where the water below ``level`` reaches plus ``margin`` m, at most
        half as far again as ``width``). ``smoothing``: Winslow sweeps of the grid.
        One undo step. Returns the thalweg found (None without geo.dat)."""
        from lagoonviz.core import corridor as corridors

        case_id = self._case_id(case)
        line = self.river_line(case_id)
        if line is None:
            raise ValueError("draw the river on the map first (Draw the river)")
        made = self._traced_corridor(case_id, line, width, points, smoothing=int(smoothing))
        setup = self.data.case_setup(case_id, create=True)
        thalweg = None
        if setup is not None and (setup.path / "geo.dat").is_file():
            used = setup.water_level if level is None else level
            drawn = made.extra["made"]
            made, thalweg = corridors.fit_to_bed(made, setup.geo_points(), used, float(margin))
            recipe = {"how": "fitted", "margin": float(margin), "points": int(points)}
            if level is not None:
                recipe["level"] = float(level)
            recipe["from"] = drawn
            made.extra["made"] = recipe
        words = [f"{float(width)!r}", f"points={int(points)}"]
        if float(margin):
            words.append(f"margin={float(margin)!r}")
        if level is not None:
            words.append(f"level={float(level)!r}")
        if int(smoothing) != 20:
            words.append(f"smoothing={int(smoothing)}")
        self._put_corridor(case, made, "session.create_river(" + ", ".join(words), "Create river")
        return thalweg

    def _traced_corridor(self, case_id: str, line, width, points, **options):
        import numpy as np

        from lagoonviz.core import corridor as corridors

        if not float(width) > 0:
            raise ValueError(f"the river's width must be above 0, got {width}")
        line = [[round(float(x), 4), round(float(y), 4)] for x, y in np.asarray(line, float)]
        setup = self.data.case_setup(case_id, create=True)
        domain = setup.domain if setup is not None else None
        if domain is not None:
            options.setdefault("z_start", float(domain[4]))
        made = corridors.from_line(line, float(width), int(points), **options)
        made.extra["made"] = {
            "how": "line",
            "line": line,
            "width": float(width),
            "points": int(points),
        }
        return made

    def corridor_domain(
        self, margin: float | None = None, width: float | None = None, case: str | None = None
    ):
        """The domain (B 10's x and y) around the river drawn (``width`` m wide;
        default: the corridor's width) or else around the corridor, ``margin`` m
        beyond it on every side (default: half the river's width), its edges on
        DIVEMesh's cells (B 1): where geo.dat is made for the river. Returns (x0, x1,
        y0, y1)."""
        import numpy as np

        case_id = self._case_id(case)
        setup = self.data.case_setup(case_id, create=True)
        if setup is not None and setup.ctrl.int("G 50", 0) in (1, 2):
            raise ValueError(
                "B 10 holds the logical box of the case's curvilinear grid (G 50 in "
                "ctrl.txt): set the domain on the map before making the grid"
            )
        current = self.corridor(case_id)
        drawn = setup.river_line if setup is not None else None
        if width is None and current is not None:
            width = float(np.mean(np.hypot(*(current.left - current.right).T)))
        if drawn is not None:
            if width is None:
                width = 0.1 * float(np.hypot(*np.diff(drawn, axis=0).T).sum())
            from lagoonviz.core import corridor as corridors

            dense = corridors.resample(drawn, max(20 * len(drawn), 100))
            low = dense.min(axis=0) - 0.5 * float(width)
            high = dense.max(axis=0) + 0.5 * float(width)
        elif current is not None:
            banks = np.vstack([current.bank_line("left"), current.bank_line("right")])
            low, high = banks.min(axis=0), banks.max(axis=0)
        else:
            raise ValueError("draw the river on the map first (Draw the river)")
        if margin is None:
            margin = 0.5 * float(width)
        step = float(self.input_file("control.txt", case_id).value("B 1") or 0.0)
        low = low - float(margin)
        high = high + float(margin)
        if step > 0:
            low = np.floor(low / step) * step
            high = np.ceil(high / step) * step
        x0, y0 = (float(v) for v in low)
        x1, y1 = (float(v) for v in high)
        self.set_domain(x0, x1, y0, y1, case=case)
        return x0, x1, y0, y1

    def fit_corridor(
        self,
        margin: float = 0.0,
        level: float | None = None,
        case: str | None = None,
    ):
        """The corridor (drawn by eye, or dragged) made to follow the river in the
        bed (geo.dat): along its thalweg from the upstream end of the corridor to the
        downstream end, its banks where the water below ``level`` (default: F 60,
        else halfway up the banks) reaches, plus ``margin`` m; its points, curve and
        grid kept. Returns the thalweg found."""
        from lagoonviz.core import corridor as corridors

        case_id = self._case_id(case)
        current = self._corridor_of(case_id)
        setup = self.data.case_setup(case_id, create=True)
        if setup is None or not (setup.path / "geo.dat").is_file():
            raise ValueError("fitting the river needs the bed: geo.dat (Map tab: Make geo.dat)")
        used = setup.water_level if level is None else level
        made, thalweg = corridors.fit_to_bed(current, setup.geo_points(), used, float(margin))
        before = dict(current.extra.get("made") or {})
        recipe = {"how": "fitted", "margin": float(margin), "points": len(made.left)}
        if level is not None:
            recipe["level"] = float(level)
        recipe["from"] = before.get("from", before) if before.get("how") == "fitted" else before
        made.extra = dict(current.extra)
        made.extra["made"] = recipe
        words = [f"margin={float(margin)!r}"]
        if level is not None:
            words.append(f"level={float(level)!r}")
        self._put_corridor(
            case, made, "session.fit_corridor(" + ", ".join(words), "Fit the river to the bed"
        )
        return thalweg

    def carve_river(
        self,
        discharge: float,
        manning: float = 0.035,
        slope: float | None = None,
        shape: str = "parabolic",
        wet: float = 1.0,
        case: str | None = None,
    ):
        """The river's channel cut into geo.dat along the corridor, where the terrain
        model has only the water's surface (:mod:`lagoonviz.core.channel`): the mean
        depth Manning's formula gives for ``discharge`` [m³/s] (e.g. GloFAS's mean)
        over the water's width at each cross-section, with Manning's n ``manning``
        and the water surface's ``slope`` (default: from geo.dat along the river),
        ``shape`` "parabolic" or "trapezoid". Only the water (within ``wet`` m of its
        level) is lowered. Carving again starts from the geo.dat before the first
        carving (kept as ``LAGOON_geo-uncarved.dat``); :meth:`uncarve_river` puts it
        back. Returns the :class:`~lagoonviz.core.channel.Channel`."""
        import shutil

        from lagoonviz.core import channel as channels
        from lagoonviz.core.data.setup import read_geo
        from lagoonviz.core.geo import recipe as recipes

        case_id = self._case_id(case)
        current = self._corridor_of(case_id)
        setup, folder = self._plain_geo(case_id)
        made = recipes.read(folder) or {}
        kept = folder / CARVE_BEFORE
        if not (made.get("carved") and kept.is_file()):
            shutil.copy2(folder / "geo.dat", kept)  # geo.dat as it was, before any carving
        points = read_geo(kept, setup.control)
        carved, found = channels.carve(points, current, discharge, manning, slope, shape, wet)
        _write_points(folder / "geo.dat", carved)
        words = [f"{float(discharge)!r}"]
        for key, value, default in (
            ("manning", float(manning), 0.035),
            ("slope", slope, None),
            ("shape", shape, "parabolic"),
            ("wet", float(wet), 1.0),
            ("case", case, None),
        ):
            if value != default:
                words.append(f"{key}={value!r}")
        made = {k: v for k, v in made.items() if k != "file"}
        made["carved"] = {
            "discharge": float(discharge),
            "manning": float(manning),
            "slope": found.slope,
            "shape": shape,
            "wet": float(wet),
            "text": found.text(),
        }
        recipes.write(folder, made)
        self._geo_rewritten(case_id, "session.carve_river(" + ", ".join(words) + ")")
        return found

    def uncarve_river(self, case: str | None = None) -> bool:
        """geo.dat as it was before :meth:`carve_river` (False if it was not carved)."""
        from lagoonviz.core.geo import recipe as recipes

        case_id = self._case_id(case)
        _setup, folder = self._plain_geo(case_id)
        made = recipes.read(folder) or {}
        kept = folder / CARVE_BEFORE
        if not (made.get("carved") and kept.is_file()):
            return False
        kept.replace(folder / "geo.dat")
        made = {k: v for k, v in made.items() if k not in ("file", "carved")}
        recipes.write(folder, made)
        self._geo_rewritten(
            case_id, "session.uncarve_river(" + (f"case={case!r}" if case else "") + ")"
        )
        return True

    def _plain_geo(self, case_id: str):
        """The set-up and folder of a case whose geo.dat LAGOON may write again: x y z
        per line as it is (no G 19 letters, G 12 scaling or G 23 sign)."""
        setup = self.data.case_setup(case_id, create=True)
        folder = self.data.case_folder(case_id)
        if setup is None or folder is None or not (folder / "geo.dat").is_file():
            raise ValueError("carving the river needs the bed: geo.dat (Map tab: Make geo.dat)")
        control = setup.control
        if control.int("G 19", 0) > 0 or control.int("G 23", 0) > 0 or control.values("G 12"):
            raise ValueError("geo.dat is read with G 19, G 12 or G 23: LAGOON leaves it as it is")
        return setup, Path(folder)

    def _geo_rewritten(self, case_id: str, code: str) -> None:
        """geo.dat was written again: the set-up and the case read it anew."""
        self.data.reload(case_id)
        setup = self.data.case_setup(case_id, create=True)
        if setup is not None:
            setup.geo_changed()
        self.record_output(code)
        self.scene.inputs_changed(case_id)
        self.scene.data_changed()

    def move_corridor_point(
        self, side: str, index: int, x: float, y: float, case: str | None = None
    ) -> None:
        """Move a point of a bank ("left" or "right" looking downstream; index 0
        upstream) to (x, y): the bank follows it."""
        moved = self._corridor_of(self._case_id(case)).moved(side, int(index), x, y)
        script = f"session.move_corridor_point({side!r}, {int(index)}, {float(x)!r}, {float(y)!r}"
        self._put_corridor(case, moved, script, "Move corridor point")

    def set_corridor_options(
        self, points: int | None = None, case: str | None = None, **options
    ) -> None:
        """Change the corridor: ``points`` per bank (the banks resampled), ``curve``
        ("through", "bspline"), ``cells_along``, ``cells_across``, ``smoothing``
        (Winslow iterations), ``bed`` ("slope", "geo"), ``z_start``, ``slope``."""
        from dataclasses import replace

        current = self._corridor_of(self._case_id(case))
        changed = replace(current, **options) if options else current
        if points is not None and int(points) != len(current.left):
            changed = changed.with_points(int(points))
        words = ([f"points={int(points)}"] if points is not None else []) + [
            f"{k}={v!r}" for k, v in options.items()
        ]
        script = "session.set_corridor_options(" + ", ".join(words)
        self._put_corridor(case, changed, script, "Change river corridor")

    def reverse_corridor(self, case: str | None = None) -> None:
        """The river flowing the other way (upstream and downstream swapped)."""
        reversed_ = self._corridor_of(self._case_id(case)).reversed()
        self._put_corridor(case, reversed_, "session.reverse_corridor(", "Reverse river corridor")

    def remove_corridor(self, case: str | None = None) -> None:
        """Remove a case's corridor.json (curvgrid.dat and the input files stay)."""
        self._put_corridor(case, None, "session.remove_corridor(", "Remove river corridor")

    def corridor_grid(self, case: str | None = None):
        """The grid the corridor makes: (x, y, zb, quality)."""
        from lagoonviz.core import corridor as corridors

        case_id = self._case_id(case)
        current = self._corridor_of(case_id)
        x, y = current.grid()
        setup = self.data.case_setup(case_id)
        points = None
        if current.bed == "geo" and setup is not None and (setup.path / "geo.dat").is_file():
            points = setup.geo_points(limit=10**9)
        z = current.bed_heights(x, y, points)
        return x, y, z, corridors.quality(x, y)

    def make_corridor_grid(self, case: str | None = None):
        """Write the corridor's grid as curvgrid.dat and set the case up for it, one
        undo step: G 50 2 in ctrl.txt, and DIVEMesh's grid the logical box of ni x nj
        cells (B 10's x and y, B 1; its heights kept). Refused if cells fold. Returns
        the grid's :class:`~lagoonviz.core.corridor.Quality`."""
        from lagoonviz.core import corridor as corridors

        case_id = self._case_id(case)
        x, y, z, quality = self.corridor_grid(case_id)
        if quality.folded:
            raise ValueError(
                f"{quality.folded} cells of the corridor's grid fold: move the points, "
                "use fewer cells along or more smoothing"
            )
        ni, nj = quality.cells
        mean = 0.5 * (sum(quality.along) / 2 + sum(quality.across) / 2)
        step = corridors.nice_step(mean)
        x0, x1, y0, y1 = corridors.logical_box(ni, nj, step)
        control = self.input_file("control.txt", case_id)
        old = control.values("B 10") or [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        box = [x0, x1, y0, y1, *(old + [0.0, 1.0])[4:6]]

        def logical(f):
            f.set("B 10", box)
            f.set("B 1", [step])
            if "B 2" in f:
                f.remove("B 2")

        commands = [
            self._case_file(
                case_id, corridors.GRID_FILE, corridors.grid_text(x, y, z), "", "curvgrid.dat"
            )
        ]
        for file, change in (
            ("ctrl.txt", lambda f: f.set("G 50", [2], kinds="int")),
            ("control.txt", logical),
        ):
            command = self._input_edit(file, case_id, change, "", file)
            if command is not None:
                commands.append(command)
        script = "session.make_corridor_grid(" + (f"case={case!r})" if case else ")")
        self.stack.execute(Batch(commands, script, "Make corridor grid"))
        return quality
