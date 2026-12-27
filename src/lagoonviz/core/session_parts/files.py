# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Sessions saved, opened and written as scripts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from lagoonviz.core.scene import Scene

if TYPE_CHECKING:
    from lagoonviz.core.session import Session


class FilesPart:
    """A part of :class:`Session` (module doc)."""

    # ------------------------------------------------------------- files
    def save(self, path: str | Path) -> None:
        path = Path(path)
        shown = self.shown_shot.of
        self.shown_shot.take_off()  # (a shot's colours are not the session's)
        try:
            self.scene.save(path)
        finally:
            self.shown_shot.put_on(shown)
        self.path = path

    @classmethod
    def open(cls, path: str | Path) -> Session:
        session = cls()
        session.load(path)
        return session

    def load(self, path: str | Path) -> None:
        path = Path(path)
        self.scene.load(path)
        self.stack.clear()
        self._outputs.clear()
        self.path = path
        self._origin = path
        self._mark_cases_without_results()

    def reset(self) -> None:
        """Start an empty session."""
        self.scene.load_dict(Scene().to_dict())
        self.stack.clear()
        self._outputs.clear()
        self.path = None
        self._origin = None
        self._without_results.clear()

    # ------------------------------------------------------------- scripts
    def record_output(self, code: str) -> None:
        """Note a figure, film or screenshot made now, as the Python that makes it
        again (``lagoonviz.render.script`` writes it). It goes into the recorded
        script after the change it followed; not an undo step."""
        done = self.stack.done
        self._outputs.append((done[-1] if done else None, code.rstrip("\n")))

    @property
    def outputs(self) -> list[str]:
        """The code of the outputs made in this session, in order."""
        return [code for _, code in self._outputs]

    def to_script(self) -> str:
        """The session's history as a runnable Python script. Figures, films and
        screenshots made are in it too, each where it was made; they are made again
        when the script is run (``python script.py``), not by ``from_script``."""
        lines = [
            "# LAGOON session script, recorded from the command history",
            "from lagoonviz.core import Session",
            "",
        ]
        if self._outputs:
            lines += [
                "# figures, films and screenshots: made again only when run as a script",
                'MAKE_OUTPUTS = __name__ == "__main__"',
                "",
            ]
        if self._origin is not None:
            lines.append(f"session = Session.open({str(self._origin)!r})")
        else:
            lines.append("session = Session()")
        done = self.stack.done
        after: dict[int, list[str]] = {}
        later: list[str] = []  # made after changes since undone
        for anchor, code in self._outputs:
            if anchor is None:
                after.setdefault(-1, []).append(code)
                continue
            index = next((i for i, command in enumerate(done) if command is anchor), None)
            if index is None:
                later.append(code)
            else:
                after.setdefault(index, []).append(code)
        lines += after.get(-1, [])
        for index, command in enumerate(done):
            lines.append(command.to_script())
            lines += after.get(index, [])
        if later:
            lines.append("# made with changes that were undone afterwards")
            lines += later
        # view state last, so the script shows the same frame and view
        if self.scene.time:
            lines.append(f"session.set_time({self.scene.time!r})")
        if self.scene.plan_view and self.scene.plan_side == "top":
            lines.append("session.set_plan_view(True)")
        elif self.scene.plan_view:
            lines.append(f"session.set_plan_view(True, side={self.scene.plan_side!r})")
        if self.scene.camera:
            lines.append(f"session.set_camera({self.scene.camera!r})")
        for key in self.scene.camera_keys:
            lines.append(f"session.add_camera_key({key['time']!r}, {key['state']!r})")
        if self.scene.camera_keys and not self.scene.camera_path:
            lines.append("session.set_camera_path(False)")
        if self.scene.follow:
            one = self.scene.follow
            lines.append(f"session.follow_body({one['item']!r}, {one['mount']!r}, {one['view']!r})")
        optional = ("name", "to", "fade", "follow", "captions", "shows")
        for one in self.scene.shots:
            given = {k: v for k, v in one.items() if v or k not in optional}
            options = ", ".join(f"{k}={v!r}" for k, v in given.items())
            lines.append(f"session.add_shot({options})")
        if self.scene.sun is not None:
            azimuth, elevation = self.scene.sun
            lines.append(f"session.set_sun({azimuth!r}, {elevation!r})")
        if self.scene.clock is not None:
            one = self.scene.clock
            options = [f"{one.hour!r}", f"date=({one.month}, {one.day})"]
            options += [f"latitude={one.latitude!r}"] if one.latitude is not None else []
            options += [f"until={one.until!r}"] if one.until is not None else []
            options += ["real=True"] if one.real else []
            lines.append(f"session.set_time_of_day({', '.join(options)})")
        if self.scene.sky is not None:
            lines.append(f"session.set_sky({self.scene.sky!r})")
        if self.scene.sea_look:
            looks = {None: self.scene.sea_look, **self.scene.sea_look.get("looks", {})}
            for look, chosen in looks.items():
                options = [f"{k}={v!r}" for k, v in chosen.items() if k != "looks"]
                if options:
                    options += [f"look={look!r}"] if look else []
                    lines.append(f"session.set_sea_look({', '.join(options)})")
        if self.scene.quays:
            lines.append(f"session.scene.set_quays({self.scene.quays!r})")
        if self.scene.play_range is not None:
            start, end = self.scene.play_range
            lines.append(f"session.set_play_range({start!r}, {end!r})")
        if self.scene.legend:
            settings = ", ".join(f"{k}={v!r}" for k, v in self.scene.legend.items())
            lines.append(f"session.set_legend({settings})")
        if self.scene.captions:
            from lagoonviz.core.captions import CAPTIONS

            said = {k: v for k, v in self.scene.captions.items() if v != CAPTIONS[k]}
            settings = ", ".join(f"{k}={v!r}" for k, v in said.items())
            lines.append(f"session.set_captions({settings})")
        return "\n".join(lines) + "\n"

    @staticmethod
    def from_script(source: str) -> Session:
        """Run a recorded script and return the session it builds."""
        namespace: dict[str, Any] = {}
        exec(compile(source, "<lagoon script>", "exec"), namespace)
        return namespace["session"]
