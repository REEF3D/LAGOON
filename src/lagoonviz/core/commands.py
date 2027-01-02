# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands: every change to a scene is a command object.

Commands make changes undoable, and each command can write itself as one line of
Python. The command stack is therefore also the script recorder: replaying the
script in a fresh session rebuilds the same scene, with or without a GUI.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from lagoonviz.core.kinds import default_properties, kind_spec, validate
from lagoonviz.core.remote import refuse_to_write
from lagoonviz.core.scene import MODE_KINDS, Scene, SceneItem


def _py(value: Any) -> str:
    """Python literal for a value in a recorded script."""
    return repr(value)


class Command(ABC):
    """One undoable change to a scene."""

    #: Short human-readable label, e.g. for "Undo Add slice".
    label: str = "Command"

    @abstractmethod
    def do(self, scene: Scene) -> None: ...

    @abstractmethod
    def undo(self, scene: Scene) -> None: ...

    @abstractmethod
    def to_script(self) -> str:
        """One line of Python that repeats this command on ``session``."""

    def merge(self, other: Command) -> bool:
        """Absorb a directly following command (e.g. slider drags). Default: no."""
        return False


class AddItem(Command):
    def __init__(
        self,
        kind: str,
        name: str | None = None,
        properties: dict[str, Any] | None = None,
        visible: bool = True,
    ):
        spec = kind_spec(kind)
        self.visible = bool(visible)
        self.kind = kind
        self.name = name if name is not None else spec.label
        props = default_properties(kind)
        for key, value in (properties or {}).items():
            props[key] = validate(kind, key, value)
        self.properties = props
        self.overrides = dict(properties or {})
        self.item_id: str | None = None
        self.label = f"Add {self.name}"

    def do(self, scene: Scene) -> None:
        if self.item_id is None:  # first run assigns the id; redo reuses it
            self.item_id = scene.new_id(self.kind)
        else:
            scene.claim_id(self.item_id)
        scene.insert(
            SceneItem(self.item_id, self.kind, self.name, self.visible, dict(self.properties))
        )

    def undo(self, scene: Scene) -> None:
        assert self.item_id is not None
        scene.pop(self.item_id)
        # ids stay deterministic: a replayed script never sees undone adds
        scene.release_id(self.item_id)

    def to_script(self) -> str:
        args = [_py(self.kind)]
        if self.name != kind_spec(self.kind).label:
            args.append(f"name={_py(self.name)}")
        args += [f"{key}={_py(value)}" for key, value in self.overrides.items()]
        return f"session.add_item({', '.join(args)})"


class RemoveItem(Command):
    """Remove an item; a case goes with every item that shows it (its surfaces,
    volumes, slices, time series, ...), as one undo step."""

    def __init__(self, item_id: str):
        self.item_id = item_id
        #: what was taken out, in order, with where it stood
        self._removed: list[tuple[SceneItem, int]] = []
        self.label = f"Remove {item_id}"

    def do(self, scene: Scene) -> None:
        target = scene.get(self.item_id)
        ids = [self.item_id]
        if target.kind == "case":
            ids += _items_of_case(scene, self.item_id)
        self._removed = [scene.pop(item_id) for item_id in ids]
        self.label = f"Remove {self._removed[0][0].name}"

    def undo(self, scene: Scene) -> None:
        for item, index in reversed(self._removed):
            scene.insert(item, index)

    def to_script(self) -> str:
        return f"session.remove_item({_py(self.item_id)})"


def _items_of_case(scene: Scene, case_id: str) -> list[str]:
    """The items that show a case: those naming it, and, while it is the only case,
    those naming none (they show the first case)."""
    only = sum(item.kind == "case" for item in scene) == 1
    found = []
    for item in scene:
        if item.id == case_id or "case" not in item.properties:
            continue
        named = item.properties.get("case") or ""
        if named == case_id or (only and not named):
            found.append(item.id)
    return found


class SetProperty(Command):
    def __init__(self, scene: Scene, item_id: str, key: str, value: Any):
        item = scene.get(item_id)
        self.item_id = item_id
        self.key = key
        self.value = validate(item.kind, key, value)
        self.old = item.properties[key]
        self.label = f"Set {key}"

    def do(self, scene: Scene) -> None:
        scene.update(self.item_id, properties={self.key: self.value})

    def undo(self, scene: Scene) -> None:
        scene.update(self.item_id, properties={self.key: self.old})

    def merge(self, other: Command) -> bool:
        if isinstance(other, SetProperty) and (other.item_id, other.key) == (
            self.item_id,
            self.key,
        ):
            self.value = other.value
            return True
        return False

    def to_script(self) -> str:
        return f"session.set_property({_py(self.item_id)}, {_py(self.key)}, {_py(self.value)})"


class SetProperties(Command):
    """Set several properties of one item in one undo step."""

    def __init__(self, scene: Scene, item_id: str, values: dict[str, Any]):
        item = scene.get(item_id)
        self.item_id = item_id
        self.values = {key: validate(item.kind, key, value) for key, value in values.items()}
        self.old = {key: item.properties[key] for key in self.values}
        self.label = f"Set {', '.join(self.values)}"

    def do(self, scene: Scene) -> None:
        scene.update(self.item_id, properties=dict(self.values))

    def undo(self, scene: Scene) -> None:
        scene.update(self.item_id, properties=dict(self.old))

    def to_script(self) -> str:
        args = ", ".join(f"{key}={_py(value)}" for key, value in self.values.items())
        return f"session.set_properties({_py(self.item_id)}, {args})"


class SetMany(Command):
    """Set properties of several items in one undo step (``{item_id: {key: value}}``),
    recorded as one higher-level session call."""

    def __init__(self, scene: Scene, changes: dict[str, dict[str, Any]], label: str, script: str):
        self.values = {
            item_id: {
                key: validate(scene.get(item_id).kind, key, value) for key, value in values.items()
            }
            for item_id, values in changes.items()
        }
        self.old = {
            item_id: {key: scene.get(item_id).properties[key] for key in values}
            for item_id, values in self.values.items()
        }
        self.label = label
        self.script = script

    def do(self, scene: Scene) -> None:
        for item_id, values in self.values.items():
            scene.update(item_id, properties=dict(values))

    def undo(self, scene: Scene) -> None:
        for item_id, values in reversed(self.old.items()):
            scene.update(item_id, properties=dict(values))

    def to_script(self) -> str:
        return self.script


class SetVisible(Command):
    def __init__(self, scene: Scene, item_id: str, visible: bool):
        self.item_id = item_id
        self.visible = bool(visible)
        self.old = scene.get(item_id).visible
        self.label = "Show" if visible else "Hide"

    def do(self, scene: Scene) -> None:
        scene.update(self.item_id, visible=self.visible)

    def undo(self, scene: Scene) -> None:
        scene.update(self.item_id, visible=self.old)

    def to_script(self) -> str:
        return f"session.set_visible({_py(self.item_id)}, {_py(self.visible)})"


class Rename(Command):
    def __init__(self, scene: Scene, item_id: str, name: str):
        self.item_id = item_id
        self.name = str(name)
        self.old = scene.get(item_id).name
        self.label = "Rename"

    def do(self, scene: Scene) -> None:
        scene.update(self.item_id, name=self.name)

    def undo(self, scene: Scene) -> None:
        scene.update(self.item_id, name=self.old)

    def to_script(self) -> str:
        return f"session.rename({_py(self.item_id)}, {_py(self.name)})"


class OpenCase(Command):
    """Add a case and the items that show its outputs, as one undo step."""

    def __init__(self, path: str, name: str | None, children: list[AddItem]):
        self.path = path
        self.name = name
        self.case = AddItem("case", name, {"path": path})
        self.children = children
        self.label = f"Open {self.case.name}"

    @property
    def item_id(self) -> str | None:
        return self.case.item_id

    def do(self, scene: Scene) -> None:
        with scene.together():
            self.case.do(scene)
            for child in self.children:
                child.properties["case"] = self.case.item_id
                child.do(scene)

    def undo(self, scene: Scene) -> None:
        with scene.together():
            for child in reversed(self.children):
                child.undo(scene)
            self.case.undo(scene)

    def to_script(self) -> str:
        args = [_py(self.path)]
        if self.name is not None:
            args.append(f"name={_py(self.name)}")
        return f"session.open_case({', '.join(args)})"


class EditInput(Command):
    """A change of a case's input file (ctrl.txt or control.txt), kept as the file's
    text before and after, so undo puts back exactly what was there (comments and
    all). ``resolve`` finds the file being edited each time (it is read again after
    it was saved and reloaded)."""

    def __init__(
        self, resolve: Callable[[], Any], case_id: str, after: str, script: str, label: str
    ):
        self.resolve = resolve
        self.case_id = case_id
        self.after = after
        self.before: str | None = None
        self.script = script
        self.label = label

    def do(self, scene: Scene) -> None:
        file = self.resolve()
        if self.before is None:
            self.before = file.text()
        file.set_text(self.after)
        scene.inputs_changed(self.case_id)

    def undo(self, scene: Scene) -> None:
        assert self.before is not None
        self.resolve().set_text(self.before)
        scene.inputs_changed(self.case_id)

    def to_script(self) -> str:
        return self.script


class SetGeoref(Command):
    """A case's georeference (its ``georef.json``) set or removed. The file is
    written at once, as DIVEMesh and REEF3D read it from the case folder; undo puts
    back what was there (or no file)."""

    def __init__(self, folder: Any, case_id: str, after: Any, script: str, label: str):
        from pathlib import Path

        self.folder = Path(folder)
        self.case_id = case_id
        self.after = after  # a Georef, or None to remove it
        self.before_text: str | None = None
        self._read = False
        self.script = script
        self.label = label

    def _path(self):
        from lagoon_format.geo import FILE

        return self.folder / FILE

    def do(self, scene: Scene) -> None:
        from lagoon_format.geo import write

        if not self._read:
            path = self._path()
            self.before_text = path.read_text(encoding="utf-8") if path.is_file() else None
            self._read = True
        refuse_to_write(self._path())
        write(self.folder, self.after)
        scene.inputs_changed(self.case_id)

    def undo(self, scene: Scene) -> None:
        path = self._path()
        if self.before_text is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(self.before_text, encoding="utf-8")
        scene.inputs_changed(self.case_id)

    def to_script(self) -> str:
        return self.script


class WriteCaseFile(Command):
    """A file of a case folder written (or removed, ``after`` None) at once, as
    REEF3D reads it from there (corridor.json, curvgrid.dat); undo puts back what was
    there (or no file). ``changed`` is called after each write (the set-up reads the
    file again)."""

    def __init__(
        self,
        path: Any,
        case_id: str,
        after: str | None,
        script: str,
        label: str,
        changed: Callable[[], None] | None = None,
    ):
        from pathlib import Path

        self.path = Path(path)
        self.case_id = case_id
        self.after = after
        self.before: bytes | None = None  # (as it was: a binary STL, any encoding)
        self._read = False
        self.script = script
        self.label = label
        self.changed = changed

    def _put(self, text: str | bytes | None, scene: Scene) -> None:
        refuse_to_write(self.path)
        if text is None:
            self.path.unlink(missing_ok=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(text, bytes):
                self.path.write_bytes(text)
            else:
                self.path.write_text(text, encoding="utf-8")
        if self.changed is not None:
            self.changed()
        scene.inputs_changed(self.case_id)

    def do(self, scene: Scene) -> None:
        if not self._read:
            self.before = self.path.read_bytes() if self.path.is_file() else None
            self._read = True
        self._put(self.after, scene)

    def undo(self, scene: Scene) -> None:
        self._put(self.before, scene)

    def to_script(self) -> str:
        return self.script


class Batch(Command):
    """Several commands as one undo step (and one line of script)."""

    def __init__(self, commands: list[Command], script: str, label: str):
        self.commands = list(commands)
        self.script = script
        self.label = label

    def do(self, scene: Scene) -> None:
        with scene.together():
            for command in self.commands:
                command.do(scene)

    def undo(self, scene: Scene) -> None:
        with scene.together():
            for command in reversed(self.commands):
                command.undo(scene)

    def to_script(self) -> str:
        return self.script


class PutView(Command):
    """The camera, the time, the sun, the looks' settings, ... taken over from another run's
    view (``scene.view()``), with the items that go with them: so these are undone too."""

    def __init__(self, view: dict[str, Any], script: str = "", label: str = "View"):
        self.view, self.script, self.label = view, script, label
        self._before: dict[str, Any] | None = None

    def do(self, scene: Scene) -> None:
        self._before = scene.view()
        scene.put_view(self.view)

    def undo(self, scene: Scene) -> None:
        assert self._before is not None
        scene.put_view(self._before)

    def to_script(self) -> str:
        return self.script


class SetMode(Command):
    """Switch between the results of a run and its set-up (see ``scene.MODES``).

    Results items are not drawn in the set-up and the timeline rests; set-up items
    ("Case set-up", the DIVEMesh grid) keep a check box of their own in each mode:
    on in the set-up, off over the results until ticked there. ``added``: set-up
    items to add first, for cases that have none yet."""

    def __init__(self, scene: Scene, mode: str, added: list[AddItem] | None = None):
        self.mode = mode
        self.added = list(added or [])
        self._before: tuple[str, dict[str, bool], dict[str, bool]] | None = None
        self.label = "Set-up" if mode == "setup" else "Results"

    def do(self, scene: Scene) -> None:
        for child in self.added:
            child.do(scene)
        ids = [item.id for item in scene if item.kind in MODE_KINDS]
        now = {i: scene.get(i).visible for i in ids}
        self._before = (scene.mode, dict(now), dict(scene.other_visibility))
        for child in self.added:  # added for the set-up: off over the results
            now[child.item_id] = self.mode != "setup"
        if scene.mode == self.mode:
            scene.set_mode(self.mode, now, scene.other_visibility)
            return
        default = self.mode == "setup"  # set-up items: shown in the set-up
        visible = {i: scene.other_visibility.get(i, default) for i in ids}
        scene.set_mode(self.mode, visible, now)

    def undo(self, scene: Scene) -> None:
        assert self._before is not None
        mode, visible, other = self._before
        scene.set_mode(mode, visible, other)
        for child in reversed(self.added):
            child.undo(scene)

    def to_script(self) -> str:
        return f"session.set_mode({_py(self.mode)})"


#: Listener signature: ``callback(kind, command)`` with kind ``"do"``, ``"merge"`` (folded
#: into the previous command), ``"merged"`` (merge sequence closed), ``"undo"``, ``"redo"``
#: or ``"clear"`` (command is ``None`` for ``"clear"``).
StackListener = Callable[[str, Command | None], None]


class CommandStack:
    """Undo/redo stack. Its done-list is the recorded script of the session."""

    def __init__(self, scene: Scene, limit: int = 1000):
        self.scene = scene
        self.limit = limit
        self._done: list[Command] = []
        self._undone: list[Command] = []
        self._listeners: list[StackListener] = []
        self._merge_open = False
        self._merged_pending = False
        #: commands that are being made one step (:meth:`as_one`); None: each is its own
        self._joined: list[Command] | None = None

    @contextmanager
    def as_one(self, script: str, label: str, more_of: Batch | None = None):
        """The commands executed meanwhile are one undo step, and one line of script; what
        went wrong in between takes them all back. ``more_of``: they belong to that step,
        the last one done. Gives the step."""
        if self._joined is not None:
            raise RuntimeError("already making one step of several commands")
        step = Batch([], script, label)
        self._joined = step.commands
        try:
            with self.scene.together():
                yield step
        except BaseException:
            self._joined = None
            step.undo(self.scene)
            self._notify("undo", step)
            raise
        self._joined = None
        if more_of is not None and self._done and self._done[-1] is more_of:
            more_of.commands += step.commands
            more_of.script = step.script
            self._done.pop()
            step = more_of
        self._record(step)

    def _record(self, command: Command) -> None:
        self._done.append(command)
        if len(self._done) > self.limit:
            self._done.pop(0)
        self._merge_open = False
        self._merged_pending = False
        self._undone.clear()
        self._notify("do", command)

    def subscribe(self, callback: StackListener) -> None:
        self._listeners.append(callback)

    def _notify(self, kind: str, command: Command | None) -> None:
        for callback in list(self._listeners):
            callback(kind, command)

    def execute(self, command: Command, merge: bool = False) -> Command:
        """Run a command. With ``merge=True`` it may fold into the previous one."""
        command.do(self.scene)
        if self._joined is not None:
            self._joined.append(command)
            return command
        if merge and self._merge_open and self._done and self._done[-1].merge(command):
            merged = self._done[-1]
            self._merged_pending = True
            self._undone.clear()
            self._notify("merge", merged)
            return merged
        else:
            self._done.append(command)
            if len(self._done) > self.limit:
                self._done.pop(0)
            merged = command
        self._merge_open = merge
        self._merged_pending = False
        self._undone.clear()
        self._notify("do", command)
        return merged

    def end_merge(self) -> None:
        """Close a merge sequence, e.g. when a slider is released."""
        if self._merge_open and self._merged_pending and self._done:
            self._notify("merged", self._done[-1])
        self._merge_open = False
        self._merged_pending = False

    def undo(self) -> Command | None:
        if not self._done:
            return None
        command = self._done.pop()
        command.undo(self.scene)
        self._undone.append(command)
        self._merge_open = False
        self._notify("undo", command)
        return command

    def redo(self) -> Command | None:
        if not self._undone:
            return None
        command = self._undone.pop()
        command.do(self.scene)
        self._done.append(command)
        self._merge_open = False
        self._notify("redo", command)
        return command

    def clear(self) -> None:
        self._done.clear()
        self._undone.clear()
        self._merge_open = False
        self._notify("clear", None)

    @property
    def can_undo(self) -> bool:
        return bool(self._done)

    @property
    def can_redo(self) -> bool:
        return bool(self._undone)

    @property
    def undo_label(self) -> str | None:
        return self._done[-1].label if self._done else None

    @property
    def redo_label(self) -> str | None:
        return self._undone[-1].label if self._undone else None

    @property
    def done(self) -> list[Command]:
        return list(self._done)
