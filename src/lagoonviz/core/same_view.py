# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The view of a run, for another run: its items, their colours and cuts, the camera, the
light, the captions and shots, kept apart from the run they were made with.

:func:`view_of` writes down what a session shows of its cases (a dict of plain values, saved
as a ``*.lagoonview`` file); :func:`fit` gives it to other cases: the items a case opened with
are set as those of the view are, what is missing (slices, iso-surfaces, streamlines, ...) is
added. An output is found by its key (``nhflow_free_surface``), else by what it is and the
solver, else by what it is alone, so a view made with one solver fits another as far as that
goes. What does not fit is left out and said (:class:`Applied`).

* **Places.** Two runs in the same place (their boxes overlap by more than half in x and in y)
  keep the camera and the cuts where they are, in metres. Else the cuts stand at the same share
  of the domain, and the camera as it stood to its middle, as far away as it is large.
* **Colours.** ``colours="same"``: a range that was automatic is fixed as it was, so equal
  colours are equal values in both runs; ``"own"``: it stays automatic.
* **Gauges, sections and discharges placed after the run**, and statistics maps, are made of
  the outputs of the other run: :class:`Work`, which may run in a worker thread.
"""

from __future__ import annotations

import copy
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lagoonviz.core.commands import (
    AddItem,
    PutView,
    RemoveItem,
    Rename,
    SetProperties,
    SetVisible,
)
from lagoonviz.core.data import cuts
from lagoonviz.core.kinds import AT_AN_ANGLE, KINDS, validate
from lagoonviz.core.scene import MODE_KINDS

if TYPE_CHECKING:
    from lagoonviz.core.session import Session

FORMAT, VERSION, SUFFIX = "lagoon-view", 1, ".lagoonview"
#: what of a case's own settings belongs to the view (not its path, clock or print interval)
CASE_KEYS = (
    "exaggeration", "sync_exaggeration", "mirror_y", "width_2d", "width_2d_gap", "width_2d_from",
    "width_2d_to", "calculated",
)  # fmt: skip
#: how ranges of colours go over
COLOURS = ("same", "own")
#: properties that name a file
FILES = {
    "series": ("measured",),
    "vertical": ("measured",),
    "moving": ("motion", "shape_file"),
    "basemap": ("file",),
}
#: kinds of what is read at places after the run
PLACED = ("series", "profile", "vertical")
#: kinds that are not a view of one run, or not LAGOON's to take over
LEFT = ("case", "gauge")
#: a difference and a comparison belong to two certain runs
OF_TWO = ("difference",)
#: where a cut is: the property with its axis, and the one with its place
CUTS = {"slice": ("normal", "position"), "streamlines": ("seed_normal", "seed_position")}
#: outputs a case's box is taken from, the first there is
BOX_ROLES = ("free_surface", "water_surface", "amr", "volume", "bed", "seastate")
#: outputs in words
WORDS = {"": "such output", "volume": "3D output", "amr": "refined surface", "body": "bodies",
         "mooring": "mooring lines", "solid": "such structure"}  # fmt: skip
#: two runs are in the same place when they share so much of their length and width
SHARED = 0.5


# ======================================================================== written down
def view_of(session: Session, cases: list[str] | None = None, look: str = "") -> dict[str, Any]:
    """What the session shows of ``cases`` (case items; default all). ``look``: that of the 3D
    view (studio, sea, ...), which the window knows, not the session."""
    from lagoonviz import __version__

    scene = session.scene
    ids = cases or [i.id for i in scene if i.kind == "case"]
    if not ids:
        raise ValueError("no case is open")
    shown = session.shown_shot.of
    session.shown_shot.take_off()  # (a shot's colours are not the session's)
    try:
        return {
            "format": FORMAT,
            "version": VERSION,
            "lagoon": __version__,
            "look": look,
            "cases": [_case_of(session, case_id) for case_id in ids],
            "scene": scene.view(),
        }
    finally:
        session.shown_shot.put_on(shown)


def _case_of(session: Session, case_id: str) -> dict[str, Any]:
    data, item = session.data, session.scene.get(case_id)
    case = data.case(case_id)
    if case is None:
        raise ValueError(f"{item.name}: {data.error(case_id) or 'the case does not open'}")
    own = case.datasets.items()
    return {
        "name": item.name,
        "folder": Path(str(item.properties.get("path", ""))).name,
        "solver": _solver(case),
        "settings": {k: item.properties[k] for k in CASE_KEYS if k in item.properties},
        "box": _box(data, case_id),
        "roles": [r for r in (*case.main_datasets(), "volume") if _main(case, r) is not None],
        "outputs": [k for k, d in own if d.role not in ("statistics", "difference", "moving")],
        "on_earth": data.georef(case_id) is not None,
        "items": [_item_of(session, i) for i in _items_of(session, case_id) if i.kind not in LEFT],
    }


def _items_of(session: Session, case_id: str) -> list:
    """The items of a case (also those that name none and show the first)."""
    owner = session.data.case_item
    return [i for i in session.scene if i.kind != "case" and (c := owner(i.id)) and c.id == case_id]


def _solver(case) -> str:
    main = case.main_datasets()
    for role in BOX_ROLES:
        if role in main and main[role].solver:
            return str(main[role].solver)
    return ""


def _item_of(session: Session, item) -> dict[str, Any]:
    data = session.data
    visible = item.visible
    if item.kind in MODE_KINDS and session.scene.mode == "setup":
        visible = session.scene.other_visibility.get(item.id, False)  # over the results
    found = {
        "id": item.id,
        "kind": item.kind,
        "name": item.name,
        "visible": visible,
        "properties": {k: copy.deepcopy(v) for k, v in item.properties.items() if k != "case"},
        "of": _of(session, item),
    }
    if item.properties.get("auto_range") and item.kind not in MODE_KINDS:
        try:
            shown = data.automatic_range(item.id, read=visible)
        except (KeyError, OSError, ValueError):
            shown = None
        if shown is not None and all(math.isfinite(v) for v in shown):
            found["range"] = [float(f"{v:.6g}") for v in shown]
    for key in FILES.get(item.kind, ()):
        path = _file(data.case_folder(item.id), str(item.properties.get(key, "") or ""))
        if path is not None:
            found.setdefault("files", {})[key] = str(path)
    recipe = session.sampling_recipe(item.id) if item.kind in PLACED else None
    if recipe is not None:
        found["placed"] = json.loads(recipe.text())
    return found


def _file(folder, text: str) -> Path | None:
    if not text.strip():
        return None
    path = Path(text).expanduser()
    return path if path.is_absolute() or folder is None else Path(folder) / path


def _of(session: Session, item) -> dict[str, str] | None:
    """The output an item shows: its key in the case, what it is and whose."""
    data, case = session.data, session.data.case(item.id)
    if case is None or item.kind in ("moving", *OF_TWO):
        return None
    if item.kind in PLACED:
        kept, look = {
            "series": (case.series, data.series_file),
            "profile": (case.profiles, data.profile_set),
            "vertical": (case.verticals, data.vertical_set),
        }[item.kind]
        found = look(item.id)
    else:
        kept = case.datasets
        if item.kind == "statistics":
            recipe = data.statistics_recipe(item.properties, case)
            found = kept.get(recipe.source) if recipe is not None else None
        elif "dataset" in KINDS[item.kind].properties:
            found = data.dataset(item.id)
        else:
            return None
    key = next((k for k, d in kept.items() if d is found), None) if found is not None else None
    if key is None:
        return None
    role = str(getattr(found, "role", "") or "")
    return {
        "key": key,
        "role": role,
        "solver": str(getattr(found, "solver", "") or ""),
        "main": bool(role) and found is _main(case, role),
    }


def _main(case, role: str):
    """The output of a role that a case is opened with. Its key says little: a folder that was
    run in again has ``cfd_volume_earlier2`` too, which may be the one of the last run."""
    found = case.main_datasets().get(role)
    return case.main_volume() if found is None and role == "volume" else found


def _box(data, case_id: str) -> list[list[float]] | None:
    """The corners of what a case shows first, in the coordinates it is drawn in."""
    case = data.case(case_id)
    main = case.main_datasets() if case is not None else {}
    for role in BOX_ROLES:
        dataset = main.get(role) or (case.by_role(role) if case is not None else None)
        if dataset is None:
            continue
        try:
            low, high = dataset.bounds(0)
        except (KeyError, OSError, ValueError):
            continue
        box = [[float(v) for v in low], [float(v) for v in high]]
        if all(math.isfinite(v) for corner in box for v in corner):
            return box
    return None


# ======================================================================== files
def save(view: dict[str, Any], path: str | Path) -> Path:
    path = Path(path).expanduser()
    if not path.suffix:
        path = path.with_suffix(SUFFIX)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(view, indent=1, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return path


def read(path: str | Path) -> dict[str, Any]:
    """A saved view; ValueError when it is none."""
    path = Path(path).expanduser()
    try:
        view = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:  # (JSON and UTF-8 errors are ValueErrors)
        raise ValueError(f"{path.name} is not a saved view") from None
    return checked(view, path.name)


def checked(view: Any, name: str = "this") -> dict[str, Any]:
    if not isinstance(view, dict) or view.get("format") != FORMAT:
        raise ValueError(f"{name} is not a saved view")
    if int(view.get("version", 0)) > VERSION:
        raise ValueError(f"{name} was saved by a newer LAGOON ({view.get('lagoon', '?')})")
    cases = view.get("cases")
    if not isinstance(cases, list) or not cases or not isinstance(view.get("scene"), dict):
        raise ValueError(f"{name} is not a whole view")
    return view


# ======================================================================== given to a run
@dataclass
class Applied:
    """What came of it: the cases that have the view now, what did not fit (``notes``), and
    what is still to be read from the outputs (``work``; None: nothing)."""

    cases: list[str]
    notes: list[str] = field(default_factory=list)
    work: Work | None = None
    look: str = ""

    @property
    def case(self) -> str:
        return self.cases[0]


class Fit:
    """A view given to cases of a session, command by command (within one undo step)."""

    def __init__(self, session: Session, view: dict, cases: list[str], colours: str = "same"):
        if colours not in COLOURS:
            raise ValueError(f"colours must be one of {', '.join(COLOURS)}")
        self.session, self.view = session, checked(view)
        self.cases, self.colours = cases, colours
        self.notes: list[str] = []
        self.ids: dict[str, str] = {}  # the view's items -> those here
        self.tasks: list[_Task] = []
        self.pairs = _paired(session, self.view["cases"], cases)
        if not self.pairs:
            raise ValueError("nothing in the view fits this case")

    def run(self) -> Applied:
        several = len(self.pairs) > 1
        for given, case_id in self.pairs:
            before = len(self.notes)
            self._case(given, case_id)
            if several:
                name = self.session.scene.get(case_id).name
                self.notes[before:] = [f"{name}: {n}" for n in self.notes[before:]]
        self._scene()
        return Applied([c for _g, c in self.pairs], self.notes, None, str(self.view.get("look")))

    def do(self, command) -> None:
        self.session.stack.execute(command)

    # ------------------------------------------------------------- one case
    def _case(self, given: dict, case_id: str) -> None:
        session, scene, data = self.session, self.session.scene, self.session.data
        self.case_id, self.case, self.given = case_id, data.case(case_id), given
        self.moved = _Moved(given.get("box"), _box(data, case_id))
        item = scene.get(case_id)
        settings = {k: v for k, v in given.get("settings", {}).items() if k in CASE_KEYS}
        if "calculated" in settings:
            settings["calculated"] = _both(settings["calculated"], item.properties["calculated"])
        settings = self._valid("case", settings)
        changed = {k: v for k, v in settings.items() if item.properties.get(k) != v}
        if changed:
            self.do(SetProperties(scene, case_id, changed))
        free = _items_of(session, case_id)
        wanted = [dict(i) for i in given.get("items", []) if i.get("kind") in KINDS]
        later: list[tuple[str, str]] = []
        for one in wanted:
            one["properties"] = dict(one.get("properties") or {})
            here = self._item(one, free)
            if here is not None:
                free = [i for i in free if i.id != here]
                self.ids[str(one.get("id"))] = here
                within = str(one["properties"].get("within", "") or "")
                if within:
                    later.append((here, within))
        for here, within in later:  # (the iso-volume may come after the slice within it)
            self.do(SetProperties(scene, here, {"within": self.ids.get(within, "")}))
        self._rest(free)

    def _item(self, one: dict, free: list) -> str | None:
        """An item of the view, here: one of ``free`` set so, or a new one; None: left out."""
        kind, name, visible = one["kind"], str(one.get("name") or ""), bool(one.get("visible"))
        if kind in LEFT:
            return None
        if kind in OF_TWO:
            if visible:
                self.notes.append(f"{name}: a difference belongs to its two runs")
            return None
        if kind in MODE_KINDS:
            return self._same_kind(one, free, {})
        props = one["properties"]
        if one.get("placed"):
            return self._placed(one, free)
        if kind in ("series", "profile"):
            return self._read_by_reef3d(one, free)
        if kind == "vertical":  # (an item with nothing behind it)
            return None
        if kind in FILES:  # a body moved by a file, a background map
            files = self._files(one)
            if files is None:
                return None
            if kind == "basemap" and self.session.data.georef(self.case_id) is None:
                if visible:
                    self.notes.append(f"{name}: this case has no place on the map")
                return None
            return self._same_kind(one, free, files, new=True)
        dataset = self._output(one)
        if dataset is None:
            return self._other_water(one, free) if visible else None
        key = self._key(dataset)
        if kind == "statistics":
            return self._statistics(one, free, key)
        automatic = self._shown_by(kind, {**props, "dataset": ""})
        own = {"dataset": "" if not props.get("dataset") and automatic is dataset else key}
        own |= self._cut(one, dataset)
        fitted = self._variables(one, dataset)
        if fitted is None:
            return None
        own |= fitted
        same = [i for i in free if i.kind == kind and self.session.data.dataset(i.id) is dataset]
        if kind in ("iso_surface", "iso_volume"):  # (two of one volume: by what they are of)
            same = [i for i in same if i.properties["iso_by"] == props.get("iso_by")]
        if kind in CUTS:  # (along the same axis)
            axis = CUTS[kind][0]
            same = [i for i in same if i.properties[axis] == props.get(axis)]
        same.sort(key=lambda i: i.name != name)
        return self._set(one, same[0] if same else None, own)

    def _set(self, one: dict, there, own: dict) -> str:
        """The item ``there`` as the view has it, or a new one; ``own``: what differs here."""
        scene, kind = self.session.scene, one["kind"]
        props = self._valid(kind, {**one["properties"], "within": "", **self._range(one, own)})
        if there is None:
            several = sum(i.kind == "case" for i in scene) > 1
            if several or self.session.data.case_item(self.case_id) is None:
                props["case"] = self.case_id
            new = AddItem(kind, str(one.get("name") or "") or None, props, bool(one["visible"]))
            self.do(new)
            return new.item_id
        changed = {k: v for k, v in props.items() if there.properties.get(k) != v}
        if changed:
            self.do(SetProperties(scene, there.id, changed))
        if one.get("name") and there.name != one["name"]:
            self.do(Rename(scene, there.id, str(one["name"])))
        if there.visible != bool(one["visible"]):
            self.do(SetVisible(scene, there.id, bool(one["visible"])))
        return there.id

    def _valid(self, kind: str, props: dict) -> dict:
        """The properties this version knows, with values it takes."""
        out = {}
        for key, value in props.items():
            if key == "case" or key not in KINDS[kind].properties:
                continue
            try:
                out[key] = validate(kind, key, value)
            except (TypeError, ValueError):  # another version's
                continue
        return out

    def _range(self, one: dict, own: dict) -> dict:
        """The range of colours fixed as it was shown, for the same variable."""
        props, shown = one["properties"], one.get("range")
        if self.colours != "same" or not shown or not props.get("auto_range"):
            return own
        if "variable" in own or str(props.get("variable", "none")) == "none":
            return own
        low, high = (float(v) for v in shown)
        return own | ({"auto_range": False, "vmin": low, "vmax": high} if high > low else {})

    def _same_kind(self, one: dict, free: list, own: dict, new: bool = False) -> str | None:
        same = [i for i in free if i.kind == one["kind"]]
        same.sort(key=lambda i: i.name != one.get("name"))
        if not same and not new:
            return None
        return self._set(one, same[0] if same and one["kind"] != "moving" else None, own)

    # ------------------------------------------------------------- outputs
    def _key(self, dataset) -> str:
        return next(k for k, d in self.case.datasets.items() if d is dataset)

    def _shown_by(self, kind: str, props: dict):
        return self.session.data.dataset_for(kind, {**props, "case": self.case_id})

    def _output(self, one: dict):
        """This case's output for an item of the view, or None."""
        from lagoonviz.core.data.reef3d import preferred

        of, kept = one.get("of"), self.case.datasets
        if not of:
            return None
        main = _main(self.case, of["role"])
        if of.get("main") and main is not None and main.solver == of["solver"]:
            return main
        found = kept.get(of["key"])
        if found is not None and found.role == of["role"]:
            return found
        alike = [d for d in kept.values() if d.role == of["role"]]
        alike = [d for d in alike if d.solver == of["solver"]] or alike
        if not alike:
            return None
        if one["kind"] in ("structure", "body", "dem") and len(alike) > 1:
            return None  # (which of them cannot be said)
        return main if main in alike else preferred(alike)

    def _other_water(self, one: dict, free: list) -> str | None:
        """The water (another solver shows it with another kind of item): its colours."""
        from lagoonviz.core.shots import SHOWN

        name = str(one.get("name"))
        here = [i for i in free if _is_water(i.kind, i.properties)] if _is_water(
            one["kind"], one["properties"]
        ) else []  # fmt: skip
        if not here:
            role = str((one.get("of") or {}).get("role", ""))
            self.notes.append(f"{name}: this run has no {WORDS.get(role, role.replace('_', ' '))}")
            return None
        there = next((i for i in here if i.visible), here[0])
        dataset = self.session.data.dataset(there.id)
        mine = {k: v for k, v in one["properties"].items() if k in SHOWN and k in there.properties}
        fitted = self._variables({**one, "kind": there.kind, "properties": mine}, dataset)
        props = self._valid(there.kind, mine | self._range(one, fitted or {}))
        self.do(SetProperties(self.session.scene, there.id, props))
        if not there.visible:
            self.do(SetVisible(self.session.scene, there.id, True))
        return there.id

    def _variables(self, one: dict, dataset) -> dict | None:
        """What the item is coloured and cut by, where this output lacks it; None: without it
        the item is nothing."""
        from lagoonviz.core.session_parts.items import variables_fitted

        name, kind, props = str(one.get("name")), one["kind"], one["properties"]
        data = self.session.data
        fitted = variables_fitted(
            kind, props, dataset, data.calculated(self.case_id) if dataset is not None else []
        )
        for key in ("iso_by", "streamlines_of"):
            if key in fitted and key in props:
                if one.get("visible"):
                    self.notes.append(f"{name}: this run has no {props[key]}")
                return None
        if "variable" in fitted and one.get("visible"):
            now = fitted["variable"]
            now = "one colour" if now == "none" else now
            self.notes.append(f"{name}: coloured by {now}, as this run has no {props['variable']}")
        return fitted

    def _cut(self, one: dict, dataset) -> dict:
        """Where a slice cuts this run."""
        if one["kind"] not in CUTS:
            return {}
        axis_key, place = CUTS[one["kind"]]
        props = one["properties"]
        axis = "xyz".find(str(props.get(axis_key, "y")))
        try:
            box = [[float(v) for v in corner] for corner in dataset.bounds(0)]
        except (KeyError, OSError, ValueError):
            return {}
        if axis < 0:
            return self._free_cut(one, box)
        low, high = box[0][axis], box[1][axis]
        was = float(props.get(place, 0.0))
        if self.moved.stays and low <= was <= high:
            return {}
        now = round(min(max(self.moved.along(was, axis, low, high), low), high), 6)
        if one.get("visible") and now != was:
            self.notes.append(f"{one.get('name')}: cuts at {'xyz'[axis]} = {now:g} m here")
        return {place: now}

    def _free_cut(self, one: dict, box) -> dict:
        """Where a slice at an angle or along a line cuts this run."""
        if self.moved.stays:
            return {}

        def along(place: float, axis: int) -> float:
            return round(self.moved.along(place, axis, box[0][axis], box[1][axis]), 6)

        props = one["properties"]
        if one.get("visible"):
            self.notes.append(f"{one.get('name')}: moved to the same share of this run")
        if props.get("normal") == AT_AN_ANGLE:
            keys = [f"through_{a}" for a in "xyz"]
            return {k: along(float(props.get(k, 0.0)), n) for n, k in enumerate(keys)}
        try:
            points = cuts.read_line(str(props.get("line", "")))
        except ValueError:
            return {}
        return {"line": cuts.write_line([(along(x, 0), along(y, 1)) for x, y in points])}

    def _files(self, one: dict) -> dict | None:
        """The files of an item: in this case's folder if they are there, else where they
        were; None: gone."""
        folder, out = self.session.data.case_folder(self.case_id), {}
        for key in FILES[one["kind"]]:
            text = str(one["properties"].get(key, "") or "")
            if not text:
                continue
            here = _file(folder, text)
            there = (one.get("files") or {}).get(key)
            if here is not None and here.exists():
                out[key] = text
            elif there and Path(there).exists():
                out[key] = str(there)
            elif one["kind"] in PLACED:
                out[key] = ""
            else:
                if one.get("visible"):
                    self.notes.append(f"{one.get('name')}: {Path(text).name} is not there")
                return None
        return out

    # ------------------------------------------------------------- over time and along lines
    def _read_by_reef3d(self, one: dict, free: list) -> str | None:
        data, of = self.session.data, one.get("of") or {}
        kept = self.case.series if one["kind"] == "series" else self.case.profiles
        key = of.get("key", "")
        if key not in kept:
            if one.get("visible"):
                self.notes.append(f"{one.get('name')}: this run has no such file")
            return None
        own = {"source": key} | (self._files(one) if one["kind"] == "series" else {})
        if one["kind"] == "profile":
            own["against"] = self._against(one)
        look = data.series_file if one["kind"] == "series" else data.profile_set
        same = [i for i in free if i.kind == one["kind"] and look(i.id) is kept[key]]
        return self._set(one, same[0] if same else None, own)

    def _against(self, one: dict) -> str:
        """The section of another run drawn with one: kept while that run is open."""
        given = str(one["properties"].get("against", "") or "")
        return given if self.session.data._other_section(given)[1] is not None else ""

    def _placed(self, one: dict, free: list) -> str | None:
        """Gauges, a section or a discharge placed after the run: this run's own of the same
        places if it has them, else to be read from its outputs."""
        from lagoonviz.core import sampling

        session, name = self.session, str(one.get("name"))
        recipe = sampling.Recipe.read(json.dumps(one["placed"]))
        for item in free:
            if item.kind == one["kind"]:
                there = session.sampling_recipe(item.id)
                if there is not None and _same_places(there, recipe):
                    own = {"source": item.properties["source"], "against": ""}
                    own |= {"measured": ""} if one["kind"] == "series" else {}
                    own |= (self._files(one) or {}) if one["kind"] == "vertical" else {}
                    return self._set(one, item, own)
        if not one.get("visible"):
            return None
        if not self.moved.stays and recipe.points:
            self.notes.append(f"{name}: not read, as this run lies in another place")
            return None
        outputs = self.case.datasets
        recipe = replace(recipe, source=recipe.source if recipe.source in outputs else "")
        drop = ("source", "case", "against", "measured", "measured_shift")
        props = self._valid(
            one["kind"], {k: v for k, v in one["properties"].items() if k not in drop}
        )
        props |= (self._files(one) or {}) if one["kind"] == "vertical" else {}
        self.tasks.append(_Task(name, self.case_id, recipe=recipe, properties=props))
        return None

    def _statistics(self, one: dict, free: list, key: str) -> str | None:
        if not one.get("visible"):
            return None
        own = {"source": key if one["properties"].get("source") else ""}
        here = self._set(one, None, own)
        self.tasks.append(_Task(str(one.get("name")), self.case_id, item=here, of=one))
        return here

    # ------------------------------------------------------------- the rest
    def _rest(self, free: list) -> None:
        """Items here that the view has not: off when the view's run had the output too (it
        was taken away there), else new in this run and left as they are."""
        known, roles = set(self.given.get("outputs", [])), self.given.get("roles", [])
        kinds = {i.get("kind") for i in self.given.get("items", [])}
        new = []
        for item in free:
            if not item.visible or item.kind in LEFT or item.kind in MODE_KINDS:
                continue
            of = _of(self.session, item)
            if item.kind == "basemap":
                off = bool(self.given.get("on_earth")) and "basemap" not in kinds
            elif item.kind in CUTS or item.kind in ("iso_volume", *OF_TWO, "statistics"):
                off = True  # (made by hand, not by the run)
            else:
                off = of is not None and (of["key"] in known or not of["role"])
                off = off or bool(of and of.get("main") and of["role"] in roles)
                off = off or (_is_water(item.kind, item.properties) and self._has_water())
            if off:
                self.do(SetVisible(self.session.scene, item.id, False))
            elif of is not None:
                new.append(item.name)
        if new:
            self.notes.append(f"Only in this run, shown as it opened: {', '.join(new)}")

    def _has_water(self) -> bool:
        """Whether an item of the view shows this run's water."""
        scene, of_view = self.session.scene, {i.get("id") for i in self.given.get("items", [])}
        return any(
            here in scene
            and scene.get(here).visible
            and _is_water(scene.get(here).kind, scene.get(here).properties)
            for one, here in self.ids.items()
            if one in of_view
        )

    def _scene(self) -> None:
        """The camera, the time, the light and the rest that is not of one item."""
        given = copy.deepcopy(self.view["scene"])
        lead = self.pairs[0]
        moved = _Moved(lead[0].get("box"), _box(self.session.data, lead[1]))
        if not moved.stays:
            self.notes.append(
                "The run lies elsewhere or is of another size: the camera was moved to it"
            )
            for holder, key in _cameras(given):
                holder[key] = moved.camera(holder[key])
            if given.get("quays"):
                given["quays"] = []
        given["follow"] = self._follow(given.get("follow"))
        shots = []
        for one in given.get("shots") or []:
            one["follow"] = self._follow(one.get("follow"))
            if one.get("shows"):
                items = one["shows"].get("items") or {}
                one["shows"]["items"] = {self.ids[i]: v for i, v in items.items() if i in self.ids}
            shots.append(one)
        given["shots"] = shots
        given["time"] = self._time_here(float(given.get("time") or 0.0))
        said = given.get("captions") or {}
        if any(str(said.get(k) or "").strip() for k in ("title", "subtitle", "note")):
            self.notes.append("The captions are those of the other run: look them over")
        self.do(PutView(given))

    def _follow(self, follow: dict | None) -> dict | None:
        here = self.ids.get(str(follow.get("item"))) if follow else None
        return {**follow, "item": here} if here else None

    def _time_here(self, time: float) -> float:
        """The time, within the outputs of these runs."""
        data = self.session.data
        ends = []
        for _given, case_id in self.pairs:
            for dataset in data.case(case_id).main_datasets().values():
                times = data.dataset_times(dataset)
                if len(times) > 1:
                    ends += [float(times[0]), float(times[-1])]
        return min(max(time, min(ends)), max(ends)) if ends else time


def _is_water(kind: str, props: dict) -> bool:
    return kind in ("free_surface", "amr") or (
        kind == "iso_surface" and str(props.get("iso_by")) in ("phi", "VOF")
    )


def _same_places(a, b) -> bool:
    return (a.kind, a.points, a.turned) == (b.kind, b.points, b.turned)


def _both(wanted: str, here: str) -> str:
    """The calculated fields of the view, and those of this case under other names."""
    from lagoonviz.core.calculator import parse_quietly

    names = {f.name for f in parse_quietly(wanted)}
    more = [f for f in parse_quietly(here) if f.name not in names]
    return "\n".join([str(wanted).strip(), *(f"{f.name} = {f.expression}" for f in more)]).strip()


def _paired(session: Session, given: list[dict], cases: list[str]) -> list[tuple[dict, str]]:
    """Which case of the view goes to which here. One case of the view goes to every one
    named; the models of a coupled run each to its like (its folder's name, its solver)."""
    here = []
    for case_id in cases:
        case = session.data.case(case_id)
        if case is None or case.setup_only:
            continue  # (not run yet: nothing to look at)
        folder = Path(str(session.scene.get(case_id).properties.get("path", ""))).name
        here.append((case_id, folder, _solver(case)))
    if not here:
        raise ValueError("the case has no results to show yet")
    if len(given) == 1:
        alike = [c for c in here if c[2] == given[0].get("solver")]
        return [(given[0], c[0]) for c in (alike[:1] or here[:1] if len(here) > 1 else here)]
    pairs, left = [], list(here)
    for test in (
        lambda one, c: (one.get("folder"), one.get("solver")) == c[1:],
        lambda one, c: one.get("solver") == c[2],
    ):
        for one in given:
            if any(one is p[0] for p in pairs):
                continue
            found = next((c for c in left if test(one, c)), None)
            if found is not None:
                pairs.append((one, found[0]))
                left.remove(found)
    if not pairs:
        pairs = [(one, c[0]) for one, c in zip(given, here, strict=False)]
    pairs.sort(key=lambda p: next(k for k, one in enumerate(given) if one is p[0]))
    return pairs


# ======================================================================== places
class _Moved:
    """From the box of one run to that of another (module doc, *Places*)."""

    def __init__(self, was, now) -> None:
        self.was, self.now = was, now
        self.stays = not was or not now or all(_shared(was, now, axis) >= SHARED for axis in (0, 1))

    def along(self, place: float, axis: int, low: float, high: float) -> float:
        """A place along an axis at the same share of the domain from ``low`` to ``high``."""
        if not self.was:
            return 0.5 * (low + high)
        a, b = self.was[0][axis], self.was[1][axis]
        share = (place - a) / (b - a) if b > a else 0.5
        return low + min(max(share, 0.0), 1.0) * (high - low)

    def camera(self, state: dict | None) -> dict | None:
        """A camera that sees this box as the other saw its own."""
        if not isinstance(state, dict) or self.stays or "position" not in state:
            return state
        size = [math.dist(*(c[:2] for c in box)) for box in (self.was, self.now)]
        scale = size[1] / size[0] if size[0] > 0 and size[1] > 0 else 1.0
        was, now = (
            [0.5 * (a + b) for a, b in zip(*box, strict=True)] for box in (self.was, self.now)
        )
        out = copy.deepcopy(state)
        out["position"] = [
            m + scale * (float(p) - w) for p, w, m in zip(state["position"], was, now, strict=True)
        ]
        for key in ("width", "height", "depth"):
            if isinstance(out.get(key), int | float):
                out[key] = scale * float(out[key])
        if out.get("depth_range") is not None:
            out["depth_range"] = None
        return out


def _shared(a, b, axis: int) -> float:
    """How much of their extent along an axis two boxes have in common (0 to 1)."""
    low, high = max(a[0][axis], b[0][axis]), min(a[1][axis], b[1][axis])
    whole = max(a[1][axis], b[1][axis]) - min(a[0][axis], b[0][axis])
    return 1.0 if whole <= 0 else max(high - low, 0.0) / whole


def _cameras(view: dict):
    """Every camera in a view: (what holds it, its key)."""
    yield view, "camera"
    for key in view.get("camera_keys") or []:
        yield key, "state"
    for one in view.get("shots") or []:
        yield one, "view"
        if one.get("to"):
            yield one, "to"
    if view.get("follow"):
        yield view["follow"], "view"


# ======================================================================== read from the outputs
@dataclass
class _Task:
    """Something to make of this run's outputs: a placed section, or a statistics map."""

    name: str
    case: str
    recipe: Any = None
    item: str = ""
    properties: dict = field(default_factory=dict)
    of: dict = field(default_factory=dict)
    job: Any = None


class Work:
    """What a view needs read from the outputs: :meth:`run` does it (it may run in a worker
    thread), then :meth:`finish` in the session's thread shows it, in the same undo step."""

    def __init__(self, session: Session, tasks: list[_Task], applied: Applied) -> None:
        self.session, self.applied = session, applied
        self.step, self.script = None, ""
        self.tasks: list[_Task] = []
        self._gone: list[_Task] = []
        for task in tasks:
            try:
                if task.item:
                    task.job = session.statistics_job(task.item)
                else:
                    task.job = session.sampling_job(task.recipe, case=task.case, **task.properties)
                self.tasks.append(task)
            except (KeyError, OSError, ValueError) as error:
                self._fails(task, error)

    def _fails(self, task: _Task, error) -> None:
        self.applied.notes.append(f"{task.name}: {error}")
        self._gone.append(task)

    def __len__(self) -> int:
        return len(self.tasks)

    def names(self) -> list[str]:
        return [t.name for t in self.tasks]

    def run(self, progress=None) -> None:
        for k, task in enumerate(list(self.tasks)):

            def tell(fraction: float, text: str = "", k=k, name=task.name) -> None:
                if progress is not None:
                    progress((k + fraction) / len(self.tasks), f"{name}: {text}")

            try:
                task.job.run(tell)
            except (KeyError, OSError, ValueError) as error:
                self._fails(task, error)

    def finish(self) -> Applied:
        """Show what was read; taken out again: what could not be."""
        with self._in_its_step(self.script) as there:
            for task in self.tasks if there else ():
                if task not in self._gone and (not task.item or task.item in self.session.scene):
                    task.job.finish()
            self._take_out(self._gone)
        self.applied.work = None
        return self.applied

    def drop(self) -> Applied:
        """Nothing was read (cancelled): the view without these items."""
        named = ", ".join(self.names())
        with self._in_its_step(f"{self.script}  # without {named}"):
            self._take_out([*self.tasks, *self._gone])
        self.applied.notes.append(f"Not read from the outputs: {named}")
        self.applied.work = None
        return self.applied

    @contextmanager
    def _in_its_step(self, script: str):
        """More of the undo step the view was given in; of a step of its own when something
        was done since. Gives False when that step was undone meanwhile."""
        stack = self.session.stack
        done = stack.done
        if not any(step is self.step for step in done):
            yield False
            return
        if done[-1] is not self.step:
            script = "# what the view needed was read"  # (the script's line reads it at once)
        with stack.as_one(script, "Same view", self.step):
            yield True

    def _take_out(self, tasks: list[_Task]) -> None:
        for task in tasks:
            if task.item and task.item in self.session.scene:
                self.session.stack.execute(RemoveItem(task.item))


def runs_beside(session: Session, case_id: str, most: int = 300) -> list[Path]:
    """The runs in the folder a case lies in (folders with results, stores), by their names;
    of a coupled run's model those beside the coupled run. Not the case itself."""
    from lagoonviz.core.coupling import model_folders
    from lagoonviz.core.remote import is_remote
    from lagoonviz.core.runs import has_results

    given = str(session.scene.get(case_id).properties.get("path", ""))
    own = Path(given) if given.endswith(".lagoon") else session.data.case_folder(case_id)
    if own is None or is_remote(given):
        return []
    if Path(own) in model_folders(Path(own).parent):
        own = Path(own).parent
    found = []
    try:
        beside = [p for p in Path(own).parent.iterdir() if p.is_dir() and p.name[0] != "."]
    except OSError:
        return []
    for path in sorted(beside, key=_natural):
        try:
            if path == own or path.name.startswith(("REEF3D_", "LAGOON_", "DIVEMesh_")):
                continue
            if path.suffix == ".lagoon" or has_results(path) or any(path.glob("*.lagoon")):
                found.append(path)
        except OSError:  # (not ours to read)
            continue
        if len(found) >= most:
            break
    return found


def _natural(path: Path) -> list:
    """run_2 before run_10."""
    import re

    return [(0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in
            re.split(r"(\d+)", path.name) if p]  # fmt: skip
