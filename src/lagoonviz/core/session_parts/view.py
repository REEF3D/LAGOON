# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What is seen and how: time, camera and its path, sun, sky, looks, legend, captions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from lagoonviz.core.session_parts.common import direction_of, sun_vector


class ViewPart:
    """A part of :class:`Session` (module doc)."""

    def set_time(self, time: float) -> None:
        """Move the current time. View state: not an undo step."""
        self.scene.set_time(time)

    def set_plan_view(self, on: bool, side: str | None = None) -> None:
        """2D: orthographic, no rotation. From the top (``side="top"``) every item is
        drawn flat (the free surface as a plane coloured by its values over the bed);
        from the "front", "back", "right" or "left" it is an elevation of the shapes.
        ``side=None`` keeps the side. View state: not an undo step."""
        self.scene.set_plan_view(on, side)

    # ------------------------------------------------------------- camera path
    def add_camera_key(self, time: float | None = None, state: dict[str, Any] | None = None) -> int:
        """A camera keyframe: the camera ``state`` (default: the saved view) at ``time``
        (default: now); a key at the same time is replaced. Turns the camera path on.
        Returns the number of keys. View state: not an undo step."""
        state = state if state is not None else self.scene.camera
        if not state:
            raise ValueError("no camera to key: show the 3D view first")
        when = self.scene.time if time is None else float(time)
        keys = [k for k in self.scene.camera_keys if abs(k["time"] - when) > 1e-9]
        keys.append({"time": when, "state": dict(state)})
        self.scene.set_camera_keys(keys, path=True)
        return len(self.scene.camera_keys)

    def remove_camera_key(self, time: float | None = None) -> bool:
        """Remove the keyframe at ``time`` (default: now); False if there is none."""
        when = self.scene.time if time is None else float(time)
        keys = [k for k in self.scene.camera_keys if abs(k["time"] - when) > 1e-6]
        if len(keys) == len(self.scene.camera_keys):
            return False
        self.scene.set_camera_keys(keys, path=self.scene.camera_path and bool(keys))
        return True

    def orbit_camera(
        self,
        degrees: float = 360.0,
        start: float | None = None,
        end: float | None = None,
        centre=None,
    ) -> int:
        """Camera keyframes that take the saved view around the scene: ``degrees``
        about the vertical axis through ``centre`` (default: the middle of the data
        shown now) from ``start`` to ``end`` (default: the timeline's first and last
        frame). Replaces the keyframes there were; turns the camera path on. Returns
        the number of keys."""
        from lagoonviz.core.camera_path import orbit_keys

        state = self.scene.camera
        if not state:
            raise ValueError("no camera to orbit with: show the 3D view first")
        if start is None or end is None:
            times = self.data.timeline()[0]
            if not len(times):
                raise ValueError("no timeline: open a case, or give start and end")
            start = float(times[0]) if start is None else start
            end = float(times[-1]) if end is None else end
        if centre is None:
            centre = self.data_centre()
            if centre is None:
                raise ValueError("nothing shown to orbit around: give a centre")
        keys = orbit_keys(state, centre, float(start), float(end), float(degrees))
        self.scene.set_camera_keys([k.to_dict() for k in keys], path=True)
        return len(keys)

    def data_centre(self):
        """The middle of the box of the visible data at the current time, or None."""
        import numpy as np

        lows, highs = [], []
        for item_id in self.data.data_items():
            if not self.scene.get(item_id).visible:
                continue
            mesh = self.data.load(item_id)
            if mesh is None:
                continue
            points = np.asarray(self.data.display(item_id, mesh).positions, float).reshape(-1, 3)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                lows.append(points.min(axis=0))
                highs.append(points.max(axis=0))
        if not lows:
            return None
        return ((np.min(lows, axis=0) + np.max(highs, axis=0)) / 2).tolist()

    def clear_camera_keys(self) -> None:
        self.scene.set_camera_keys([], path=False)

    def set_camera_path(self, on: bool) -> None:
        """Follow the camera path through the keyframes (views and films), or not."""
        self.scene.set_camera_keys(self.scene.camera_keys, path=bool(on))

    def camera_at(self, time: float | None = None) -> dict[str, Any] | None:
        """The camera on the path at a time (default: now), or that which goes with a body
        (:meth:`follow_body`); None when the camera path is off or there are no keys. While
        a shot of a film is looked at: that shot's."""
        if self.previewed_shot is not None and self.previewed_shot < len(self.scene.shots):
            from lagoonviz.core.shots import camera_of

            one = self.scene.shots[self.previewed_shot]
            now = self.scene.time if time is None else float(time)
            return camera_of(one, now, self.follower)
        follow = self.scene.follow
        body = self.follower(follow) if follow else None
        if body is not None:
            from lagoonviz.core.follow import camera

            now = self.scene.time if time is None else float(time)
            return camera(body, follow["mount"], now, follow["view"], follow["time"])
        if not self.scene.camera_path or not self.scene.camera_keys:
            return None
        from lagoonviz.core.camera_path import CameraKey, camera_at

        keys = [CameraKey.from_dict(k) for k in self.scene.camera_keys]
        return camera_at(keys, self.scene.time if time is None else float(time))

    def follow_body(
        self, item: str | None, mount: str = "chase", view: dict[str, Any] | None = None
    ) -> None:
        """The camera goes with a body (:mod:`lagoonviz.core.follow`): an item with a run's
        floating bodies, or one moved by a file; None: with none. ``mount``: "chase" (behind
        and above it), "side", "on board", or "as set": ``view`` (default: the saved view) as
        it is now, going along. In the 3D view and in films; the camera path is off then.
        View state: not an undo step."""
        if item is None:
            self.scene.set_follow(None)
            return
        follow = {"item": item, "mount": mount}
        self._body_to_follow(follow)  # (what is wrong is said here)
        view = view if view is not None else self.scene.camera
        if not view:
            raise ValueError("no camera to follow with: show the 3D view first")
        if self.scene.camera_path:
            self.set_camera_path(False)
        self.scene.set_follow(follow, view, self.scene.time)

    def bodies_to_follow(self) -> list[str]:
        """The items a camera can go with: shown bodies that have data."""
        from lagoonviz.core.follow import KINDS

        return [
            item.id
            for item in self.scene
            if item.kind in KINDS and self.data.shown(item.id) and self.data.dataset(item.id)
        ]

    def _body_to_follow(self, follow: dict):
        from lagoonviz.core.follow import Follower

        item, part = follow["item"], int(follow.get("part") or 0)
        if item not in self.scene:
            raise ValueError(f"no item {item!r} to follow")
        dataset = self.data.dataset(item)
        kept = self._followers.get((item, part))
        if kept is None or dataset is None or kept.signature() != (id(dataset), len(dataset)):
            kept = self._followers[item, part] = Follower(self, item, part)
        return kept

    def follower(self, follow: dict | None):
        """The body (:class:`~lagoonviz.core.follow.Follower`) that a camera follows; None if
        there is none, or none any more."""
        if not follow:
            return None
        try:
            return self._body_to_follow(follow)
        except (OSError, ValueError, KeyError, IndexError):
            return None

    def add_shot(
        self,
        start: float,
        end: float,
        speed: float = 1.0,
        name: str = "",
        view: dict[str, Any] | None = None,
        to: dict[str, Any] | None = None,
        fade: float = 0.0,
        follow: dict[str, Any] | str | None = None,
        captions: dict[str, Any] | None = None,
        shows: dict[str, Any] | str | None = None,
    ) -> int:
        """A shot of a film (lagoonviz.core.shots): the part of the run from ``start`` to
        ``end`` (times), at ``speed`` times the real speed, seen from the camera state
        ``view`` (default: the saved view), on its way to the state ``to`` (None: standing
        still); ``fade``: seconds from and to black; ``follow``: the item of a body that the
        camera goes with, or {"item": it, "mount": "as set", "chase", "side" or "on board"}
        (:meth:`follow_body`). ``captions``: its own words and numbers, as for
        :meth:`set_captions`, in place of the film's (its logo stays). ``shows``: "now", the
        items ticked now and their colours, whatever they are when it is filmed, or a dict
        (lagoonviz.core.shots.shown_now); None: as they are then. ``write_movie(session, path,
        shots=True)`` films them one after the other. Returns its number. View state: not an
        undo step."""
        view = view if view is not None else self.scene.camera
        new = {"name": name, "start": start, "end": end, "speed": speed, "view": view, "to": to}
        follow = {"item": follow} if isinstance(follow, str) else follow
        new |= {"fade": fade, "follow": follow, "captions": captions, "shows": self._shows(shows)}
        self.scene.set_shots([*self.scene.shots, new])
        return len(self.scene.shots) - 1

    def _shows(self, shows):
        from lagoonviz.core.shots import shown_now

        if shows == "now":
            return shown_now(self)
        if isinstance(shows, str):
            raise ValueError(f'shows: "now", a dict or None, got {shows!r}')
        return shows

    def suggest_shots(self, add: bool = False) -> int:
        """Shots that suit the open case, found from its results
        (:mod:`lagoonviz.core.auto_film`): an overview, a flight along the structure or the
        shore, a close-up at the largest wave and others. They take the place of the shots
        there are, or with ``add`` come after them. ``write_movie(session, path, shots=True)``
        films them. Returns how many; 0 without water in the results. View state: not an undo
        step."""
        from lagoonviz.core.auto_film import suggest

        found = suggest(self)
        if found:
            self.scene.set_shots([*(self.scene.shots if add else []), *found])
        return len(found)

    def change_shot(self, number: int, **values) -> dict:
        """Change some values of a shot (as for :meth:`add_shot`); returns it."""
        if "shows" in values:
            values["shows"] = self._shows(values["shows"])
        shots = [dict(s) for s in self.scene.shots]
        shots[number] |= values
        self.scene.set_shots(shots)
        return self.scene.shots[number]

    def move_shot(self, number: int, by: int) -> int:
        """Put a shot ``by`` places later (earlier: below 0); returns its new number."""
        shots = list(self.scene.shots)
        place = min(max(number + by, 0), len(shots) - 1)
        shots.insert(place, shots.pop(number))
        self.scene.set_shots(shots)
        return place

    def remove_shot(self, number: int = -1) -> None:
        shots = list(self.scene.shots)
        del shots[number]
        self.scene.set_shots(shots)

    def set_sun(self, azimuth: float | None = None, elevation: float | None = None) -> None:
        """Put the sun at ``azimuth`` degrees (from +x towards +y: 0 shines from +x,
        90 from +y) and ``elevation`` degrees above the horizon; both None: where the
        look puts it. It lights the 3D view, films and path tracing alike. View state:
        not an undo step."""
        if azimuth is None and elevation is None:
            self.scene.set_sun(None)
            return
        current = self.sun_angles()
        self.scene.set_sun(
            (
                current[0] if azimuth is None else float(azimuth),
                current[1] if elevation is None else float(elevation),
            )
        )

    def set_time_of_day(
        self,
        hour: float | None = None,
        date: tuple[int, int] | None = None,
        latitude: float | None = None,
        until: float | None = None,
        real: bool = False,
    ) -> None:
        """Put the sun where it is at an ``hour`` (solar time: 17.5 is half past five, at 12 it
        is in the south) of a ``date`` (month, day; None: midsummer) at a ``latitude`` (None:
        the case's, by its georeference, which also says where north is; else 60 degrees and
        +y). In the Sea and Harbour looks the light, the sky and the lamps are those of the
        hour, from dawn to night with a full moon. ``until``: the hour at the end of the run
        (past 24: on the next day), so a film goes through the day; ``real``: the clock goes
        with the run's own seconds. ``hour`` None: no clock. :meth:`set_sun` ends it too.
        View state: not an undo step."""
        from lagoonviz.core.daytime import Clock

        if hour is None:
            self.scene.set_clock(None)
            return
        month, day = date if date is not None else (6, 21)
        self.scene.set_clock(
            Clock(
                float(hour),
                int(month),
                int(day),
                None if latitude is None else float(latitude),
                None if until is None else float(until),
                bool(real),
            )
        )
        if self.scene.sky in ("evening", "night"):  # the clock says when it is
            self.scene.set_sky(None)

    def place_on_earth(self) -> tuple[float, float | None]:
        """(north, latitude) of the first case that lies somewhere: north as degrees from +x
        towards +y; (90, None) without a georeference."""
        for item in self.scene:
            if item.kind != "case":
                continue
            try:
                north = self.data.backgrounds.north(item.id)
                georef = self.data.place(item.id)
                if north is None or georef is None:
                    continue
                from lagoonviz.core.geo.crs import transformer

                _, latitude = transformer(georef.crs, "EPSG:4326")(*georef.to_world(0.0, 0.0))
                return math.degrees(math.atan2(north[1], north[0])), float(latitude)
            except Exception:  # noqa: BLE001 (a bad georef.json: as without one)
                continue
        return 90.0, None

    def hour_of_day(self) -> float | None:
        """The hour the clock shows at the session's time; None without a clock."""
        if self.scene.clock is None:
            return None
        start, end, _ = self.data.time_range()
        return self.scene.clock.hour_at(self.scene.time, start, end)

    def set_sky(self, sky: str | None = None) -> None:
        """The sky of the Sea and Harbour looks: "clear", "fair", "cloudy", "overcast", "hazy",
        "storm" (with rain and mist), "evening" or "night"
        (None: the look's own, fair and hazy). It sets the clouds, the light on the scene
        and what the water mirrors. View state: not an undo step."""
        self.scene.set_sky(sky)

    def set_sea_look(
        self,
        ocean: bool | None = None,
        spray: bool | None = None,
        grass: bool | None = None,
        ripples: float | None = None,
        spray_strength: float | None = None,
        land: bool | None = None,
        trees: bool | None = None,
        wind: bool | None = None,
        film: bool | None = None,
        results: float | None = None,
        lines: bool | None = None,
        loads: bool | None = None,
        forces: bool | None = None,
        camera: bool | None = None,
        cloud_shadows: bool | None = None,
        clouds: bool | None = None,
        wake: bool | None = None,
        real: bool | None = None,
        look: str | None = None,
        houses: bool | None = None,
        mountains: float | None = None,
        skerries: bool | None = None,
        rapids: bool | None = None,
        wet: bool | None = None,
        rollers: bool | None = None,
        lips: bool | None = None,
        mud: float | None = None,
        debris: float | None = None,
        people: float | None = None,
        cars: float | None = None,
        depths: float | None = None,
        season: str | None = None,
        rain: float | None = None,
        mist: float | None = None,
        rubble: bool | None = None,
        rotor_wash: bool | None = None,
        whitecaps: float | None = None,
        weathering: bool | None = None,
        lens: bool | None = None,
        buildings: bool | None = None,
        streets: bool | None = None,
        foam: float | None = None,
        foam_life: float | None = None,
        wind_waves: float | None = None,
        hall: bool | None = None,
        fittings: bool | None = None,
        caustics: bool | None = None,
        soft_light: float | None = None,
    ) -> dict[str, bool | float]:
        """What the Sea and Harbour looks draw besides the results: the ``ocean`` round the domain
        out to the horizon, the ``spray``, ``land`` beyond the domain (with grass, trees
        and houses unless these are switched off), ``grass`` on land above the beach,
        ``trees``, ``houses``, and the ``film`` tones (the last five by themselves in the Harbour
        look only; with ``look``, "sea", "harbour" or "wave_basin", they are set for that look
        alone);
        ``wind`` moves the trees with the run's time;
        how strong the ``ripples`` are, the short waves drawn on the water (0: none, 1: as
        by default, at most 2), and how high the spray is thrown, its ``spray_strength``
        (the same, at most 5). ``results`` (0 to 1) tints the realistic water by the free
        surface's variable, ``lines`` draws its contour lines and ``loads`` colours the
        mooring lines by their tension; ``forces`` draws the water's force on each
        floating body as an arrow; ``camera``: contrast and glow as in a photograph;
        ``cloud_shadows`` lie on land and sea where the sky has
        clouds; ``clouds`` move over the sky in films; ``wake``: the ship waves that the
        grid is too coarse for, from linear theory; ``real``: the
        surroundings from map data (:mod:`lagoonviz.core.surroundings`), for a case with a
        georeference; ``mountains``: how high they are behind that land [m], as along the
        Norwegian coast (0: a flat coast, at most 1500); ``skerries``: low rocky islands in
        front of it; ``rapids``: white water on standing waves and hydraulic jumps, estimated
        from the surface flow (:mod:`lagoonviz.core.rapids`); ``rubble``: loose stones on
        steep banks (:mod:`lagoonviz.core.rubble`); ``rotor_wash``: the spray of CORAL's
        helicopters; how many ``whitecaps`` break in the wind (0: none, as by default; 1: as
        at 16 m/s, at most 2); ``weathering``: plates, joints, dirt and rust on painted
        bodies; ``lens``: contrast, glow and grain of a film camera; ``buildings``: those
        in the run's bed and among its solids with windows and roofs
        (:mod:`lagoonviz.core.buildings`, :mod:`lagoonviz.core.solid_buildings`), and
        ``streets`` between them (:mod:`lagoonviz.core.streets`); how much ``foam`` lies on the
        water (0: none, 1: as by default, at most 2) and how long it lasts, its ``foam_life``
        (the same, at most 3; 0: only where the water breaks now); ``wind_waves``: the
        significant height [m] of short waves of the wind drawn on the water with real heights,
        lower where the run's own waves are (:mod:`lagoonviz.core.wind_waves`; at most 3);
        ``lips``: steep breaking crests overturn (:mod:`lagoonviz.core.lips`).
        Of the Wave basin look only (``look="wave_basin"``): the ``hall`` round the domain,
        its ``fittings`` (wave maker, railing, cabinets), the ``caustics``, the net of light on
        the floor, and the ``soft_light`` (0 to 1): how far the light of lamps and windows is
        spread, so that the water does not mirror their shapes. It has no surroundings and no
        weather, and keeps its ``ripples`` and ``weathering`` for itself.
        None: as it is.
        Returns all as they are then in the ``look`` (None: the Sea look). View state: not
        an undo step."""
        from lagoonviz.core.looks import looks_own, sea_options

        given = {
            "ocean": ocean,
            "spray": spray,
            "grass": grass,
            "ripples": ripples,
            "spray_strength": spray_strength,
            "land": land,
            "trees": trees,
            "wind": wind,
            "houses": houses,
            "film": film,
            "results": results,
            "lines": lines,
            "loads": loads,
            "forces": forces,
            "camera": camera,
            "cloud_shadows": cloud_shadows,
            "clouds": clouds,
            "wake": wake,
            "real": real,
            "mountains": mountains,
            "skerries": skerries,
            "rapids": rapids,
            "wet": wet,
            "rollers": rollers,
            "lips": lips,
            "mud": mud,
            "debris": debris,
            "people": people,
            "cars": cars,
            "depths": depths,
            "season": season,
            "rain": rain,
            "mist": mist,
            "rubble": rubble,
            "rotor_wash": rotor_wash,
            "whitecaps": whitecaps,
            "weathering": weathering,
            "lens": lens,
            "buildings": buildings,
            "streets": streets,
            "foam": foam,
            "foam_life": foam_life,
            "wind_waves": wind_waves,
            "hall": hall,
            "fittings": fittings,
            "caustics": caustics,
            "soft_light": soft_light,
        }
        given = {name: value for name, value in given.items() if value is not None}
        if given:
            before = dict(self.scene.sea_look)
            looks = {k: dict(v) for k, v in before.pop("looks", {}).items()}
            for name, value in given.items():
                if look is not None and name in looks_own(look):
                    looks.setdefault(look, {})[name] = value
                else:  # for all looks, but what one has for itself
                    before[name] = value
                    for other, own in looks.items():
                        if look is None or name not in looks_own(other):
                            own.pop(name, None)
            self.scene.set_sea_look(before | {"looks": looks})
        return sea_options(self.scene.sea_look, look)

    def add_quay(self, start, end, deep: float = 150.0, top: float | None = None) -> dict:
        """Draw a quay with a container terminal in the Harbour and Sea looks: its edge from
        ``start`` to ``end`` (x, y), the terminal ``deep`` [m] on the land behind it, ``top``
        its height [m] (None: as high as the land there). The water is on the deeper side,
        as the bed has it; without a bed on the right-hand side, seen from ``start``. Drawn
        only: REEF3D does not know of it. Returns the quay. View state: not an undo step."""
        from lagoonviz.core.scenery import water_on_the_left

        quay = {"start": start, "end": end, "deep": deep, "top": top}
        for item in self.scene:
            if item.kind == "bathymetry":
                mesh = self.data.load(item.id)
                if mesh is not None and water_on_the_left(start, end, mesh.points):
                    quay |= {"start": end, "end": start}
                break
        self.scene.set_quays([*self.scene.quays, quay])
        return self.scene.quays[-1]

    def remove_quay(self, index: int = -1) -> None:
        """Take one of the quays drawn (``session.scene.quays``) away, the last by default."""
        quays = list(self.scene.quays)
        del quays[index]
        self.scene.set_quays(quays)

    def set_play_range(self, start: float | None = None, end: float | None = None) -> None:
        """Play only the part of the timeline from ``start`` to ``end`` (times); both
        None: all of it. Playback, films and the export dialog keep to it. View state:
        not an undo step."""
        if start is None and end is None:
            self.scene.set_play_range(None)
            return
        times = self.data.timeline()[0]
        first = float(times[0]) if len(times) else 0.0
        last = float(times[-1]) if len(times) else first
        self.scene.set_play_range(
            (first if start is None else float(start), last if end is None else float(end))
        )

    def set_legend(self, **settings) -> dict:
        """Where films and saved images put the colour bars and the time, and how they
        look; the 3D view's bars on or off (lagoonviz.core.legend.LAYOUT): ``bars``
        (a corner: "lower left", "lower right", "upper left", "upper right"),
        ``time`` (a corner or "off"), ``length`` (of the image's width), ``thickness``
        and ``text`` (1: as by default), ``box`` (a light box behind them), ``view``
        ("below the view" or "off"). ``reset=True`` first goes back to the defaults.
        Each bar's title, numbers and ticks are the item's (``legend_*``). View
        state: not an undo step. Returns the whole layout."""
        from lagoonviz.core.legend import layout

        reset = bool(settings.pop("reset", False))
        current = {} if reset else dict(self.scene.legend)
        current.update(settings)
        self.scene.set_legend(current)
        return layout(self.scene.legend)

    def set_captions(self, **settings) -> dict:
        """Words and numbers on films and saved images (lagoonviz.core.captions): a
        ``title``, a ``subtitle``, a ``note`` (lower right), their ``size`` (1: as by
        default) and ``numbers``, a list of dicts along the lower edge, each read from a
        time series of the run at the picture's time:

            session.set_captions(
                title="REEF3D::SFLOW + CORAL",
                numbers=[
                    {"label": "Passing ship", "value": 8, "unit": "knots", "decimals": 0},
                    {"label": "Highest load in its lines", "source": "coral_berth",
                     "columns": "peg_*_tension", "factor": 1e-3, "unit": "kN", "decimals": 0},
                ],
            )

        And a ``logo``: "REEF3D", "LAGOON" or a picture file (PNG with a transparent ground, or
        JPEG), in the corner ``logo_corner`` ("upper right" by default), ``logo_size`` (1: as by
        default), on a light plate or not (``logo_plate``).

        What is not given stays; ``reset=True`` first takes all away. Returns them. View
        state: not an undo step."""
        from lagoonviz.core.captions import LOGOS, captions

        logo = str(settings.get("logo") or "").strip()
        if logo in (self.scene.captions.get("logo"), ""):  # (as it is, or none)
            pass
        elif logo.lower() not in [k.lower() for k in LOGOS]:
            file = Path(logo).expanduser()
            if not file.is_file():
                raise ValueError(f"no picture {file}; LAGOON has {' and '.join(LOGOS)}")
            settings["logo"] = str(file.resolve())
        reset = bool(settings.pop("reset", False))
        self.scene.set_captions(({} if reset else dict(self.scene.captions)) | settings)
        return captions(self.scene.captions)

    def legend_layout(self) -> dict:
        """The whole legend layout (:meth:`set_legend`)."""
        from lagoonviz.core.legend import layout

        return layout(self.scene.legend)

    def sun_angles(self, look: str | None = None) -> tuple[float, float]:
        """(azimuth, elevation) of the sun in degrees: the session's (by the clock at its
        time, below the horizon at night), else the look's."""
        if self.scene.clock is not None:
            start, end, _ = self.data.time_range()
            return self.scene.clock.sun(self.scene.time, start, end, *self.place_on_earth())
        if self.scene.sun is not None:
            return self.scene.sun
        x, y, z = sun_vector(look)
        return math.degrees(math.atan2(y, x)) % 360.0, math.degrees(math.asin(z))

    def sun_direction(self) -> tuple[float, float, float] | None:
        """The unit vector towards the session's sun, or None (the look's own)."""
        if self.scene.sun is None and self.scene.clock is None:
            return None
        return direction_of(*self.sun_angles())

    def set_camera(self, state: dict[str, Any] | None) -> None:
        """Remember the 3D view (saved with the session). View state: not an undo step."""
        self.scene.camera = dict(state) if state else None
        if state and self.scene.follow:  # as it is now, it goes along from here
            self.scene.follow |= {"view": dict(state), "time": self.scene.time}
