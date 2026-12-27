# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""View → Shots: the shots of a film, one after the other (lagoonviz.core.shots).

*Add this view* makes a shot from the camera and the time shown; *Ends here* gives it the
view and time shown as its end, so the camera travels there; *Goes with* puts it behind,
beside or on board a floating body. *Colours as now* keeps which items are seen now and
their colours for the shot, *Captions...* gives it words of its own. Double-click a row, or *Look*,
goes to its start; *Play* plays it in the 3D view with its camera. *Suggest shots* finds
shots from the results (lagoonviz.core.auto_film). Kept with the session.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core import Session
from lagoonviz.core.shots import camera_of, seconds

#: how a camera goes with a body (lagoonviz.core.follow.MOUNTS), in words
MOUNT_TEXTS = {
    "as set": "As the view is now",
    "chase": "Behind it",
    "side": "Beside it",
    "on board": "On board",
}

HEADS = ("Name", "From t", "To t", "Speed", "Fade [s]", "Camera", "Shows", "In the film")
TIPS = (
    "",
    "The time of the run at its start",
    "The time of the run at its end",
    "Times the real speed",
    "Seconds from black and to black; 0: a cut",
    "Stands still, travels to the view at its end, or goes with a body",
    "The items and colours of the 3D view as they are when it is filmed, or its own; and "
    "whether it has captions of its own",
    "How long it is in the film",
)


class ShotsDialog(QDialog):
    def __init__(
        self, window: QWidget, session: Session, view_state, play, set_view, film=None
    ) -> None:
        """``view_state()``: the 3D view's camera now; ``play(on)``: plays or stops;
        ``set_view(state)``: puts the 3D view's camera there; ``film()``: asks where to and
        films the shots."""
        super().__init__(window)
        self.setWindowTitle("Shots for films")
        self.session = session
        self._view_state, self._play, self._set_view = view_state, play, set_view
        self._film = film
        self._quiet = False
        self._range_before: tuple | None = None
        box = QVBoxLayout(self)
        self.table = QTableWidget(0, len(HEADS))
        self.table.setHorizontalHeaderLabels(HEADS)
        for k, tip in enumerate(TIPS):
            self.table.horizontalHeaderItem(k).setToolTip(tip)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setMinimumSize(820, 220)
        self.table.itemSelectionChanged.connect(self._enable)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self.go(end=False))
        box.addWidget(self.table)
        self.buttons: dict[str, QPushButton] = {}
        for row in (
            (
                ("suggest", "Suggest shots", "Shots that suit this case, found from its results: "
                 "an overview, along the structure or the shore, the largest wave from near, and "
                 "back out. They take the place of those in the list"),
                ("add", "Add this view", "A new shot from the camera and the time shown"),
                ("ends", "Ends here", "The camera travels to the view, and the shot to the time, "
                 "shown now"),
                ("still", "Stand still", "The camera stays where the shot starts"),
                ("follow", "Goes with", "The camera goes with a floating body of the results, or "
                 "one moved by a file"),
                ("retake", "Starts here", "The shot starts with the view and the time shown now"),
                ("colours", "Colours as now", "The shot shows the items ticked now in the "
                 "colours they have now, and the Sea and Harbour looks as they are set now, "
                 "whatever is changed later. Pressed: it does; press again to let it go"),
                ("captions", "Captions...", "A title, a note and numbers for this shot alone"),
            ),
            (
                ("look", "Look at start", "Go to the shot's first picture"),
                ("look_end", "Look at end", "Go to the shot's last picture"),
                ("play", "Play", "Play this shot in the 3D view, with its camera"),
                ("up", "Earlier", ""),
                ("down", "Later", ""),
                ("remove", "Remove", ""),
                ("film", "Film them...", "Export the shots as one film"),
            ),
        ):  # fmt: skip
            line = QHBoxLayout()
            for key, text, tip in row:
                button = self.buttons[key] = QPushButton(text)
                button.setToolTip(tip)
                button.clicked.connect(lambda _on=False, k=key: self._do(k))
                line.addWidget(button)
            line.addStretch(1)
            box.addLayout(line)
        self.buttons["play"].setCheckable(True)
        self.buttons["colours"].setCheckable(True)
        self.captions = None  # the window with a shot's captions
        self.follow_menu = QMenu(self)
        self.follow_menu.aboutToShow.connect(self._fill_follow_menu)
        self.buttons["follow"].setMenu(self.follow_menu)
        self.summary = QLabel()
        box.addWidget(self.summary)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.close)
        box.addWidget(close)
        self.show_shots()

    # ------------------------------------------------------------- showing
    def on_scene(self, event: str, _item: str = "") -> None:
        if event in ("shots", "reset") and not self._quiet:
            self.show_shots()

    @property
    def row(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def show_shots(self, row: int | None = None) -> None:
        shots = self.session.scene.shots
        row = self.row if row is None else row
        self._quiet = True
        try:
            self.table.setRowCount(len(shots))
            for k, one in enumerate(shots):
                name = QLineEdit(one["name"])
                name.setPlaceholderText(f"Shot {k + 1}")
                name.editingFinished.connect(lambda n=name, k=k: self._change(k, name=n.text()))
                self.table.setCellWidget(k, 0, name)
                for column, key in ((1, "start"), (2, "end"), (3, "speed"), (4, "fade")):
                    self.table.setCellWidget(k, column, self._number(k, key, one[key]))
                camera, shows = self._camera_text(one), self._shows_text(one)
                for column, text in ((5, camera), (6, shows), (7, f"{seconds(one):.1f} s")):
                    item = QTableWidgetItem(text)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    self.table.setItem(k, column, item)
        finally:
            self._quiet = False
        if shots:
            self.table.selectRow(min(max(row, 0), len(shots) - 1))
        long = sum(seconds(s) for s in shots)
        self.summary.setText(
            f"{len(shots)} shot{'s' if len(shots) > 1 else ''}, {long:.1f} s. "
            "File → Export animation films them."
            if shots
            else "Set the 3D view and the time, then Add this view; or Suggest shots."
        )
        self._enable()

    def _camera_text(self, one: dict) -> str:
        follow = one["follow"]
        if follow:
            scene = self.session.scene
            name = scene.get(follow["item"]).name if follow["item"] in scene else "a body gone"
            how = {"as set": "goes with", "chase": "behind", "side": "beside"}
            return f"{how.get(follow['mount'], 'on board')} {name}"
        return "travels" if one["to"] else "stands still"

    def _shows_text(self, one: dict) -> str:
        """What a shot shows, in short: by what its items are coloured."""
        words = []
        if one["shows"] is not None:
            scene, by = self.session.scene, []
            for item_id, values in one["shows"]["items"].items():
                if not values.get("visible") or item_id not in scene:
                    continue
                variable = values.get("variable")
                if variable not in (None, "", "none"):
                    label = scene.get(item_id).name
                    by.append(f"{label}: {variable}")
            words.append(", ".join(by[:2]) + (", ..." if len(by) > 2 else "") or "own colours")
        if one["captions"] is not None:
            words.append("own captions")
        return "; ".join(words) or "as the 3D view"

    def _fill_follow_menu(self) -> None:
        menu, row = self.follow_menu, self.row
        menu.clear()
        menu.addAction("None", lambda: self._change(row, follow=None))
        for item_id in self.session.bodies_to_follow():
            sub = menu.addMenu(self.session.scene.get(item_id).name)
            for mount, text in MOUNT_TEXTS.items():
                sub.addAction(
                    text,
                    lambda i=item_id, m=mount: self._change(row, follow={"item": i, "mount": m}),
                )

    def _number(self, k: int, key: str, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(*{"speed": (0.01, 1e6), "fade": (0.0, 5.0)}.get(key, (-1e9, 1e9)))
        spin.setDecimals(2)
        spin.setSingleStep(0.1 if key == "fade" else 1.0)
        spin.setKeyboardTracking(False)
        spin.setValue(value)
        spin.valueChanged.connect(lambda v: self._change(k, **{key: v}))
        return spin

    def _enable(self) -> None:
        shots, row = self.session.scene.shots, self.row
        one = shots[row] if 0 <= row < len(shots) else None
        for key, button in self.buttons.items():
            button.setEnabled(key in ("add", "suggest") or one is not None)
        self.buttons["still"].setEnabled(one is not None and one["to"] is not None)
        self.buttons["colours"].setChecked(one is not None and one["shows"] is not None)
        self.buttons["up"].setEnabled(row > 0)
        self.buttons["down"].setEnabled(0 <= row < len(shots) - 1)

    # ------------------------------------------------------------- changing
    def _change(self, row: int, **values) -> None:
        if self._quiet or not 0 <= row < len(self.session.scene.shots):
            return
        try:
            self.session.change_shot(row, **values)
        except ValueError as error:
            self.show_shots(row)
            self.summary.setText(str(error).capitalize() + ".")

    def _times(self) -> tuple[float, float]:
        times = self.session.data.timeline()[0]
        return (float(times[0]), float(times[-1])) if len(times) else (0.0, 1.0)

    def _do(self, key: str) -> None:
        row, session, now = self.row, self.session, float(self.session.scene.time)
        if key == "follow":
            return  # (its menu does it)
        if key != "play":
            self.stop()
        if key in ("up", "down", "remove", "suggest") and self.captions is not None:
            self.captions.close()  # (its shot has another number then)
        if key == "suggest":
            self.suggest()
        elif key == "film":
            if self._film is not None:
                self._film()
        elif key == "add":
            first, last = self._times()
            shots = session.scene.shots
            speed = shots[-1]["speed"] if shots else self._usual_speed()
            # 5 s of film from here on, or up to here at the run's end
            long = min(5.0 * speed, max(last - first, 1e-9))
            start = max(min(now, last - long), first)
            number = session.add_shot(start, start + long, speed, view=self._view_state())
            self.show_shots(number)
        elif row < 0:
            return
        elif key == "ends":
            start = session.scene.shots[row]["start"]
            end = {"end": now} if now > start else {}
            self._change(row, to=self._view_state(), **end)
        elif key == "still":
            self._change(row, to=None)
        elif key == "colours":
            has = session.scene.shots[row]["shows"] is not None
            self._change(row, shows=None if has else "now")
        elif key == "captions":
            self.show_captions(row)
        elif key == "retake":
            end = session.scene.shots[row]["end"]
            start = {"start": now} if now < end else {}
            self._change(row, view=self._view_state(), **start)
        elif key in ("look", "look_end"):
            self.go(end=key == "look_end")
        elif key in ("up", "down"):
            self.show_shots(session.move_shot(row, -1 if key == "up" else 1))
        elif key == "remove":
            session.remove_shot(row)
        elif key == "play":
            self.play() if self.buttons["play"].isChecked() else self.stop()

    def show_captions(self, row: int):
        """The window with the captions of a shot."""
        from lagoonviz.gui.captions_dialog import CaptionsDialog

        if self.captions is not None:
            self.captions.close()
            self.captions.deleteLater()
        self.captions = CaptionsDialog(self, self.session, shot=row)
        self.captions.show()
        self.captions.raise_()
        return self.captions

    def suggest(self) -> int:
        """Shots found from the results (lagoonviz.core.auto_film), in place of those there
        are; how many."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            count = self.session.suggest_shots()
        finally:
            QApplication.restoreOverrideCursor()
        self.show_shots(0)
        if not count:
            self.summary.setText("Nothing found to film (no water in the results, or one output): "
                                 "set the 3D view and the time, "
                                 "then Add this view.")  # fmt: skip
        return count

    def _usual_speed(self) -> float:
        from lagoonviz.render.movie import film_speed

        return float(film_speed(self.session)) if self.session.data.time_in_seconds() else 1.0

    def go(self, end: bool) -> None:
        """The 3D view at a shot's first or last picture."""
        if self.row < 0:
            return
        one = self.session.scene.shots[self.row]
        self.session.set_time(one["end"] if end else one["start"])
        now = one["end"] if end else one["start"]
        self._set_view(camera_of(one, now, self.session.follower))

    def play(self) -> None:
        one = self.session.scene.shots[self.row]
        if self.session.previewed_shot is None:
            self._range_before = self.session.scene.play_range
        self.session.previewed_shot = self.row
        self.session.shown_shot.put(one)
        self.session.set_play_range(one["start"], one["end"])
        self.session.set_time(one["start"])
        self._play(True)

    def stop(self) -> None:
        """No shot is looked at any more: the camera is free, the play range as before."""
        self.buttons["play"].setChecked(False)
        if self.session.previewed_shot is None:
            return
        self._play(False)
        self.session.previewed_shot = None
        self.session.shown_shot.take_off()
        before = self._range_before
        self.session.set_play_range(*(before if before is not None else (None, None)))

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt)
        self.stop()
        super().hideEvent(event)
