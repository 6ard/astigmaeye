"""The window: a photo on top, the eye's prescription and rays below."""

import json
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QProgressBar,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .cli import load_photo
from .estimate import estimate_depth, load_network
from .image import field_of_view, pixel_angle
from .ray_dialogs import ChooseRay, UploadRay
from .render import Eye, Scene, prepare, render, show
from .widgets import Jobs, Number, Picture, to_pixmap

PREVIEW_SIDE = 900  # pixels, the longest side of a preview
DELAY = 300  # milliseconds from the last change to a new preview
LIGHTS = 300
PICTURES = "Pictures (*.jpg *.jpeg *.png *.tif *.tiff *.webp *.bmp);;All files (*)"
RAY_FILES = "Drawings and scans (*.png *.jpg *.jpeg *.webp *.csv *.txt);;All files (*)"


def _choices(*items):
    box = QComboBox()
    for text, value in items:
        box.addItem(text, value)
    return box


class Window(QWidget):
    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings or QSettings("AstigmaEye", "AstigmaEye")
        self.setWindowTitle("AstigmaEye")
        self.setAcceptDrops(True)
        self.photo = None  # a Pillow picture
        self.result = None  # of the last preview that worked
        self.ray = {}  # the fields of Eye that describe the rays
        self._path = None
        self._photo_number = self._files_number = 0  # change with each file that is opened
        self._original = self._seen = None
        self._depth_file = self._known = self._darker = None
        self._view = self._view_key = None
        self._estimate = self._estimate_key = self._network = None
        self._estimate_lock = threading.Lock()
        self._previews, self._saves = Jobs(), Jobs()
        self._running = self._again = self._saving = False
        self._timer = QTimer(self, singleShot=True, interval=DELAY)
        self._timer.timeout.connect(self._preview)
        self._build()
        self._load_settings()
        self._changed()

    # Layout

    def _build(self):
        layout = QVBoxLayout(self)
        self.picture = Picture("Drop a photo here")
        self.picture.clicked.connect(self._clicked)
        layout.addWidget(self.picture, stretch=1)

        open_button = QPushButton("Open photo")
        open_button.clicked.connect(self._ask_photo)
        self._hold = QPushButton("Hold for original")
        self._hold.pressed.connect(lambda: self.picture.show_pixmap(self._original))
        self._hold.released.connect(lambda: self.picture.show_pixmap(self._seen))
        self._hold.setEnabled(False)
        self._save = QPushButton("Save result")
        self._save.setToolTip("Work out the whole photo at full size and save it")
        self._save.clicked.connect(self._ask_save)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)  # moves without saying how far
        self._progress.setMaximumWidth(140)
        self._progress.setTextVisible(False)
        policy = self._progress.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self._progress.setSizePolicy(policy)
        row = QHBoxLayout()
        row.addWidget(open_button)
        row.addWidget(self._hold)
        row.addStretch()
        row.addWidget(self._progress)
        row.addWidget(self._save)
        layout.addLayout(row)

        self.sphere = Number(-30, 30, 0.25, 2)
        self.cylinder = Number(-15, 15, 0.25, 2)
        self.axis = Number(0, 180, 5, 0, suffix="°")
        self.pupil = Number(1, 10, 0.5, 1, 4)
        self.age = Number(0, 110, 1, 0, lowest_text="Off")
        row = QHBoxLayout()
        for name, field, tip in (
            ("Sph", self.sphere, "SPH on the prescription, for one eye"),
            ("Cyl", self.cylinder, "CYL on the prescription"),
            ("Degree", self.axis, "AXIS on the prescription, as written"),
            (
                "Pupil (mm)",
                self.pupil,
                (
                    "Changes the blur as much as the prescription does. Roughly 2-3 in sunlight, "
                    "3-5 indoors and 5-8 at night."
                ),
            ),
            ("Age", self.age, "Adds the glow from light scattered inside an eye of this age"),
        ):
            self._add(row, name, field, tip)
        row.addStretch()
        layout.addLayout(row)

        self._toggle = QToolButton(text="The rest", checkable=True, autoRaise=True)
        self._toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(Qt.ArrowType.RightArrow)
        self._toggle.toggled.connect(self._show_rest)
        layout.addWidget(self._toggle)
        self.rest = self._build_rest()
        self.rest.hide()
        layout.addWidget(self.rest)

        choose, upload = QPushButton("Choose ray"), QPushButton("Upload ray")
        choose.setToolTip("Pick from pictures of what typical eyes see around a lamp")
        upload.setToolTip("Use your own drawing of the rays, or a wavefront scan of your eye")
        choose.clicked.connect(self._choose_ray)
        upload.clicked.connect(self._upload_ray)
        for button in (choose, upload):
            button.setMinimumSize(150, 40)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(choose)
        row.addWidget(QLabel("or"))
        row.addWidget(upload)
        row.addStretch()
        layout.addLayout(row)
        self._ray_text = QLabel(alignment=Qt.AlignmentFlag.AlignHCenter)
        self._ray_text.linkActivated.connect(lambda _: self.set_ray({}))
        layout.addWidget(self._ray_text)

        self.hint = QLabel(
            "Rays only show around bright lights. "
            '<a href="lights">Treat the nearly white parts of the photo as lights</a>',
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        self.hint.linkActivated.connect(lambda _: self._select(self.lights_mode, "times"))
        layout.addWidget(self.hint)
        self.status = QLabel(alignment=Qt.AlignmentFlag.AlignHCenter, wordWrap=True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.resize(860, 780)

    def _add(self, row, name, field, tip):
        label = QLabel(name)
        for part in (label, field):
            part.setToolTip(tip)
        row.addWidget(label)
        row.addWidget(field)
        self._watch(field)

    def _watch(self, field):
        for signal in ("valueChanged", "currentIndexChanged", "toggled"):
            if hasattr(field, signal):
                getattr(field, signal).connect(lambda _: self._changed())

    def _build_rest(self):
        self.fov = Number(0, 179, 1, 1, suffix="°", lowest_text="From the photo")
        self.distance_mode = _choices(
            ("Far away", "far"),
            ("One distance", "one"),
            ("Estimated by AI (670 MB download the first time)", "estimate"),
            ("From a file (.npy)", "file"),
        )
        self.distance = Number(0.05, 10000, 0.5, 2, 5, " m")
        self._depth_button = QPushButton("Choose file")
        self._depth_button.clicked.connect(self._ask_depth_file)
        self.focus = Number(0, 10000, 0.5, 2, suffix=" m", lowest_text="Centre of the photo")
        self._mark = QPushButton("Mark in the photo", checkable=True)
        self._known_text = QLabel()
        self._known_text.linkActivated.connect(lambda _: self._forget_known())
        self.lights_mode = _choices(
            ("Off", "off"),
            ("Nearly white parts of the photo", "times"),
            ("Measured from a darker photo", "darker"),
        )
        self.lights = Number(1, 100000, 100, 0, LIGHTS, " × white")
        self._darker_button = QPushButton("Choose photo")
        self._darker_button.clicked.connect(self._ask_darker)
        self.stops = Number(0.1, 20, 1, 1, 6, " stops darker")
        self.vertex = Number(0, 30, 1, 0, 12, " mm")
        self.accommodation = Number(0, 20, 0.5, 1, 8, " D")
        self.eye_colour = Number(0, 1.2, 0.1, 1, 0.5)
        self.chromatic = QCheckBox("Add the eye's colour fringes")

        known = QWidget()
        row = QHBoxLayout(known)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._mark)
        row.addWidget(self._known_text)
        self._known_row = known

        rest = QWidget()
        columns = QHBoxLayout(rest)
        columns.setContentsMargins(0, 0, 0, 0)
        self._scene_form, eye_form = QFormLayout(), QFormLayout()
        columns.addLayout(self._scene_form, 1)
        columns.addLayout(eye_form, 1)
        for form, name, field, tip in (
            (
                self._scene_form,
                "Field of view",
                self.fov,
                (
                    "How many degrees the photo covers from left to right. Give it for a cropped "
                    "photo, because the recorded value is then wrong."
                ),
            ),
            (self._scene_form, "Distance", self.distance_mode, "How far away things are"),
            (self._scene_form, "", self.distance, "Distance to everything in the photo"),
            (self._scene_form, "", self._depth_button, "An array of metres straight ahead"),
            (
                self._scene_form,
                "Known distance",
                known,
                (
                    "Click something in the photo whose distance you measured. The AI judges "
                    "shapes much better than absolute distances, so this helps a lot."
                ),
            ),
            (self._scene_form, "Looking at", self.focus, "The distance the eye focuses on"),
            (
                self._scene_form,
                "Lights",
                self.lights_mode,
                "A photo cannot store how bright lamps are, and only bright lights get rays",
            ),
            (
                self._scene_form,
                "",
                self.lights,
                (
                    "Street lamps and headlights at night are hundreds to thousands of times "
                    "brighter than white"
                ),
            ),
            (self._scene_form, "", self._darker_button, "The same view, taken from a tripod"),
            (self._scene_form, "", self.stops, "How much less exposure the darker photo got"),
            (
                eye_form,
                "Glasses to eye",
                self.vertex,
                "0 for a contact lens prescription",
            ),
            (
                eye_form,
                "Focusing range",
                self.accommodation,
                (
                    "How far the eye can focus up close. It falls with age, to about 1 D by 60. "
                    "The Age field does not change it."
                ),
            ),
            (
                eye_form,
                "Eye colour",
                self.eye_colour,
                "For the glow: 0 very dark, 0.5 brown, 1 blue-green",
            ),
            (
                eye_form,
                "",
                self.chromatic,
                (
                    "Leave off for pictures people will look at, because their own eyes add them "
                    "again"
                ),
            ),
        ):
            form.addRow(name, field)
            for part in (field, form.labelForField(field)):
                if part:
                    part.setToolTip(tip)
            self._watch(field)
        return rest

    def _show_rest(self, shown):
        self._toggle.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)
        self.rest.setVisible(shown)

    @staticmethod
    def _select(box, value):
        box.setCurrentIndex(box.findData(value))

    # What the settings mean

    def glasses(self):
        return {
            "sphere": self.sphere.value(),
            "cylinder": self.cylinder.value(),
            "axis": self.axis.value(),
            "pupil": self.pupil.value(),
        }

    def eye(self):
        return Eye(
            **self.glasses(),
            **self.ray,
            vertex=self.vertex.value(),
            max_accommodation=self.accommodation.value(),
            age=self.age.value() or None,
            eye_colour=self.eye_colour.value(),
            chromatic=self.chromatic.isChecked(),
        )

    def _uses_depth(self):
        mode = self.distance_mode.currentData()
        return mode == "estimate" or (mode == "file" and self._depth_file is not None)

    def scene(self):
        """The scene, with "estimate" for estimated distances."""
        scene = Scene(fov=self.fov.value() or None, focus=self.focus.value() or None)
        mode = self.distance_mode.currentData()
        if mode == "one":
            scene.distance = self.distance.value()
        elif self._uses_depth():
            scene.depth = "estimate" if mode == "estimate" else self._depth_file
            scene.known_distance = self._known
        lights = self.lights_mode.currentData()
        if lights == "times":
            scene.lights = self.lights.value()
        elif lights == "darker" and self._darker is not None:
            scene.darker_photo, scene.darker_stops = self._darker, self.stops.value()
        return scene

    # Things the user sets by other ways than a field

    def open_photo(self, path):
        try:
            photo = load_photo(path)
            photo.load()
        except (OSError, ValueError, Image.DecompressionBombError) as problem:
            self._say(f"{Path(path).name} cannot be opened: {problem}")
            return
        self.photo, self._path = photo, Path(path)
        self._photo_number += 1
        self._files_number += 1
        self.result = self._seen = None
        size = photo.size
        self._original = to_pixmap(photo.resize(self._preview_size(size), Image.Resampling.BOX))
        self.picture.show_pixmap(self._original)
        self._hold.setEnabled(False)
        # These describe one photo, and would be wrong for the next.
        self._depth_file = self._known = self._darker = None
        self.fov.setValue(0)
        self.focus.setValue(0)
        if self.distance_mode.currentData() != "estimate":
            self._select(self.distance_mode, "far")
        if self.lights_mode.currentData() == "darker":
            self._select(self.lights_mode, "off")
        recorded = field_of_view(photo)
        text = f"From the photo: {recorded:.1f}°" if recorded else "Not in the photo, fill in"
        self.fov.setSpecialValueText(text)
        if recorded is None:
            self._toggle.setChecked(True)
        self._changed()

    @staticmethod
    def _preview_size(size):
        shrink = min(1, PREVIEW_SIDE / max(size))
        return tuple(max(1, round(side * shrink)) for side in size)

    def set_ray(self, ray):
        self.ray = ray
        self._changed()

    def set_depth_file(self, path):
        self._depth_file = path
        self._files_number += 1
        self._select(self.distance_mode, "file")
        self._changed()

    def set_known_distance(self, column, row, metres):
        self._known = (column, row, metres)
        self._changed()

    def _forget_known(self):
        self._known = None
        self._changed()

    def set_darker_photo(self, path):
        try:
            darker = load_photo(path)
            darker.load()
        except (OSError, ValueError, Image.DecompressionBombError) as problem:
            self._say(f"{Path(path).name} cannot be opened: {problem}")
            return
        self._darker = darker
        self._files_number += 1
        self._select(self.lights_mode, "darker")
        self._changed()

    def _ask_file(self, title, kinds):
        folder = str(self._path.parent) if self._path else ""
        return QFileDialog.getOpenFileName(self, title, folder, kinds)[0]

    def _ask_photo(self):
        if path := self._ask_file("Open photo", PICTURES):
            self.open_photo(path)

    def _ask_depth_file(self):
        if path := self._ask_file("Choose distances", "Distances (*.npy)"):
            self.set_depth_file(path)

    def _ask_darker(self):
        if path := self._ask_file("Choose the darker photo", PICTURES):
            self.set_darker_photo(path)

    def _choose_ray(self):
        dialog = ChooseRay(self.glasses(), self)
        if dialog.exec():
            self.set_ray(dialog.choice)

    def _upload_ray(self):
        if path := self._ask_file("Upload ray", RAY_FILES):
            dialog = UploadRay(path, self.glasses(), self)
            if dialog.exec():
                self.set_ray(dialog.choice)

    def _clicked(self, across, down):
        if self.photo is None or not self._mark.isChecked() or not self._uses_depth():
            return
        self._mark.setChecked(False)
        metres, given = QInputDialog.getDouble(
            self, "Known distance", "Metres from the camera:", 2, 0.05, 10000, 2
        )
        if given:
            self.set_known_distance(
                int(across * self.photo.width), int(down * self.photo.height), metres
            )

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        self.open_photo(paths[0])

    # Previews

    def _changed(self):
        mode, lights = self.distance_mode.currentData(), self.lights_mode.currentData()
        for field, shown in (
            (self.distance, mode == "one"),
            (self._depth_button, mode == "file"),
            (self._known_row, self._uses_depth()),
            (self.focus, self._uses_depth()),
            (self.lights, lights == "times"),
            (self._darker_button, lights == "darker"),
            (self.stops, lights == "darker"),
        ):
            self._scene_form.setRowVisible(field, shown)
        self._depth_button.setText(
            Path(self._depth_file).name if self._depth_file else "Choose file"
        )
        self._darker_button.setText("Change photo" if self._darker else "Choose photo")
        self._known_text.setText(
            f'{self._known[2]:g} m, <a href="x">forget</a>' if self._known else ""
        )
        self._ray_text.setText(self._describe_ray())
        self._ray_text.setVisible(bool(self.ray))
        scene = self.scene()
        lit = scene.lights is not None or scene.darker_photo is not None
        self.hint.setVisible(bool(self.ray) and not lit)
        self._save.setEnabled(self.photo is not None and not self._saving)
        if self.photo is not None:
            self._timer.start()
        self._progress.setVisible(self.busy())

    def _describe_ray(self):
        if "rays" in self.ray:
            name = f"Typical eye {self.ray['rays']}"
        elif "scan" in self.ray:
            name = "Scan"
        else:
            name = "Drawing"
        return f'Ray: {name}. <a href="x">Remove</a>'

    def busy(self):
        return self._timer.isActive() or self._running or self._saving

    def _with_distances(self, photo, number, scene):
        """Replace "estimate" by distances, which are worked out once per photo."""
        if scene.depth != "estimate":
            return scene
        fov = scene.fov or field_of_view(photo)
        if fov is None:
            return scene  # prepare explains what is missing
        with self._estimate_lock:
            if self._estimate_key != (number, fov):
                try:
                    self._network = self._network or load_network()
                except ImportError:
                    raise ValueError(
                        "estimated distances need: pip install 'astigmaeye[depth]'"
                    ) from None
                pixel = pixel_angle(photo.width, fov)
                self._estimate = estimate_depth(photo.convert("RGB"), pixel, self._network)
                self._estimate_key = number, fov
            return replace(scene, depth=self._estimate)

    def _preview(self):
        if self._running:
            self._again = True
            return
        self._running = True
        photo, number, eye, scene = self.photo, self._photo_number, self.eye(), self.scene()
        width = self._preview_size(photo.size)[0]
        key = self._files_number, repr(replace(scene, darker_photo=None))
        if scene.depth == "estimate" and self._estimate_key is None:
            self._say("Estimating distances. The first time, this downloads 670 MB.")

        def work():
            if self._view_key != key:
                self._view_key = None
                self._view = prepare(photo, self._with_distances(photo, number, scene), width)
                self._view_key = key
            return number, show(self._view, eye)

        self._previews.run(work, self._show_result, self._preview_failed)

    def _preview_done(self):
        self._running = False
        if self._again:
            self._again = False
            self._timer.start()
        self._progress.setVisible(self.busy())

    def _show_result(self, outcome):
        self._preview_done()
        number, result = outcome
        if number != self._photo_number:
            return
        self.result = result
        self._seen = to_pixmap(result.image)
        self._hold.setEnabled(True)
        if not self._hold.isDown():
            self.picture.show_pixmap(self._seen)
        if not self._saving:
            self._say(self._describe(result))

    def _describe(self, result):
        parts = [f"Blur {result.blur[0]:.0f} by {result.blur[1]:.0f} arcminutes"]
        if np.isfinite(result.focus):
            parts.append(f"looking at {result.focus:.2f} m")
        if result.light_share is not None:
            parts.append(f"lights cover {result.light_share:.2%} of the photo")
        return ", ".join(parts)

    def _preview_failed(self, problem):
        self._preview_done()
        if not self._timer.isActive():
            self._say(problem[:1].upper() + problem[1:])

    def _say(self, text):
        self.status.setText(text)

    # Saving

    def _ask_save(self):
        name = str(self._path.with_name(f"{self._path.stem}-seen.png"))
        path = QFileDialog.getSaveFileName(self, "Save result", name, PICTURES)[0]
        if path:
            self.save_to(path)

    def save_to(self, path):
        """Work out the photo at full size and save it, in the background."""
        path = Path(path)
        if path.suffix.lower() not in Image.registered_extensions():
            path = path.with_name(path.name + ".png")
        photo, number, eye, scene = self.photo, self._photo_number, self.eye(), self.scene()

        def work():
            result = render(photo, eye, self._with_distances(photo, number, scene))
            result.image.save(path, quality=95)
            return path

        self._saving = True
        self._save.setEnabled(False)
        self._progress.show()
        self._say("Working out the photo at full size…")
        self._saves.run(
            work,
            lambda path: self._saved(f"Saved {path.name}"),
            lambda problem: self._saved(f"Not saved: {problem}"),
        )

    def _saved(self, text):
        self._saving = False
        self._save.setEnabled(True)
        self._progress.setVisible(self.busy())
        self._say(text)

    # Between sessions

    def _remembered(self):
        """Fields that describe the eye. Those that describe one photo are not kept."""
        return {
            "sphere": self.sphere,
            "cylinder": self.cylinder,
            "axis": self.axis,
            "pupil": self.pupil,
            "age": self.age,
            "vertex": self.vertex,
            "accommodation": self.accommodation,
            "eye_colour": self.eye_colour,
        }

    def _load_settings(self):
        try:
            saved = json.loads(self.settings.value("eye", "{}"))
            ray = saved.get("ray", {})
        except (TypeError, ValueError, AttributeError):
            return
        for name, field in self._remembered().items():
            if isinstance(saved.get(name), int | float):
                field.setValue(saved[name])
        self.chromatic.setChecked(saved.get("chromatic") is True)
        try:
            Eye(**self.glasses(), **ray)
            files = [ray[name] for name in ("scan", "drawn_rays") if name in ray]
            if all(Path(file).exists() for file in files):
                self.ray = ray
        except TypeError:
            pass

    def _save_settings(self):
        saved = {name: field.value() for name, field in self._remembered().items()}
        saved |= {"chromatic": self.chromatic.isChecked(), "ray": self.ray}
        self.settings.setValue("eye", json.dumps(saved))
        self.settings.sync()

    def closeEvent(self, event):
        if self._saving:
            self._say("Still saving the result. Close the window when it is done.")
            event.ignore()
            return
        self._save_settings()
        self._previews.close()
        self._saves.close()
        event.accept()
