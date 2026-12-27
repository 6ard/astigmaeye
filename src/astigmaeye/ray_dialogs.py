"""Choosing rays around lights: numbered typical eyes, or a drawing or scan from a file."""

from pathlib import Path

from PIL import Image
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)

from .gallery import SHEET_WIDTH, lamp_view
from .rays import RAY_LIGHT
from .render import Eye
from .widgets import Jobs, Number, to_pixmap

COLUMNS = 4
ICON = 170
PREVIEW_SIDE = 400

_drawn = {}  # pictures of typical eyes, by glasses and number


class ChooseRay(QDialog):
    """A grid of the rays that numbered typical eyes see, blurred by the given glasses."""

    def __init__(self, glasses, parent=None, count=12):
        super().__init__(parent)
        self.setWindowTitle("Choose ray")
        self.choice = None
        self._glasses, self._first = glasses, 1
        self._jobs = Jobs(workers=4)
        self._waiting = []
        self.buttons = []
        self.message = QLabel(
            "Each number is a made-up eye with a typical amount of flaws, looking at a lamp "
            "through your blur. Pick the one most like what you see."
        )
        self.message.setWordWrap(True)
        grid = QGridLayout()
        for index in range(count):
            button = QToolButton()
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(ICON, ICON))
            button.clicked.connect(lambda _=False, index=index: self._choose(index))
            grid.addWidget(button, index // COLUMNS, index % COLUMNS)
            self.buttons.append(button)
        self._back = QPushButton("Back")
        self._back.clicked.connect(lambda: self._turn(-count))
        more = QPushButton("More")
        more.clicked.connect(lambda: self._turn(count))
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(self._back)
        row.addWidget(more)
        row.addStretch()
        row.addWidget(cancel)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addLayout(grid)
        layout.addLayout(row)
        self._turn(0)

    def _key(self, number):
        return (*self._glasses.values(), number)

    def drawn(self):
        """How many of the pictures on this page are ready."""
        numbers = range(self._first, self._first + len(self.buttons))
        return sum(self._key(number) in _drawn for number in numbers)

    def _turn(self, step):
        self._first += step
        self._back.setEnabled(self._first > 1)
        for future in self._waiting:
            future.cancel()
        self._waiting = []
        for index, button in enumerate(self.buttons):
            number = self._first + index
            button.setText(str(number))
            button.setIcon(QIcon())
            if self._key(number) in _drawn:
                self._show(number)
                continue
            eye = Eye(**self._glasses, rays=number)

            def draw(eye=eye):
                return lamp_view(eye, ICON, SHEET_WIDTH)

            def done(picture, number=number):
                _drawn[self._key(number)] = to_pixmap(picture)
                self._show(number)

            self._waiting.append(self._jobs.run(draw, done, self._fail))

    def _show(self, number):
        index = number - self._first
        if 0 <= index < len(self.buttons):
            self.buttons[index].setIcon(QIcon(_drawn[self._key(number)]))

    def _fail(self, problem):
        self.message.setText(f"These cannot be drawn: {problem}.")

    def _choose(self, index):
        self.choice = {"rays": self._first + index}
        self.accept()

    def done(self, code):
        self._jobs.close()
        super().done(code)


class UploadRay(QDialog):
    """Settings and a preview for rays from a drawing or a wavefront scan."""

    def __init__(self, path, glasses, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Upload ray")
        self.choice = None
        self._path, self._glasses = path, glasses
        self._is_drawing = Path(path).suffix.lower() in Image.registered_extensions()
        self._jobs = Jobs()
        self._running = self._again = False

        self.picture = QLabel()
        self.picture.setFixedSize(PREVIEW_SIDE, PREVIEW_SIDE)
        self.picture.setStyleSheet("background: black")
        self.message = QLabel()
        self.message.setWordWrap(True)
        form = QFormLayout()
        self.light = Number(1, 90, 1, 1, 100 * RAY_LIGHT, " %")
        if self._is_drawing:
            self.number = Number(0.1, 60, 0.5, 1, 4, "°")
            self.number.setToolTip(
                "The angle that the whole drawing covers from left to right. A thumb at arm's "
                "length is about 2° wide and the full moon half a degree."
            )
            self.light.setToolTip("Higher values make the rays stronger.")
            form.addRow("Width of the drawing", self.number)
            form.addRow("Light that goes into the rays", self.light)
        else:
            self.number = Number(1, 10, 0.5, 2, 6, " mm")
            self.number.setToolTip("The scan report says which pupil its numbers are for.")
            form.addRow("Pupil that the scan is for", self.number)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.use = buttons.addButton("Use these rays", QDialogButtonBox.ButtonRole.AcceptRole)
        self.use.setEnabled(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.picture, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addLayout(form)
        layout.addWidget(self.message)
        layout.addWidget(buttons)

        self._timer = QTimer(self, singleShot=True, interval=300)
        self._timer.timeout.connect(self._draw)
        self.number.valueChanged.connect(self._change)
        self.light.valueChanged.connect(self._change)
        self._change()

    def busy(self):
        return self._timer.isActive() or self._running

    def _rays(self):
        if self._is_drawing:
            return {
                "drawn_rays": self._path,
                "drawn_rays_width": self.number.value(),
                "ray_light": self.light.value() / 100,
            }
        return {"scan": self._path, "scan_pupil": self.number.value()}

    def _change(self):
        self.use.setEnabled(False)
        self.message.setText("Drawing how a lamp would look…")
        self._timer.start()

    def _draw(self):
        if self._running:
            self._again = True
            return
        self._running = True
        eye = Eye(**self._glasses, **self._rays())
        width = self.number.value() if self._is_drawing else SHEET_WIDTH
        self._jobs.run(lambda: lamp_view(eye, PREVIEW_SIDE, width), self._show, self._fail)

    def _finish(self):
        self._running = False
        if self._again:
            self._again = False
            self._timer.start()
        return not self._timer.isActive()

    def _show(self, picture):
        if self._finish():
            self.picture.setPixmap(to_pixmap(picture))
            self.message.setText("A lamp in the dark, seen with your blur.")
            self.use.setEnabled(True)

    def _fail(self, problem):
        if self._finish():
            self.picture.clear()
            self.message.setText(f"This cannot be used: {problem}.")

    def done(self, code):
        if code:
            self.choice = self._rays()
        self._jobs.close()
        super().done(code)
