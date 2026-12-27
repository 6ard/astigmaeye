"""Small parts that the window and its dialogs are built from."""

import traceback
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QLocale, QObject, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QDoubleSpinBox, QWidget


def to_pixmap(picture):
    """Turn a Pillow picture into one that Qt can draw."""
    picture = picture.convert("RGB")
    width, height = picture.size
    data = picture.tobytes()
    return QPixmap.fromImage(QImage(data, width, height, 3 * width, QImage.Format.Format_RGB888))


class Number(QDoubleSpinBox):
    """A number that can be typed with a decimal point or a decimal comma."""

    def __init__(self, low, high, step, decimals, value=0.0, suffix="", lowest_text=""):
        super().__init__()
        self.setLocale(QLocale.c())
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSingleStep(step)
        self.setSuffix(suffix)
        self.setSpecialValueText(lowest_text)  # shown instead of the lowest value
        self.setValue(value)
        self.setKeyboardTracking(False)

    def validate(self, text, position):
        state, _, position = super().validate(text.replace(",", "."), position)
        return state, text, position

    def valueFromText(self, text):
        return super().valueFromText(text.replace(",", "."))


class Jobs(QObject):
    """Runs slow work on other threads and hands the results back to the window's thread."""

    _finished = Signal(object, object, object)

    def __init__(self, workers=1):
        super().__init__()
        self._pool = ThreadPoolExecutor(workers)
        self._closed = False
        self._finished.connect(self._deliver)

    def run(self, work, done, failed):
        """Call done(result) after work(), or failed(message) if it does not succeed."""

        def job():
            try:
                outcome = done, work()
            except (ValueError, OSError) as problem:
                outcome = failed, str(problem)
            except Exception as problem:  # noqa: BLE001 - shown in the window
                traceback.print_exc()
                outcome = failed, f"something went wrong: {type(problem).__name__}: {problem}"
            self._finished.emit(*outcome, None)

        return self._pool.submit(job)

    def _deliver(self, callback, value, _):
        if not self._closed:
            callback(value)

    def close(self):
        self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)


class Picture(QWidget):
    """Shows a picture as large as fits. Clicks are given as shares of its width and height."""

    clicked = Signal(float, float)

    def __init__(self, text):
        super().__init__()
        self._text = text
        self._pixmap = None
        self.setMinimumSize(480, 270)

    def show_pixmap(self, pixmap):
        self._pixmap = pixmap
        self.update()

    def _place(self):
        size = self._pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        corner = QPoint((self.width() - size.width()) // 2, (self.height() - size.height()) // 2)
        return QRect(corner, size)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#202020"))
        if self._pixmap is None:
            painter.setPen(QColor("white"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._text)
            return
        place = self._place()
        ratio = self.devicePixelRatioF()
        # Qt's own scaling while drawing skips pixels when it makes a picture much smaller.
        sharp = self._pixmap.scaled(
            place.size() * ratio,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(place, sharp)

    def mousePressEvent(self, event):
        if self._pixmap is None or event.button() != Qt.MouseButton.LeftButton:
            return
        place, point = self._place(), event.position()
        across = (point.x() - place.x()) / place.width()
        down = (point.y() - place.y()) / place.height()
        if 0 <= across < 1 and 0 <= down < 1:
            self.clicked.emit(across, down)
