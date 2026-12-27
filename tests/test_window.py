import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import PySide6
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from astigmaeye.cli import main as command
from astigmaeye.gui import main as start
from astigmaeye.gui import screen_problem, use_own_plugins
from astigmaeye.ray_dialogs import ChooseRay, UploadRay
from astigmaeye.widgets import Number, Picture, to_pixmap
from astigmaeye.window import Window

EXIF_IFD, FOCAL_LENGTH_35MM = 0x8769, 0xA405


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def window(app, settings):
    window = Window(settings)
    yield window
    wait(app, lambda: not window.busy())
    window.close()


def wait(app, ready, seconds=40):
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def settle(app, window):
    wait(app, lambda: not window.busy())


def photo(path, focal=None, size=(300, 200)):
    image = Image.new("RGB", size, (30, 40, 60))
    pen = ImageDraw.Draw(image)
    pen.rectangle([60, 60, 120, 140], fill=(200, 180, 90))
    pen.rectangle([200, 50, 203, 53], fill="white")
    exif = image.getexif()
    if focal:
        exif.get_ifd(EXIF_IFD)[FOCAL_LENGTH_35MM] = focal
    image.save(path, exif=exif, quality=95)
    return str(path)


@pytest.mark.parametrize("text, value", [("-1,25", -1.25), ("-1.25", -1.25), ("+0.5", 0.5)])
def test_numbers_can_be_typed_with_a_comma_or_a_point(app, text, value):
    number = Number(-30, 30, 0.25, 2)
    number.lineEdit().setText(text)
    number.interpretText()
    assert number.value() == value


def test_saved_picture_is_the_same_as_the_commands(app, window, tmp_path):
    source = photo(tmp_path / "photo.jpg", focal=100)
    window.open_photo(source)
    window.sphere.setValue(-0.5)
    window.cylinder.setValue(-1)
    window.axis.setValue(20)
    window.pupil.setValue(6)
    window.age.setValue(35)
    window.lights_mode.setCurrentIndex(window.lights_mode.findData("times"))
    window.lights.setValue(200)
    window.set_ray({"rays": 3})
    window.save_to(str(tmp_path / "window.png"))
    settle(app, window)
    options = "--sphere -0.5 --cylinder -1 --axis 20 --pupil 6 --age 35 --lights 200 --rays 3"
    command([source, str(tmp_path / "command.png"), *options.split()])
    ours, theirs = (np.asarray(Image.open(tmp_path / f"{n}.png")) for n in ("window", "command"))
    np.testing.assert_array_equal(ours, theirs)


def test_preview_follows_the_prescription(app, window, tmp_path):
    window.open_photo(photo(tmp_path / "photo.jpg", focal=100))
    settle(app, window)
    before = np.asarray(window.result.image).copy()
    window.sphere.setValue(-4)
    assert window.busy()
    settle(app, window)
    assert np.abs(np.asarray(window.result.image).astype(int) - before).max() > 20


def test_photo_without_a_field_of_view_asks_for_it(app, window, tmp_path):
    window.open_photo(photo(tmp_path / "photo.png"))
    settle(app, window)
    assert window.result is None
    assert "field of view" in window.status.text()
    assert window.rest.isVisibleTo(window)
    window.fov.setValue(20)
    settle(app, window)
    assert window.result.fov == 20


def test_field_of_view_does_not_carry_over_to_the_next_photo(app, window, tmp_path):
    window.open_photo(photo(tmp_path / "a.png"))
    window.fov.setValue(20)
    window.open_photo(photo(tmp_path / "b.jpg", focal=100))
    settle(app, window)
    assert window.result.fov == pytest.approx(20.4, abs=0.1)


def test_mistake_is_explained_and_the_last_preview_stays(app, window, tmp_path):
    window.open_photo(photo(tmp_path / "photo.jpg", focal=100))
    settle(app, window)
    good = window.result
    window.pupil.setValue(9)
    window.set_ray({"rays": 1})  # typical eyes are only known up to 7.5 mm
    settle(app, window)
    assert "pupils up to 7.5 mm" in window.status.text()
    assert window.result is good


def test_a_file_that_is_no_photo_is_refused(app, window, tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    window.open_photo(str(tmp_path / "notes.txt"))
    assert window.photo is None
    assert "notes.txt" in window.status.text()


def test_rays_without_lights_offer_to_turn_lights_on(app, window, tmp_path):
    window.open_photo(photo(tmp_path / "photo.jpg", focal=100))
    window.set_ray({"rays": 2})
    settle(app, window)
    assert window.hint.isVisibleTo(window)
    window.hint.linkActivated.emit("lights")
    settle(app, window)
    assert window.scene().lights == 300
    assert not window.hint.isVisibleTo(window)


def test_choosing_a_ray(app):
    dialog = ChooseRay({"sphere": 0, "cylinder": 0, "axis": 0, "pupil": 3}, count=2)
    wait(app, lambda: dialog.drawn() == 2)
    dialog.buttons[1].click()
    assert dialog.choice == {"rays": 2}


def test_uploading_a_drawing(app, tmp_path):
    drawing = Image.new("RGBA", (200, 200))
    ImageDraw.Draw(drawing).line([(100, 100), (190, 100)], fill="black", width=6)
    drawing.save(tmp_path / "rays.png")
    glasses = {"sphere": 0, "cylinder": 0, "axis": 0, "pupil": 3}
    dialog = UploadRay(str(tmp_path / "rays.png"), glasses)
    dialog.number.setValue(2)
    wait(app, lambda: not dialog.busy())
    assert dialog.picture.pixmap().width() > 0
    dialog.accept()
    assert dialog.choice == {
        "drawn_rays": str(tmp_path / "rays.png"),
        "drawn_rays_width": 2,
        "ray_light": 0.1,
    }


def test_uploading_a_scan_that_cannot_be_read(app, tmp_path):
    (tmp_path / "scan.csv").write_text("3,-1\n")
    glasses = {"sphere": 0, "cylinder": 0, "axis": 0, "pupil": 3}
    dialog = UploadRay(str(tmp_path / "scan.csv"), glasses)
    wait(app, lambda: not dialog.busy())
    assert "scan" in dialog.message.text()
    assert not dialog.use.isEnabled()
    dialog.reject()


def test_known_distance_is_taken_from_a_click(app, window, tmp_path):
    window.open_photo(photo(tmp_path / "photo.jpg", focal=100))
    np.save(tmp_path / "depth.npy", np.full((200, 300), 2.0))
    window.set_depth_file(str(tmp_path / "depth.npy"))
    window.set_known_distance(150, 100, 5.0)
    settle(app, window)
    assert window.result.focus == pytest.approx(5, rel=0.01)


def test_estimated_distances_are_worked_out_once_per_photo(app, window, tmp_path, monkeypatch):
    calls = []

    def estimate(photo, pixel, network):
        calls.append(photo.size)
        return np.full(photo.size[::-1], 3.0)

    monkeypatch.setattr("astigmaeye.window.load_network", lambda: None)
    monkeypatch.setattr("astigmaeye.window.estimate_depth", estimate)
    window.open_photo(photo(tmp_path / "photo.jpg", focal=100))
    window.distance_mode.setCurrentIndex(window.distance_mode.findData("estimate"))
    settle(app, window)
    window.sphere.setValue(-2)
    settle(app, window)
    window.set_known_distance(150, 100, 5.0)
    settle(app, window)
    assert calls == [(300, 200)]
    assert window.result.focus == pytest.approx(5, rel=0.01)


def test_darker_photo_supplies_the_lights(app, window, tmp_path):
    window.open_photo(photo(tmp_path / "photo.jpg", focal=100))
    window.set_darker_photo(photo(tmp_path / "dark.jpg"))
    window.stops.setValue(6)
    settle(app, window)
    assert window.scene().darker_stops == 6
    assert window.result.light_share > 0


def test_settings_are_remembered(app, settings, tmp_path):
    first = Window(settings)
    first.sphere.setValue(-1.75)
    first.age.setValue(40)
    first.set_ray({"rays": 12})
    first.close()
    second = Window(settings)
    assert (second.sphere.value(), second.age.value()) == (-1.75, 40)
    assert second.ray == {"rays": 12}
    second.close()


def test_broken_or_outdated_settings_are_ignored(app, settings):
    settings.setValue("eye", json.dumps({"sphere": "x", "ray": {"scan": "/gone.csv"}}))
    window = Window(settings)
    assert window.sphere.value() == 0
    assert window.ray == {}
    window.close()


def test_click_is_placed_in_the_picture_and_not_in_the_margin(app):
    picture = Picture("")
    picture.resize(600, 300)
    picture.show_pixmap(to_pixmap(Image.new("RGB", (100, 100))))  # fills x from 150 to 450
    places = []
    picture.clicked.connect(lambda across, down: places.append((across, down)))
    QTest.mouseClick(picture, Qt.MouseButton.LeftButton, pos=QPoint(100, 150))
    assert places == []
    QTest.mouseClick(picture, Qt.MouseButton.LeftButton, pos=QPoint(225, 150))
    assert places == [pytest.approx((0.25, 0.5))]


def test_window_stays_open_until_the_result_is_saved(app, window, tmp_path):
    window.show()
    window.open_photo(photo(tmp_path / "photo.jpg", focal=100))
    window.save_to(str(tmp_path / "result"))
    window.close()
    assert window.isVisible()
    settle(app, window)
    assert (tmp_path / "result.png").exists()


def test_missing_qt_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", None)
    with pytest.raises(SystemExit, match="astigmaeye\\[gui\\]"):
        start()


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux leaves parts of Qt to the system")
def test_a_screen_that_qt_cannot_open_is_explained():
    environment = {**os.environ, "QT_QPA_PLATFORM": "xcb", "DISPLAY": ":987"}
    command = [sys.executable, "-m", "astigmaeye.gui"]
    ran = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert ran.returncode == 1  # and not a crash
    assert "sudo apt install libxcb-cursor0" in ran.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux leaves parts of Qt to the system")
def test_a_screen_that_works_gives_no_complaint():
    assert screen_problem() is None


def test_qt_uses_the_plugins_it_came_with(monkeypatch):
    # Conda has a Qt of its own, whose plugins crash the one that pip installs.
    monkeypatch.setenv("QT_PLUGIN_PATH", "/elsewhere")
    use_own_plugins()
    first, second = os.environ["QT_PLUGIN_PATH"].split(os.pathsep)
    assert (Path(first) / "platforms").is_dir()
    assert Path(PySide6.__file__).parent in Path(first).parents
    assert second == "/elsewhere"
