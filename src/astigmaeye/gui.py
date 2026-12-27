"""Start the window: astigmaeye-gui [photo]"""

import os
import subprocess
import sys

# What Qt needs from an Ubuntu or Debian system to open a window.
LINUX_PACKAGES = (
    "libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-xkb1 libxkbcommon-x11-0 libegl1"
)
TRIAL = "from PySide6.QtWidgets import QApplication; QApplication([])"


def screen_problem():
    """Why Qt cannot open a window here, or None if it can.

    Qt crashes the whole program when it cannot, so another one tries it first.
    """

    def attempt(**extra):
        command = [sys.executable, "-c", TRIAL]
        return subprocess.run(
            command, env={**os.environ, **extra}, capture_output=True, text=True, check=False
        )

    tried = attempt()
    if tried.returncode == 0:
        return None
    # Qt only names the file that is missing or broken when asked for details.
    details = attempt(QT_DEBUG_PLUGINS="1").stderr.splitlines()
    causes = [line for line in details if "Cannot load library" in line or "connect" in line]
    return "\n".join(dict.fromkeys([*tried.stderr.strip().splitlines(), *causes]))


def main():
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as problem:
        sys.exit(f"The window needs: pip install 'astigmaeye[gui]'\n({problem})")
    if sys.platform == "linux" and (problem := screen_problem()) is not None:
        sys.exit(
            f"{problem}\n\nQt cannot open a window. On Ubuntu and Debian, this usually fixes it:\n"
            f"  sudo apt install {LINUX_PACKAGES}\n"
            "If those are installed already, try a different terminal program."
        )
    from .window import Window

    app = QApplication(sys.argv)
    app.setApplicationName("AstigmaEye")
    window = Window()
    window.show()
    if len(app.arguments()) > 1:
        window.open_photo(app.arguments()[1])
    code = app.exec()
    # A preview or an estimate cannot be stopped halfway, and nobody is waiting for it now.
    window.settings.sync()
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
