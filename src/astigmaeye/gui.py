"""Start the window: astigmaeye-gui [photo]"""

import os
import sys


def main():
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as problem:
        sys.exit(f"The window needs: pip install 'astigmaeye[gui]'\n({problem})")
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
