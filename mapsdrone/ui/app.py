import sys


def run():
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from .. import APP_NAME
    from .main_window import MainWindow
    if sys.platform == "win32":  # own taskbar entry and eagle icon on Windows
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MapsDrone.Suite")
        except Exception:
            pass
    from .main_window import app_icon
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("MapsDrone")
    app.setWindowIcon(app_icon())
    app.setFont(QFont("Segoe UI", 10))
    w = MainWindow()
    w.showMaximized()
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".mdsproj"):
        w.open_project(sys.argv[1])
    return app.exec()
