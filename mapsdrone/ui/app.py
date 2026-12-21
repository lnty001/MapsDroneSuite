import sys


def run():
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from .. import APP_NAME
    from .main_window import MainWindow
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setFont(QFont("Segoe UI", 10))
    w = MainWindow()
    w.show()
    return app.exec()
