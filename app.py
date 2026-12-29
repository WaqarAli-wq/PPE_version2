"""Surveillance System, version 2. Double-click "Version 2.exe", or run:  python app.py"""
import os
import sys

# Run from the project folder so model paths like models/... work from anywhere
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
if sys.stdout is None:  # started without a console (pythonw): keep messages in a file
    sys.stdout = sys.stderr = open("app.log", "a", encoding="utf-8", buffering=1)

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.ui.main_window import MainWindow  # noqa: E402


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Surveillance System - Version 2")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
