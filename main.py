"""
main.py
=======
Entry point for the House Prices Analyzer application.

Run with:
    python main.py

Author: House Prices Analyzer Project
"""

import sys
import os

# Ensure the project root is on the Python path so 'src' imports resolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.gui.app import HousePriceApp


def main():
    """Create and run the application."""
    app = HousePriceApp()
    app.mainloop()


if __name__ == "__main__":
    main()
