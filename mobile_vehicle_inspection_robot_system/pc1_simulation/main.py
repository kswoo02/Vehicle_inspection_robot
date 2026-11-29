"""PC 1 entry point: run the imported single-robot navigation demo."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "navigation" / "standalone_navigation.py"), run_name="__main__")
