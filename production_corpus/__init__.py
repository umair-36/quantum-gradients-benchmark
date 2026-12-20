"""Production cases for original-coordinate quantum gradient verification."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "output"
sys.path.insert(0, str(ROOT / "quantum_gradient_corpus" / "src"))
