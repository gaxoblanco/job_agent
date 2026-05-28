# conftest.py
# Agrega la raíz del proyecto al PYTHONPATH para que pytest
# pueda importar app/, connectors/, scripts/ sin instalarlos.
# Debe estar en la raíz del proyecto (/app/conftest.py dentro del contenedor).

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
