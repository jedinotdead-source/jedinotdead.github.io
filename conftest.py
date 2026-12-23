"""Добавляет корень проекта в sys.path для импорта пакета core в тестах."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
