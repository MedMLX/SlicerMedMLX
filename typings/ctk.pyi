from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import qt

class _Signal(Protocol):
    def connect(self, slot: Callable[..., object]) -> None: ...

class ctkCollapsibleButton(qt.QWidget):
    text: str
    collapsed: bool
    def __init__(self, parent: qt.QWidget | None = None) -> None: ...

class ctkPathLineEdit(qt.QWidget):
    Dirs: int
    filters: int
    currentPath: str
    currentPathChanged: _Signal
    def __init__(self, parent: qt.QWidget | None = None) -> None: ...
    def setCurrentPath(self, path: str) -> None: ...
