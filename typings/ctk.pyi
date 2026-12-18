from __future__ import annotations

import qt

class ctkCollapsibleButton(qt.QWidget):
    text: str
    collapsed: bool
    def __init__(self, parent: qt.QWidget | None = None) -> None: ...
