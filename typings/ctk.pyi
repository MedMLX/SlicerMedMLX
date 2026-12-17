from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import qt
import slicer

class _Signal(Protocol):
    def connect(self, slot: Callable[..., object]) -> None: ...

class ctkCollapsibleButton(qt.QWidget):
    text: str
    collapsed: bool
    def __init__(self, parent: qt.QWidget | None = None) -> None: ...

class qMRMLNodeComboBox(qt.QWidget):
    nodeTypes: list[str]
    selectNodeUponCreation: bool
    addEnabled: bool
    removeEnabled: bool
    noneEnabled: bool
    renameEnabled: bool
    showHidden: bool
    showChildNodeTypes: bool
    noneDisplay: str
    toolTip: str
    currentNodeChanged: _Signal
    def __init__(self, parent: qt.QWidget | None = None) -> None: ...
    def setMRMLScene(self, scene: object) -> None: ...
    def currentNode(self) -> slicer.vtkMRMLNode | None: ...
    def setCurrentNode(self, node: slicer.vtkMRMLNode | None) -> None: ...
