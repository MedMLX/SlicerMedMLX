from __future__ import annotations

from collections.abc import Sequence

import qt
from qSlicerSegmentationsEditorEffectsPythonQt import qSlicerSegmentEditorScriptedEffect

class AbstractScriptedSegmentEditorEffect:
    scriptedEffect: qSlicerSegmentEditorScriptedEffect
    def __init__(self, scriptedEffect: qSlicerSegmentEditorScriptedEffect) -> None: ...
    def register(self) -> None: ...
    def xyToRas(self, xy: Sequence[int], viewWidget: qt.QWidget) -> list[float]: ...
