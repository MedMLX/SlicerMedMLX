"""Hidden module that adds the MedMLX effect to Slicer's Segment Editor."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import slicer

# Import the module, not its classes: unittest would also collect an imported test base class.
import slicer.ScriptedLoadableModule as _slm

if TYPE_CHECKING:
    from slicer.ScriptedLoadableModule import ModuleParent

    from SegmentEditorMedMLXLib.SegmentEditorEffect import SegmentEditorEffect

EFFECT_NAME = "MedMLX"


def _registered_names() -> list[str]:
    factory = slicer.qSlicerSegmentEditorEffectFactory.instance()
    return [effect.name for effect in factory.registeredEffects()]


class SegmentEditorMedMLX(_slm.ScriptedLoadableModule):
    """Registers the effect once Slicer has started."""

    def __init__(self, parent: ModuleParent) -> None:
        super().__init__(parent)
        self.parent.title = "SegmentEditorMedMLX"
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = ["Segmentations"]
        self.parent.contributors = ["Joseph Sandoval (UTMB)", "Alfredo Sandoval Jr."]
        self.parent.hidden = True
        self.parent.helpText = "This hidden module registers the MedMLX Segment Editor effect."
        slicer.app.connect("startupCompleted()", self.registerEditorEffect)

    def registerEditorEffect(self) -> None:
        """Add the effect, unless a module reload already did."""
        if EFFECT_NAME in _registered_names():
            return
        import qSlicerSegmentationsEditorEffectsPythonQt as effects

        source = Path(__file__).parent / "SegmentEditorMedMLXLib" / "SegmentEditorEffect.py"
        instance = effects.qSlicerSegmentEditorScriptedEffect(None)
        instance.setPythonSource(source.as_posix())
        instance.self().register()


class SegmentEditorMedMLXTest(_slm.ScriptedLoadableModuleTest):
    """Use the effect on a synthetic volume, without a server."""

    def setUp(self) -> None:
        slicer.mrmlScene.Clear(0)

    def runTest(self) -> None:
        self.setUp()
        self.test_SegmentEditorMedMLX1()

    def test_SegmentEditorMedMLX1(self) -> None:
        """Paint a scribble, write a mask into one segment and leave the other alone."""
        import numpy as np

        self.assertTrue(EFFECT_NAME in _registered_names())
        volume = slicer.util.addVolumeFromArray(np.zeros((6, 20, 24), dtype=np.int16))
        segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentation.CreateDefaultDisplayNodes()
        segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)
        first = segmentation.GetSegmentation().AddEmptySegment("", "first")
        second = segmentation.GetSegmentation().AddEmptySegment("", "second")
        editor = slicer.qMRMLSegmentEditorWidget()
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
        try:
            editor.setMRMLScene(slicer.mrmlScene)
            editor.setMRMLSegmentEditorNode(node)
            editor.setSegmentationNode(segmentation)
            editor.setSourceVolumeNode(volume)
            editor.setCurrentSegmentID(first)
            editor.setActiveEffectByName(EFFECT_NAME)
            effect = editor.activeEffect()
            assert effect is not None
            tool = cast("SegmentEditorEffect", effect.self())

            # A stroke marks a disk on one slice and nothing on its neighbors.
            tool.scribbles.begin(volume, 1, 2, 2.0)
            tool.scribbles.extend((5.0, 5.0, 3.0))
            tool.scribbles.extend((9.0, 5.0, 3.0))
            tool.scribbles.end()
            stroke = tool.scribbles.voxels(1)
            self.assertEqual({k for _, _, k in stroke}, {3})
            self.assertEqual({i for i, j, _ in stroke if j == 5}, set(range(3, 12)))

            mask = np.zeros((6, 20, 24), dtype=np.int16)
            mask[2:4, 5:10, 6:12] = 7
            tool.writeSegment(mask, volume, segmentation, first)
            written = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, first, volume)
            self.assertTrue(bool(((written != 0) == (mask != 0)).all()))
            other = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, second, volume)
            self.assertTrue(not other.any())

            # Prompts belong to one segment. Choosing another starts over.
            editor.setCurrentSegmentID(second)
            tool.updateGUIFromMRML()
            self.assertTrue(tool.scribbles.empty)
        finally:
            editor.setActiveEffect(None)
            editor.setMRMLScene(None)
            editor.deleteLater()
            slicer.mrmlScene.RemoveNode(node)
