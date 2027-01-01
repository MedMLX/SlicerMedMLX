#-----------------------------------------------------------------------------
set(MODULE_NAME MedMLX)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  MedMLXLib/__init__.py
  MedMLXLib/client.py
  MedMLXLib/colors.py
  MedMLXLib/install.py
  MedMLXLib/interactive.py
  MedMLXLib/models.py
  MedMLXLib/server.py
  MedMLXLib/slicer_io.py
  SegmentEditorMedMLX.py
  SegmentEditorMedMLXLib/__init__.py
  SegmentEditorMedMLXLib/SegmentEditorEffect.py
)

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
)

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
)

#-----------------------------------------------------------------------------
if(BUILD_TESTING)
  slicer_add_python_unittest(SCRIPT ${MODULE_NAME}.py)
  slicer_add_python_unittest(SCRIPT SegmentEditorMedMLX.py)
endif()
