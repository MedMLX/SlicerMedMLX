cmake_minimum_required(VERSION 3.16.3...3.28.0 FATAL_ERROR)

project(MedMLX)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/MedMLX/SlicerMedMLX")
set(EXTENSION_CATEGORY "Segmentation")
set(EXTENSION_CONTRIBUTORS "Joseph Sandoval (UTMB), Alfredo Sandoval Jr.")
set(EXTENSION_DESCRIPTION "Run MedMLX segmentation models and extract radiomics features on Apple Silicon (macOS 14+) from 3D Slicer. Installs MedMLX on first use.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/MedMLX/SlicerMedMLX/main/MedMLX/Resources/Icons/MedMLX.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/MedMLX/SlicerMedMLX/main/Screenshots/Screenshot01.png")
set(EXTENSION_LICENSE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(EXTENSION_README_FILE "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
set(EXTENSION_DEPENDS "NA")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(MedMLX)
add_subdirectory(MedMLXRadiomics)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
