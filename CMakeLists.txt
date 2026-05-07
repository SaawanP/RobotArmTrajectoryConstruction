cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(Osteotomy_Planning)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://www.slicer.org/wiki/Documentation/Nightly/Extensions/Osteotomy_Planning")
set(EXTENSION_CONTRIBUTORS "Ashley Yokingco (University of Toronto)")
set(EXTENSION_DESCRIPTION "This is for creating an easy-to-use interface for sketching cut paths and no-cut zones on a simulated skull for skull osteotomies.

For use in MIE1075")
set(EXTENSION_ICONURL "https://www.example.com/Slicer/Extensions/Osteotomy_Planning.png")
set(EXTENSION_SCREENSHOTURLS "https://www.example.com/Slicer/Extensions/Osteotomy_Planning/Screenshots/1.png")
set(EXTENSION_DEPENDS "NA") # Specified as a list or "NA" if no dependencies

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(CutPlanning)
## NEXT_MODULE

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
