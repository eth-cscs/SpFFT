# SPDX-License-Identifier: BSD-3-Clause

# 'docs' target: builds the HTML documentation into <build>/docs/html.
#
# Requires Doxygen and Sphinx with the packages listed in docs/requirements.txt, e.g.
#   python3 -m venv .venv && .venv/bin/pip install -r docs/requirements.txt
#   cmake -DSPFFT_BUILD_DOCS=ON -DSPHINX_BUILD_EXECUTABLE=$PWD/.venv/bin/sphinx-build ...

find_package(Doxygen REQUIRED)
find_program(SPHINX_BUILD_EXECUTABLE NAMES sphinx-build REQUIRED
  DOC "sphinx-build executable (from an environment with docs/requirements.txt installed)"
)

set(SPFFT_DOCS_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/html")

# Sphinx tracks dependencies itself, so the target always runs and rebuilds what changed.
add_custom_target(docs
  COMMAND ${CMAKE_COMMAND} -E env
          "DOXYGEN_EXECUTABLE=${DOXYGEN_EXECUTABLE}"
          "SPFFT_DOXYGEN_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/doxygen"
          ${SPHINX_BUILD_EXECUTABLE} -b html -W --keep-going
          -d "${CMAKE_CURRENT_BINARY_DIR}/doctrees"
          "${CMAKE_CURRENT_SOURCE_DIR}" "${SPFFT_DOCS_OUTPUT_DIR}"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building HTML documentation in ${SPFFT_DOCS_OUTPUT_DIR}"
  VERBATIM
)
