# SPDX-License-Identifier: BSD-3-Clause

"""Sphinx configuration for the SpFFT documentation.

Doxygen is run from here, so a plain ``sphinx-build`` (locally, in CI and on Read the Docs)
builds the complete documentation. Set ``DOXYGEN_EXECUTABLE`` to choose the Doxygen binary.
"""

import os
import re
import subprocess
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
ROOT_DIR = DOCS_DIR.parent


def _project_version() -> str:
    cmake = (ROOT_DIR / "CMakeLists.txt").read_text()
    match = re.search(r"project\(SpFFT\s+VERSION\s+([0-9.]+)", cmake)
    return match.group(1) if match else "unknown"


def _run_doxygen() -> Path:
    out_dir = Path(os.environ.get("SPFFT_DOXYGEN_OUTPUT", DOCS_DIR / "_build" / "doxygen"))
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SPFFT_DOXYGEN_OUTPUT=str(out_dir))
    doxygen = os.environ.get("DOXYGEN_EXECUTABLE", "doxygen")
    subprocess.run([doxygen, "Doxyfile"], cwd=DOCS_DIR, env=env, check=True)
    xml_dir = out_dir / "xml"
    _fix_function_pointer_typedefs(xml_dir)
    return xml_dir


def _fix_function_pointer_typedefs(xml_dir: Path) -> None:
    """Rewrite function pointer typedefs into a form Breathe can parse.

    Doxygen describes ``typedef void* (*F)(int);`` with type ``void *(*)`` and argsstring
    ``(int)``, which Breathe joins into the invalid ``void *(*) F (int)``. Moving the closing
    parenthesis to the argsstring gives the valid ``void *(* F )(int)``.
    """
    for path in xml_dir.glob("*.xml"):
        tree = ET.parse(path)
        changed = False
        for member in tree.iter("memberdef"):
            if member.get("kind") != "typedef":
                continue
            type_elem = member.find("type")
            args_elem = member.find("argsstring")
            if type_elem is None or args_elem is None or len(type_elem):
                continue
            type_text = (type_elem.text or "").rstrip()
            if type_text.endswith("(*)") and (args_elem.text or "").startswith("("):
                type_elem.text = type_text[:-1]
                args_elem.text = ")" + args_elem.text
                changed = True
        if changed:
            tree.write(path, encoding="utf-8", xml_declaration=True)


# -- Project ---------------------------------------------------------------------------------

project = "SpFFT"
author = "SpFFT developers"
copyright = "SpFFT developers"
release = _project_version()
version = ".".join(release.split(".")[:2])

# -- General ---------------------------------------------------------------------------------

extensions = [
    "breathe",
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
]

source_suffix = {".md": "markdown"}
exclude_patterns = ["_build", "README.md"]

myst_enable_extensions = ["colon_fence", "dollarmath", "deflist"]
myst_heading_anchors = 3

primary_domain = "cpp"
highlight_language = "cpp"

# C++20 attributes and keywords that appear in signatures.
cpp_id_attributes = ["SPFFT_EXPORT"]
c_id_attributes = ["SPFFT_EXPORT"]

# -- Breathe ---------------------------------------------------------------------------------

# Breathe does not know the <conceptparts> element of newer Doxygen versions. It only drops the
# concept's definition from the output, the documentation of the concept is still shown.
warnings.filterwarnings("ignore", message=r".*unexpected element \"conceptparts\"")

breathe_projects = {"spfft": str(_run_doxygen())}
breathe_default_project = "spfft"
breathe_domain_by_extension = {"h": "c", "hpp": "cpp"}
breathe_default_members = ("members",)
breathe_show_include = True

# -- HTML ------------------------------------------------------------------------------------

html_theme = "furo"
html_title = f"SpFFT {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "source_repository": "https://github.com/eth-cscs/SpFFT",
    "source_branch": "develop",
    "source_directory": "docs/",
}

copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True
