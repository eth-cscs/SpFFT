#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Check that the Fortran modules match the C API headers, which no compiler verifies.

Checks that every C function has a Fortran binding, that every enumerator has a Fortran constant
with the same value, and that the C functions sharing a Fortran interface have the same signature
(up to the handle type and the precision).
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Bound through their variants for Fortran MPI handles.
NOT_BOUND = {"spfft_mpi_comm_create", "spfft_mpi_comm_native_handle"}


def read_headers():
    text = "\n".join(path.read_text() for path in sorted((ROOT / "include/spfft").glob("*.h")))
    return re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)


def normalize_type(param):
    """C type of a parameter declaration, with equivalent types mapped to one name."""
    param = re.sub(r"\bSpfft(Const)?(Comm|Options|Plan\w+)\b", "handle", param.strip())
    param = re.sub(r"\bSpfft(ScalingType|ProcessingUnit|MemoryType|Error)\b|\bint32_t\b", "int", param)
    param = re.sub(r"\b(float|double)\b", "real", param)
    param = re.sub(r"\w+$", "", param)  # parameter name
    return re.sub(r"\s", "", param)


def read_c_functions(text):
    """Signatures of the exported functions by name."""
    functions = {}
    for match in re.finditer(r"SPFFT_EXPORT\s+([\w\s*]+?)(\w+)\(([^)]*)\)", text):
        result, name, params = match.groups()
        types = [] if params.strip() == "void" else [normalize_type(p) for p in params.split(",")]
        functions[name] = (normalize_type(result + " _"), *types)
    return functions


def main():
    header_text = read_headers()
    c_functions = read_c_functions(header_text)
    enumerators = dict(re.findall(r"\b(SPFFT_\w+)\s*=\s*(\d+)", header_text))
    if not c_functions or not enumerators:
        sys.exit("error: found no C API in the headers")

    bindings = {}  # interface by C function name
    constants = {}
    for path in sorted(
        p for p in (ROOT / "fortran").iterdir() if p.name.endswith((".f90", ".f90.in"))
    ):
        text = re.sub(r"&\s*\n\s*", "", path.read_text())  # join continued lines
        for interface, name in re.findall(
            r"^\s*(procedure\(\w+\)|function|subroutine)[^\n!]*bind\(C, name='(\w+)'\)",
            text, re.MULTILINE,
        ):
            if name in bindings:
                sys.exit(f"error: {name} is bound twice")
            is_shared = interface.startswith("procedure")
            bindings[name] = f"{path.name}: {interface}" if is_shared else None
        constants.update(re.findall(r"parameter, public :: (SPFFT_\w+) = (\d+)", text))

    errors = []
    for name in sorted(c_functions.keys() - bindings.keys() - NOT_BOUND):
        errors.append(f"{name} has no Fortran binding")
    for name in sorted(n for n in bindings.keys() - c_functions.keys() if n.startswith("spfft_")):
        errors.append(f"{name} is bound in Fortran, but not in the C headers")
    for name in sorted(enumerators.keys() | constants.keys()):
        if enumerators.get(name) != constants.get(name):
            errors.append(f"{name} is {enumerators.get(name)} in C, {constants.get(name)} in Fortran")

    signatures = {}  # first C function by Fortran interface
    for name, interface in bindings.items():
        if interface is None or name not in c_functions:
            continue
        first = signatures.setdefault(interface, name)
        if c_functions[first] != c_functions[name]:
            errors.append(f"{interface} is used for different signatures: {first}{c_functions[first]}"
                          f" and {name}{c_functions[name]}")

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    print(f"Checked {len(c_functions)} functions and {len(enumerators)} enumerators.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
