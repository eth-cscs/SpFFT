# SpFFT documentation

The documentation is built with [Sphinx](https://www.sphinx-doc.org/). The API reference is
generated from the comments in `include/spfft/` by [Doxygen](https://www.doxygen.nl/) and
[Breathe](https://breathe.readthedocs.io/); the pages are Markdown
([MyST](https://myst-parser.readthedocs.io/)).

## Building

Requires Doxygen and Python 3:

```sh
python3 -m venv .venv
.venv/bin/pip install -r docs/requirements.txt
.venv/bin/sphinx-build -b html -W --keep-going docs docs/_build/html
```

`conf.py` runs Doxygen itself. Open `docs/_build/html/index.html` to view the result.

From CMake, configure with `-DSPFFT_BUILD_DOCS=ON` (and `-DSPHINX_BUILD_EXECUTABLE=` if
`sphinx-build` is not on the `PATH`) and build the `docs` target.

## Layout

| Path | Contents |
| --- | --- |
| `index.md`, `installation.md`, `migration-v1.md` | Overview, build instructions, migration guide |
| `concepts/` | Explanations: transforms, indexing, layout, R2C, MPI, GPU, GPU tuning, memory, errors |
| `examples/` | Pages that include the programs in `../examples/` |
| `api/` | C++ and C API reference (Breathe directives), Fortran API reference |
| `Doxyfile` | Doxygen configuration (XML output only) |
| `_static/` | CSS and images |

## Writing

- Code shown in the documentation lives in `../examples/`, which is compiled and run as tests.
  Include it with `literalinclude` and `// [name]` markers instead of copying code into a page.
- Doxygen warnings are errors: document every parameter of a function once any is documented.
- `_static/distribution.svg` is a plain SVG file; edit it directly.
