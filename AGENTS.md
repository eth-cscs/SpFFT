# AGENTS.md

Guidelines for agents working in this repository.

## Language

- Use C++20.

## Formatting

- If clang-format is available, run clang-format on every source file after editing it:

  ```sh
  clang-format -i <files>
  ```

  The style is defined in `.clang-format`.

## Resource management

- Use RAII when possible: tie every resource (memory, file handles, MPI communicators, GPU
  streams and events, FFT plans) to an object that releases it in its destructor. Avoid manual
  `new`/`delete` and paired create/destroy calls in C++ code.

## Error menagement

- Throw exceptions for runtime errors. Returned error values from external libraries should be converted to exceptions.
- The C interface should not expose exceptions and convert to error values at the interface boundary
