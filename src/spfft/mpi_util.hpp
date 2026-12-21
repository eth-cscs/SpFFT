// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>

#ifdef SPFFT_MPI

#include <spfft/exceptions.hpp>

#include <mpi.h>

#include <string>
#include <utility>

namespace spfft::detail {

inline void mpi_check(int status, const char* context = nullptr) {
  if (status != MPI_SUCCESS) {
    char err_str[MPI_MAX_ERROR_STRING];
    int err_len = 0;
    if (MPI_Error_string(status, err_str, &err_len) == MPI_SUCCESS && err_len > 0) {
      std::string msg = "SpFFT: MPI error";
      if (context) {
        msg += " in ";
        msg += context;
      }
      msg += ": ";
      msg.append(err_str, static_cast<std::size_t>(err_len));
      throw MPIError(msg);
    }
    if (context) {
      throw MPIError(std::string("SpFFT: MPI error in ") + context);
    }
    throw MPIError();
  }
}

// Throws unless MPI is initialized and not yet finalized.
inline void check_mpi_usable() {
  int initialized = 0;
  mpi_check(MPI_Initialized(&initialized), "MPI_Initialized");
  if (!initialized) {
    throw MPIError("SpFFT: MPI is not initialized");
  }
  int finalized = 0;
  mpi_check(MPI_Finalized(&finalized), "MPI_Finalized");
  if (finalized) {
    throw MPIError("SpFFT: MPI is finalized");
  }
}

template <typename T>
[[nodiscard]] inline MPI_Datatype mpi_elementary_type();

template <>
[[nodiscard]] inline MPI_Datatype mpi_elementary_type<float>() {
  return MPI_FLOAT;
}

template <>
[[nodiscard]] inline MPI_Datatype mpi_elementary_type<double>() {
  return MPI_DOUBLE;
}

class MpiDatatypeHandle {
public:
  MpiDatatypeHandle() noexcept = default;

  static MpiDatatypeHandle create_contiguous(int count, MPI_Datatype old_type) {
    // The handle owns the type only once it was created: a failed call may leave garbage in its
    // output.
    MPI_Datatype type = MPI_DATATYPE_NULL;
    mpi_check(MPI_Type_contiguous(count, old_type, &type), "MPI_Type_contiguous");
    MpiDatatypeHandle handle;
    handle.type_ = type;
    mpi_check(MPI_Type_commit(&handle.type_), "MPI_Type_commit");
    return handle;
  }

  ~MpiDatatypeHandle() { reset(); }

  MpiDatatypeHandle(const MpiDatatypeHandle&) = delete;
  MpiDatatypeHandle& operator=(const MpiDatatypeHandle&) = delete;

  MpiDatatypeHandle(MpiDatatypeHandle&& other) noexcept
      : type_(std::exchange(other.type_, MPI_DATATYPE_NULL)) {}

  MpiDatatypeHandle& operator=(MpiDatatypeHandle&& other) noexcept {
    if (this != &other) {
      reset();
      type_ = std::exchange(other.type_, MPI_DATATYPE_NULL);
    }
    return *this;
  }

  [[nodiscard]] MPI_Datatype get() const noexcept { return type_; }

private:
  void reset() noexcept {
    if (type_ != MPI_DATATYPE_NULL) {
      int finalized = 0;
      if (MPI_Finalized(&finalized) == MPI_SUCCESS && !finalized) {
        MPI_Type_free(&type_);
      }
      type_ = MPI_DATATYPE_NULL;
    }
  }

  MPI_Datatype type_ = MPI_DATATYPE_NULL;
};

// Move-only owner of a communicator from MPI_Comm_dup.
class MpiCommHandle {
public:
  MpiCommHandle() noexcept = default;

  static MpiCommHandle duplicate(MPI_Comm comm) {
    // The handle owns the communicator only once it was created: a failed call may leave garbage
    // in its output.
    MPI_Comm dup = MPI_COMM_NULL;
    mpi_check(MPI_Comm_dup(comm, &dup), "MPI_Comm_dup");
    MpiCommHandle handle;
    handle.comm_ = dup;
    return handle;
  }

  ~MpiCommHandle() { reset(); }

  MpiCommHandle(const MpiCommHandle&) = delete;
  MpiCommHandle& operator=(const MpiCommHandle&) = delete;

  MpiCommHandle(MpiCommHandle&& other) noexcept
      : comm_(std::exchange(other.comm_, MPI_COMM_NULL)) {}

  MpiCommHandle& operator=(MpiCommHandle&& other) noexcept {
    if (this != &other) {
      reset();
      comm_ = std::exchange(other.comm_, MPI_COMM_NULL);
    }
    return *this;
  }

  [[nodiscard]] MPI_Comm get() const noexcept { return comm_; }

private:
  void reset() noexcept {
    if (comm_ != MPI_COMM_NULL) {
      int finalized = 0;
      if (MPI_Finalized(&finalized) == MPI_SUCCESS && !finalized) {
        MPI_Comm_free(&comm_);
      }
      comm_ = MPI_COMM_NULL;
    }
  }

  MPI_Comm comm_ = MPI_COMM_NULL;
};

}  // namespace spfft::detail

#endif  // SPFFT_MPI
