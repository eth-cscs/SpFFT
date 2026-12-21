// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/types.hpp>

#include <memory>

namespace spfft {

/**
 * @brief Opaque handle to an MPI communicator used by distributed plans.
 *
 * This type is declared in every build, so that plan headers never have to include
 * `<mpi.h>`. Instances can only be created with spfft::mpi::make_communicator() from
 * `<spfft/mpi.hpp>`, which exists only in builds with MPI support. Using distributed plans
 * against a build without MPI is therefore a compile-time error.
 *
 * Copies are cheap and share the same underlying communicator. Distributed plans created with
 * a Communicator also share this underlying communicator without calling `MPI_Comm_dup` again;
 * create separate Communicators with spfft::mpi::make_communicator() when executing multiple
 * distributed plans concurrently. The underlying communicator is released with `MPI_Comm_free`
 * when the last copy and plan referencing it are destroyed, which must happen before
 * `MPI_Finalize` is called.
 *
 * A moved-from Communicator may only be destroyed or assigned to; calling member or free functions
 * on a moved-from instance is undefined behavior.
 */
class SPFFT_EXPORT Communicator {
public:
  Communicator(const Communicator&) noexcept;
  Communicator& operator=(const Communicator&) noexcept;
  Communicator(Communicator&&) noexcept;
  Communicator& operator=(Communicator&&) noexcept;
  ~Communicator();

  /** @brief Rank of the calling process within this communicator. */
  [[nodiscard]] IntType rank() const noexcept;

  /** @brief Number of processes in this communicator. */
  [[nodiscard]] IntType size() const noexcept;

private:
  friend struct detail::Access;

  struct SPFFT_NO_EXPORT Impl;
  SPFFT_NO_EXPORT explicit Communicator(std::shared_ptr<Impl> impl) noexcept;

  std::shared_ptr<Impl> impl_;
};

}  // namespace spfft
