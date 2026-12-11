// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/config.h>
#include <spfft/communicator.hpp>
#include <spfft/exceptions.hpp>

#include "spfft/access.hpp"
#include "spfft/communicator_impl.hpp"

#ifdef SPFFT_MPI
#include <spfft/mpi.hpp>

#include "spfft/mpi_util.hpp"
#endif

#include <memory>
#include <utility>

namespace spfft {

Communicator::Communicator(std::shared_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

Communicator::Communicator(const Communicator&) noexcept = default;
Communicator& Communicator::operator=(const Communicator&) noexcept = default;
Communicator::Communicator(Communicator&&) noexcept = default;
Communicator& Communicator::operator=(Communicator&&) noexcept = default;
Communicator::~Communicator() = default;

IntType Communicator::rank() const noexcept { return impl_->rank; }

IntType Communicator::size() const noexcept { return impl_->size; }

#ifdef SPFFT_MPI
namespace mpi {

Communicator make_communicator(MPI_Comm comm) {
  detail::check_mpi_usable();
  if (comm == MPI_COMM_NULL) {
    throw InputError("SpFFT: MPI communicator must not be MPI_COMM_NULL");
  }
  int is_inter = 0;
  detail::mpi_check(MPI_Comm_test_inter(comm, &is_inter), "MPI_Comm_test_inter");
  if (is_inter) {
    throw InputError("SpFFT: Inter-communicators are not supported");
  }

  return detail::Access::create_communicator(detail::MpiCommHandle::duplicate(comm));
}

MPI_Comm native_handle(const Communicator& comm) noexcept {
  return detail::Access::impl(comm)->comm;
}

}  // namespace mpi
#endif  // SPFFT_MPI

}  // namespace spfft
