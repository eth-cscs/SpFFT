! SPDX-License-Identifier: BSD-3-Clause

! MPI communicators for distributed SpFFT plans. Only available in builds with MPI support.
!
! Communicators are passed as integer handles: the handles of the mpi module, or comm%mpi_val with
! the mpi_f08 module. This module therefore does not depend on the module files of an MPI library.

module spfft_mpi
  use, intrinsic :: iso_c_binding
  use spfft_errors, only: spfft_check_status
  use spfft, only: spfft_comm
  implicit none
  private

  public :: spfft_mpi_comm_create
  public :: spfft_mpi_comm_native_handle

  ! MPI_Fint is the C type of a default integer.
  interface
    function c_comm_create(comm, mpi_comm) bind(C, name='spfft_mpi_comm_create_fortran') &
      result(err)
      import :: c_int, c_ptr
      type(c_ptr), intent(out) :: comm
      integer, value :: mpi_comm
      integer(c_int) :: err
    end function

    function c_comm_native_handle(comm, mpi_comm) &
      bind(C, name='spfft_mpi_comm_native_handle_fortran') result(err)
      import :: c_int, c_ptr
      type(c_ptr), value :: comm
      integer, intent(inout) :: mpi_comm
      integer(c_int) :: err
    end function
  end interface

contains

  ! Create an SpFFT communicator from an MPI intra-communicator. Collective over mpi_comm, which is
  ! duplicated and may be freed afterwards. A communicator already held by comm is released first.
  !
  ! The duplicate is freed when comm and all plans created with it are destroyed. This must happen
  ! before MPI_Finalize.
  subroutine spfft_mpi_comm_create(comm, mpi_comm, ierr)
    type(spfft_comm), intent(inout) :: comm
    integer, intent(in) :: mpi_comm
    integer(c_int), intent(out), optional :: ierr
    type(c_ptr) :: handle
    integer(c_int) :: status

    call comm%destroy()
    status = c_comm_create(handle, mpi_comm)
    if (c_associated(handle)) call comm%adopt_c_handle(handle)
    call spfft_check_status(status, 'spfft_mpi_comm_create', ierr)
  end subroutine

  ! Get the underlying MPI communicator. It remains owned by comm and must not be freed.
  subroutine spfft_mpi_comm_native_handle(comm, mpi_comm, ierr)
    type(spfft_comm), intent(in) :: comm
    integer, intent(out) :: mpi_comm
    integer(c_int), intent(out), optional :: ierr

    mpi_comm = 0
    call spfft_check_status(c_comm_native_handle(comm%c_handle(), mpi_comm), &
                            'spfft_mpi_comm_native_handle', ierr)
  end subroutine

end module
