! SPDX-License-Identifier: BSD-3-Clause

! Distributed complex-to-complex transform with the Fortran interface.
!
! The dense grid is split into z-slabs, the sparse frequencies into z-columns ("sticks"): all
! frequencies with the same (x, y) must be on the same rank. Run with any number of ranks, e.g.
!   mpiexec -n 3 ./example_fortran_c2c_mpi

program fortran_c2c_mpi
  use, intrinsic :: iso_c_binding, only: c_double, c_int32_t
  use mpi_f08
  use spfft
  use spfft_mpi
  implicit none

  integer :: provided

  ! Plans may use several threads, but only this one calls SpFFT, and therefore MPI.
  call MPI_Init_thread(MPI_THREAD_FUNNELED, provided)
  if (provided < MPI_THREAD_FUNNELED) then
    print '(a)', 'MPI does not support MPI_THREAD_FUNNELED'
    call MPI_Abort(MPI_COMM_WORLD, 1)
  end if
  ! All SpFFT objects are local variables of run, so they are destroyed before MPI_Finalize.
  call run()
  call MPI_Finalize()

contains

  subroutine run()
    integer(c_int32_t), parameter :: dim_x = 16, dim_y = 16, dim_z = 16
    integer(c_int32_t), parameter :: radius = 6

    type(spfft_comm) :: comm
    type(spfft_plan_c2c_double) :: plan
    integer(c_int32_t), allocatable :: indices(:, :)
    complex(c_double), allocatable :: freq(:), freq_back(:), slab(:, :, :)
    integer(c_int32_t) :: rank, num_ranks, dim_z_local, x, y, z, n, column
    real(c_double) :: local_error, max_error

    ! [communicator]
    ! With the mpi module, pass the integer handle MPI_COMM_WORLD itself.
    call spfft_mpi_comm_create(comm, MPI_COMM_WORLD%mpi_val)
    rank = comm%rank()
    num_ranks = comm%size()
    ! [communicator]

    ! [distribute]
    ! Space domain: split the z-slices into contiguous slabs.
    dim_z_local = dim_z / num_ranks
    if (rank < mod(dim_z, num_ranks)) dim_z_local = dim_z_local + 1

    ! Frequency domain: assign each (x, y) column of the sphere to one rank, round-robin.
    allocate (indices(3, (2 * radius + 1)**3))
    n = 0
    column = 0
    do y = -radius, radius
      do x = -radius, radius
        if (x * x + y * y > radius * radius) cycle
        column = column + 1
        if (mod(column - 1, num_ranks) /= rank) cycle
        do z = -radius, radius
          if (x * x + y * y + z * z > radius * radius) cycle
          n = n + 1
          indices(:, n) = [x, y, z]
        end do
      end do
    end do
    ! [distribute]

    ! [create-plan]
    call plan%create_distributed(comm, dim_x, dim_y, dim_z, dim_z_local, indices(:, 1:n))
    ! [create-plan]

    ! [execute]
    allocate (freq(n), freq_back(n), slab(dim_x, dim_y, dim_z_local))
    freq = [(cmplx(1 + rank, 0.01_c_double * x, c_double), x=1, n)]

    ! Collective over the communicator: all ranks must call the same transforms in the same order,
    ! with the same batch size and scaling. This is not checked.
    call plan%backward(1, freq, slab)
    call plan%forward(1, slab, freq_back, SPFFT_FULL_SCALING)
    ! [execute]

    local_error = 0
    if (n > 0) local_error = maxval(abs(freq - freq_back))
    call MPI_Allreduce(local_error, max_error, 1, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD)

    print '(a, i0, a, i0, a, i0, a, i0, a)', 'rank ', rank, ': z-slices ', &
      plan%local_z_offset() + 1, ' to ', plan%local_z_offset() + plan%dim_z_local(), ', ', &
      plan%num_local_elements(), ' sparse elements'
    if (rank == 0) then
      print '(i0, a, es10.3)', plan%num_global_elements(), &
        ' sparse elements in total, max round-trip error ', max_error
    end if
    if (max_error > 1e-12_c_double) error stop 1
  end subroutine

end program
