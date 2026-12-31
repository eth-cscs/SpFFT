! SPDX-License-Identifier: BSD-3-Clause

! Test of distributed plans with the Fortran modules spfft and spfft_mpi. Run with any number of
! ranks.

program test_fortran_mpi
  use, intrinsic :: iso_c_binding
  use mpi
  use spfft
  use spfft_mpi
  implicit none

  integer(c_int32_t), parameter :: nx = 6, ny = 5, nz = 7, batch_size = 2
  integer(c_int32_t) :: rank, num_ranks, dim_z_local, z_offset, num_global
  integer(c_int32_t), allocatable :: indices(:, :)
  integer :: num_failures, ierror

  call MPI_Init(ierror)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierror)
  call MPI_Comm_size(MPI_COMM_WORLD, num_ranks, ierror)

  num_failures = 0
  call distribute()
  call test_comm()
  call test_plans()
  call test_errors()

  call MPI_Allreduce(MPI_IN_PLACE, num_failures, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierror)
  if (rank == 0 .and. num_failures == 0) print '(a)', 'All tests passed.'
  call MPI_Finalize(ierror)
  if (num_failures > 0) error stop 1

contains

  subroutine check(condition, message)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: message

    if (.not. condition) then
      num_failures = num_failures + 1
      print '(a, i0, 2a)', 'FAILED: rank ', rank, ': ', message
    end if
  end subroutine

  ! Split the z-slices into slabs and deal out the z-columns with x = 1, 2, which have no conjugates
  ! in the set for R2C plans.
  subroutine distribute()
    integer(c_int32_t) :: x, y, z, column, n

    dim_z_local = nz / num_ranks + merge(1, 0, rank < mod(nz, num_ranks))
    z_offset = rank * (nz / num_ranks) + min(rank, mod(nz, num_ranks))
    num_global = 2 * ny * nz

    allocate (indices(3, count([(mod(column, num_ranks) == rank, column=0, 2 * ny - 1)]) * nz))
    n = 0
    do y = 0, ny - 1
      do x = 1, 2
        if (mod(2 * y + x - 1, num_ranks) /= rank) cycle
        do z = 0, nz - 1
          n = n + 1
          indices(:, n) = [x, y, z]
        end do
      end do
    end do
  end subroutine

  subroutine test_comm()
    type(spfft_comm) :: comm
    integer :: native, result

    call spfft_mpi_comm_create(comm, MPI_COMM_WORLD)
    call check(comm%rank() == rank, 'comm rank')
    call check(comm%size() == num_ranks, 'comm size')
    call spfft_mpi_comm_native_handle(comm, native)
    call MPI_Comm_compare(native, MPI_COMM_WORLD, result, ierror)
    call check(result == MPI_CONGRUENT, 'native handle')

    ! Creating it again replaces the communicator.
    call spfft_mpi_comm_create(comm, MPI_COMM_SELF)
    call check(comm%size() == 1, 'comm created again')
  end subroutine

  subroutine test_plans()
    type(spfft_comm) :: comm, plan_comm
    type(spfft_options) :: opts
    type(spfft_plan_c2c_float) :: c2c_float
    type(spfft_plan_c2c_double) :: c2c_double
    type(spfft_plan_r2c_float) :: r2c_float
    type(spfft_plan_r2c_double) :: r2c_double
    complex(c_float), allocatable :: freq_float(:, :), back_float(:, :), space_float(:, :, :, :)
    complex(c_double), allocatable :: freq(:, :), back(:, :), space(:, :, :, :)
    real(c_float), allocatable :: real_space_float(:, :, :, :)
    real(c_double), allocatable :: real_space(:, :, :, :)
    integer(c_int32_t) :: b, i, n
    logical :: has_value

    n = size(indices, 2)
    allocate (freq(n, batch_size), back(n, batch_size))
    allocate (space(nx, ny, dim_z_local, batch_size), real_space(nx, ny, dim_z_local, batch_size))
    allocate (freq_float(n, batch_size), back_float(n, batch_size))
    allocate (space_float(nx, ny, dim_z_local, batch_size))
    allocate (real_space_float(nx, ny, dim_z_local, batch_size))
    do b = 1, batch_size
      do i = 1, n
        freq(i, b) = frequency_value(indices(:, i), b)
      end do
    end do
    freq_float = cmplx(freq, kind=c_float)

    call opts%create()
    call spfft_mpi_comm_create(comm, MPI_COMM_WORLD)
    call c2c_float%create_distributed(comm, nx, ny, nz, dim_z_local, indices)
    call c2c_double%create_distributed(comm, nx, ny, nz, dim_z_local, indices, opts)
    call r2c_float%create_distributed(comm, nx, ny, nz, dim_z_local, indices)
    call r2c_double%create_distributed(comm, nx, ny, nz, dim_z_local, indices, opts)
    ! The plans keep the MPI communicator.
    call comm%destroy()

    call check(c2c_double%dim_z_local() == dim_z_local, 'dim_z_local')
    call check(c2c_double%local_z_offset() == z_offset, 'local_z_offset')
    call check(c2c_double%num_local_elements() == n, 'num_local_elements')
    call check(c2c_double%num_global_elements() == num_global, 'num_global_elements')
    call check(c2c_double%dense_buffer_size(batch_size) == size(space), 'dense_buffer_size')
    call c2c_double%get_communicator(plan_comm, has_value)
    call check(has_value, 'get_communicator')
    call check(plan_comm%size() == num_ranks, 'size of plan communicator')

    call c2c_double%backward(batch_size, freq, space)
    call check(all(abs(space - expected_space()) < 1e-10_c_double), 'c2c_double backward')
    call c2c_double%forward(batch_size, space, back, SPFFT_FULL_SCALING)
    call check(all(abs(back - freq) < 1e-10_c_double), 'c2c_double forward')

    call r2c_double%backward(batch_size, freq, real_space)
    call check(all(abs(real_space - 2 * real(expected_space())) < 1e-10_c_double), &
               'r2c_double backward')
    call r2c_double%forward(batch_size, real_space, back, SPFFT_FULL_SCALING)
    call check(all(abs(back - freq) < 1e-10_c_double), 'r2c_double forward')

    call c2c_float%backward(batch_size, freq_float, space_float)
    call check(all(abs(space_float - expected_space()) < 1e-1_c_double), 'c2c_float backward')
    call c2c_float%forward(batch_size, space_float, back_float, SPFFT_FULL_SCALING)
    call check(all(abs(back_float - freq_float) < 1e-2_c_float), 'c2c_float forward')

    call r2c_float%backward(batch_size, freq_float, real_space_float)
    call check(all(abs(real_space_float - 2 * real(expected_space())) < 1e-1_c_double), &
               'r2c_float backward')
    call r2c_float%forward(batch_size, real_space_float, back_float, SPFFT_FULL_SCALING)
    call check(all(abs(back_float - freq_float) < 1e-2_c_float), 'r2c_float forward')
  end subroutine

  function frequency_value(triplet, b) result(val)
    integer(c_int32_t), intent(in) :: triplet(3), b
    complex(c_double) :: val

    val = cmplx(b + triplet(1), triplet(2) - 0.5_c_double * triplet(3), c_double)
  end function

  ! Local slab of the C2C backward transform by definition, a sum over the frequencies of all ranks.
  function expected_space() result(slab)
    complex(c_double) :: slab(nx, ny, dim_z_local, batch_size)
    real(c_double), parameter :: two_pi = 6.283185307179586_c_double
    integer(c_int32_t) :: b, x, y, z, kx, ky, kz
    real(c_double) :: phase

    slab = 0
    do b = 1, batch_size
      do z = 1, dim_z_local
        do y = 1, ny
          do x = 1, nx
            do kz = 0, nz - 1
              do ky = 0, ny - 1
                do kx = 1, 2
                  phase = two_pi * (real(kx * (x - 1), c_double) / nx + &
                                    real(ky * (y - 1), c_double) / ny + &
                                    real(kz * (z_offset + z - 1), c_double) / nz)
                  slab(x, y, z, b) = slab(x, y, z, b) + &
                                     frequency_value([kx, ky, kz], b) * &
                                     cmplx(cos(phase), sin(phase), c_double)
                end do
              end do
            end do
          end do
        end do
      end do
    end do
  end function

  subroutine test_errors()
    type(spfft_comm) :: comm
    type(spfft_plan_c2c_double) :: plan
    integer(c_int32_t) :: bad_indices(2, 1)
    integer(c_int) :: ierr
    integer :: native

    call spfft_mpi_comm_create(comm, MPI_COMM_NULL, ierr)
    call check(ierr == SPFFT_INPUT_ERROR, 'create with MPI_COMM_NULL')
    call check(.not. c_associated(comm%c_handle()), 'handle after failed creation')
    call spfft_mpi_comm_native_handle(comm, native, ierr)
    call check(ierr == SPFFT_INPUT_ERROR, 'native handle without communicator')

    ! An error on one rank is returned on all ranks, also for an invalid shape of the indices.
    call spfft_mpi_comm_create(comm, MPI_COMM_WORLD)
    bad_indices = 0
    if (rank == 0) then
      call plan%create_distributed(comm, nx, ny, nz, dim_z_local, bad_indices, ierr=ierr)
    else
      call plan%create_distributed(comm, nx, ny, nz, dim_z_local, indices, ierr=ierr)
    end if
    call check(ierr == SPFFT_INPUT_ERROR, 'invalid shape of indices on one rank')
  end subroutine

end program
