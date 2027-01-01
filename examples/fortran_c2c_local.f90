! SPDX-License-Identifier: BSD-3-Clause

! Local complex-to-complex transform with the Fortran interface.
!
! Errors stop the program unless the optional argument ierr is passed.

program fortran_c2c_local
  use, intrinsic :: iso_c_binding, only: c_double, c_int, c_int32_t
  use spfft
  implicit none

  integer(c_int32_t), parameter :: dim_x = 16, dim_y = 16, dim_z = 16
  integer(c_int32_t), parameter :: radius = 6

  type(spfft_options) :: opts
  type(spfft_plan_c2c_double) :: plan
  integer(c_int32_t), allocatable :: indices(:, :)
  complex(c_double), allocatable :: freq(:), freq_back(:), space(:, :, :)
  integer(c_int32_t) :: x, y, z, n
  integer(c_int) :: ierr
  real(c_double) :: max_error

  ! [create-indices]
  ! All frequencies inside a sphere, as (x, y, z) triplets in centered indexing. The indices are
  ! frequencies, not array subscripts: the constant term is (0, 0, 0).
  allocate (indices(3, (2 * radius + 1)**3))
  n = 0
  do z = -radius, radius
    do y = -radius, radius
      do x = -radius, radius
        if (x * x + y * y + z * z > radius * radius) cycle
        n = n + 1
        indices(:, n) = [x, y, z]
      end do
    end do
  end do
  ! [create-indices]

  ! [create-plan]
  call opts%create()
  call opts%set_processing_unit(SPFFT_PU_AUTO)

  call plan%create(dim_x, dim_y, dim_z, indices(:, 1:n), opts, ierr)
  if (ierr /= SPFFT_SUCCESS) then
    print '(4a)', 'Plan creation failed: ', spfft_error_string(ierr), ': ', &
      spfft_last_error_message()
    error stop 1
  end if
  ! [create-plan]

  ! [execute]
  ! freq(i) belongs to indices(:, i). The dense grid has the natural Fortran order, x first.
  allocate (freq(n), freq_back(n), space(dim_x, dim_y, dim_z))
  freq = [(cmplx(1, 0.01_c_double * x, c_double), x=1, n)]

  ! Frequency -> space (unscaled), and back with 1 / (dim_x * dim_y * dim_z) scaling.
  call plan%backward(1, freq, space)
  call plan%forward(1, space, freq_back, SPFFT_FULL_SCALING)
  ! [execute]

  max_error = maxval(abs(freq - freq_back))
  print '(i0, a, es10.3)', n, ' sparse elements, max round-trip error ', max_error
  if (max_error > 1e-12_c_double) error stop 1

  ! [cleanup]
  ! Local variables of procedures are released automatically, variables of the main program and of
  ! modules are not.
  call plan%destroy()
  call opts%destroy()
  ! [cleanup]
end program
