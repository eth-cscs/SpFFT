! SPDX-License-Identifier: BSD-3-Clause

! Test of a local plan type, included in test_fortran.F90 for each of them with these macros:
!   TEST_NAME   name of the test subroutine
!   PLAN_NAME   name in messages
!   PLAN_TYPE   plan type
!   REAL_KIND   kind of the values
!   DENSE_TYPE  type of the dense values: real or complex
!   DENSE_VALUE conversion of a complex(c_double) value to a dense value
!   IS_REAL     .true. for R2C plans

subroutine TEST_NAME()
  integer(c_int32_t), parameter :: nx = 8, ny = 5, nz = 6, batch_size = 2, n = 4
  ! Frequencies with 0 < x < nx / 2, so that the conjugates of the R2C values are not in the set.
  integer(c_int32_t), parameter :: indices(3, n) = &
                                   reshape([1, 0, 0, 1, -2, 3, 2, 1, -1, 3, 2, 1], [3, n])
  real(REAL_KIND), parameter :: tol = 1000 * epsilon(real(1, REAL_KIND))

  type(PLAN_TYPE) :: plan, other_plan
  type(spfft_options) :: opts
  type(spfft_comm) :: comm
  complex(REAL_KIND) :: freq(n, batch_size)
  complex(REAL_KIND), target :: freq_back(n, batch_size)
  DENSE_TYPE(REAL_KIND) :: expected(nx, ny, nz, batch_size)
  DENSE_TYPE(REAL_KIND), target :: space(nx, ny, nz, batch_size)
  real(REAL_KIND) :: multiplier(nx, ny, nz)
  integer(c_int32_t) :: bad_indices(2, n), no_indices(3, 0)
  complex(REAL_KIND) :: no_freq(0)
  type(c_ptr) :: handle
  integer(c_int32_t) :: val
  integer(c_int) :: ierr
  integer :: b, i, x, y, z
  logical :: has_value

  test_name = PLAN_NAME

  do b = 1, batch_size
    do i = 1, n
      freq(i, b) = cmplx(i, 10 * b - i, REAL_KIND)
    end do
    do z = 1, nz
      do y = 1, ny
        do x = 1, nx
          expected(x, y, z, b) = grid_value(cmplx(freq(:, b), kind=c_double), x - 1, y - 1, z - 1)
        end do
      end do
    end do
  end do

  ! Local plan with default options, and all queries.
  call plan%create(nx, ny, nz, indices)
  call check(plan%dim_x() == nx, 'dim_x')
  call check(plan%dim_y() == ny, 'dim_y')
  call check(plan%dim_z() == nz, 'dim_z')
  call check(plan%dim_z_local() == nz, 'dim_z_local')
  call check(plan%local_z_offset() == 0, 'local_z_offset')
  call check(plan%num_local_elements() == n, 'num_local_elements')
  call check(plan%num_global_elements() == n, 'num_global_elements')
  call check(plan%dense_buffer_size(batch_size) == size(space), 'dense_buffer_size')
  call check(plan%sparse_buffer_size(batch_size) == size(freq), 'sparse_buffer_size')
  call check(any(plan%processing_unit() == [SPFFT_PU_HOST, SPFFT_PU_GPU]), 'processing_unit')
  call check(plan%num_threads() >= 1, 'num_threads')
  call plan%get_communicator(comm, has_value)
  call check(.not. has_value .and. .not. c_associated(comm%c_handle()), 'get_communicator')

  ! Transforms, compared to the definition.
  space = 0
  call plan%backward(batch_size, freq, space)
  call check(maxval(abs(space - expected)) < tol * maxval(abs(expected)), 'backward')

  freq_back = 0
  call plan%forward(batch_size, space, freq_back, SPFFT_FULL_SCALING)
  call check(maxval(abs(freq_back - freq)) < tol * maxval(abs(freq)), 'forward')

  call plan%forward(batch_size, space, freq_back)
  call check(maxval(abs(freq_back / (nx * ny * nz) - freq)) < tol * maxval(abs(freq)), &
             'forward without scaling')

  ! The same plan with another batch size.
  space = 0
  call plan%backward(1, freq(:, 2:2), space(:, :, :, 1:1))
  call check(maxval(abs(space(:, :, :, 1) - expected(:, :, :, 2))) < &
             tol * maxval(abs(expected)), 'backward with batch size 1')
  call check(maxval(abs(space(:, :, :, 2))) <= 0, 'output beyond batch size 1')
  call check(plan%dense_buffer_size(1) == nx * ny * nz, 'dense_buffer_size for batch size 1')
  space = expected

  multiplier = 3
  freq_back = 0
  call plan%backward_multiply_forward(batch_size, freq, multiplier, freq_back, SPFFT_FULL_SCALING)
  call check(maxval(abs(freq_back / 3 - freq)) < tol * maxval(abs(freq)), &
             'backward_multiply_forward')

  ! Variants with addresses.
  call plan%forward_ptr(batch_size, c_loc(space), c_loc(freq_back), SPFFT_FULL_SCALING)
  call check(maxval(abs(freq_back - freq)) < tol * maxval(abs(freq)), 'forward_ptr')
  space = 0
  call plan%backward_ptr(batch_size, c_loc(freq_back), c_loc(space), SPFFT_NO_SCALING, ierr)
  call check(ierr == SPFFT_SUCCESS, 'backward_ptr ierr')
  call check(maxval(abs(space - expected)) < tol * maxval(abs(expected)), 'backward_ptr')
  call run_multiply_ptr(freq, multiplier, freq_back)
  call check(maxval(abs(freq_back / 3 - freq)) < tol * maxval(abs(freq)), &
             'backward_multiply_forward_ptr')

  ! Errors.
  call plan%backward_ptr(batch_size, c_null_ptr, c_loc(space), ierr=ierr)
  call check(ierr == SPFFT_INPUT_ERROR, 'null input')
  call check(len(spfft_last_error_message()) > 0, 'null input message')
  call plan%backward(0, freq, space, ierr=ierr)
  call check(ierr == SPFFT_INPUT_ERROR, 'invalid batch size')
  call other_plan%create(-1, ny, nz, indices, ierr=ierr)
  call check(ierr == SPFFT_INPUT_ERROR, 'invalid dimension')
  call check(.not. c_associated(other_plan%c_handle()), 'handle after failed creation')
  bad_indices = 0
  call other_plan%create(nx, ny, nz, bad_indices, ierr=ierr)
  call check(ierr == SPFFT_INPUT_ERROR, 'invalid shape of indices')
  val = other_plan%dim_x(ierr)
  call check(val == 0 .and. ierr == SPFFT_INPUT_ERROR, 'query without plan')
  call other_plan%create_distributed(comm, nx, ny, nz, nz, indices, ierr=ierr)
  call check(ierr == SPFFT_INPUT_ERROR, 'distributed plan without communicator')

  ! Ownership of the handle.
  handle = plan%c_handle()
  call other_plan%adopt_c_handle(plan%release_c_handle())
  call check(.not. c_associated(plan%c_handle()), 'release_c_handle')
  call check(c_associated(other_plan%c_handle(), handle), 'adopt_c_handle')
  call check(other_plan%dim_x() == nx, 'moved plan')
  call plan%adopt_c_handle(other_plan%release_c_handle())
  plan = other_plan
  call check(.not. c_associated(plan%c_handle()), 'assignment without handle')
  call plan%destroy()
  call plan%destroy()
  call check(.not. c_associated(plan%c_handle()), 'destroy')

  ! Creating a plan again replaces it. Options are only needed during creation.
  call opts%create()
  call opts%set_processing_unit(SPFFT_PU_HOST)
  call opts%set_num_threads(1)
  call plan%create(nx, ny, nz, indices, opts)
  call plan%create(nx, ny, nz, indices(:, ::2), opts)
  call opts%destroy()
  call check(plan%num_local_elements() == 2, 'plan created again')
  call check(plan%processing_unit() == SPFFT_PU_HOST, 'processing unit from options')

  ! Empty index set.
  call plan%create(nx, ny, nz, no_indices)
  space = 1
  call plan%backward(batch_size, no_freq, space)
  call check(maxval(abs(space)) <= 0, 'backward with empty index set')

contains

  ! Value of the backward transform by definition.
  function grid_value(values, x, y, z) result(val)
    complex(c_double), intent(in) :: values(:)
    integer, intent(in) :: x, y, z
    DENSE_TYPE(REAL_KIND) :: val
    real(c_double), parameter :: two_pi = 6.283185307179586_c_double
    complex(c_double) :: total
    real(c_double) :: phase
    integer :: k

    total = 0
    do k = 1, size(values)
      phase = two_pi * (real(indices(1, k) * x, c_double) / nx + &
                        real(indices(2, k) * y, c_double) / ny + &
                        real(indices(3, k) * z, c_double) / nz)
      total = total + values(k) * cmplx(cos(phase), sin(phase), c_double)
    end do
    ! An R2C plan adds the conjugate values.
    if (IS_REAL) total = 2 * real(total, c_double)
    val = DENSE_VALUE(total)
  end function

  subroutine run_multiply_ptr(input, factor, output)
    complex(REAL_KIND), intent(in), target :: input(:, :)
    real(REAL_KIND), intent(in), target :: factor(:, :, :)
    complex(REAL_KIND), intent(inout), target :: output(:, :)

    output = 0
    call plan%backward_multiply_forward_ptr(batch_size, c_loc(input), c_loc(factor), &
                                            c_loc(output), SPFFT_FULL_SCALING)
  end subroutine

end subroutine
