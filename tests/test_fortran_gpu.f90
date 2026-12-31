! SPDX-License-Identifier: BSD-3-Clause

! Test of the Fortran module spfft_gpu.

program test_fortran_gpu
  use, intrinsic :: iso_c_binding
  use spfft
  use spfft_gpu
  implicit none

  integer :: num_failures

  num_failures = 0
  call check(any(spfft_gpu_backend() == [SPFFT_GPU_BACKEND_CUDA, SPFFT_GPU_BACKEND_ROCM]), &
             'backend')
  call test_options()
  call test_plans(SPFFT_PU_HOST)
  if (spfft_has_gpu_device()) call test_plans(SPFFT_PU_GPU)
  if (num_failures > 0) error stop 1
  print '(a)', 'All tests passed.'

contains

  subroutine check(condition, message)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: message

    if (.not. condition) then
      num_failures = num_failures + 1
      print '(2a)', 'FAILED: ', message
    end if
  end subroutine

  subroutine test_options()
    type(spfft_options) :: opts
    integer(c_int32_t) :: device_id
    type(c_ptr) :: stream
    integer, target :: dummy_stream
    integer(c_int) :: ierr
    logical :: enable, has_value

    call spfft_gpu_options_set_device_id(opts, 0, ierr)
    call check(ierr == SPFFT_INPUT_ERROR, 'options without handle')
    call opts%create()

    call spfft_gpu_options_device_id(opts, device_id, has_value)
    call check(.not. has_value, 'default device_id')
    call spfft_gpu_options_set_device_id(opts, 3)
    call spfft_gpu_options_device_id(opts, device_id, has_value)
    call check(has_value .and. device_id == 3, 'device_id')
    call spfft_gpu_options_set_device_id(opts, -1, ierr)
    call check(ierr == SPFFT_INPUT_ERROR, 'invalid device_id')
    call spfft_gpu_options_clear_device_id(opts)
    call spfft_gpu_options_device_id(opts, device_id, has_value)
    call check(.not. has_value, 'clear_device_id')

    ! The stream is not used before creating a plan.
    call spfft_gpu_options_set_stream(opts, c_loc(dummy_stream))
    call spfft_gpu_options_stream(opts, stream, has_value)
    call check(has_value .and. c_associated(stream, c_loc(dummy_stream)), 'stream')
    call spfft_gpu_options_set_stream(opts, c_null_ptr)
    call spfft_gpu_options_stream(opts, stream, has_value)
    call check(has_value .and. .not. c_associated(stream), 'default stream')
    call spfft_gpu_options_clear_stream(opts)
    call spfft_gpu_options_stream(opts, stream, has_value)
    call check(.not. has_value, 'clear_stream')

    call spfft_gpu_options_set_gpu_direct(opts, .true.)
    call spfft_gpu_options_gpu_direct(opts, enable, has_value)
    call check(has_value .and. enable, 'gpu_direct enabled')
    call spfft_gpu_options_set_gpu_direct(opts, .false.)
    call spfft_gpu_options_gpu_direct(opts, enable, has_value)
    call check(has_value .and. .not. enable, 'gpu_direct disabled')
    call spfft_gpu_options_clear_gpu_direct(opts)
    call spfft_gpu_options_gpu_direct(opts, enable, has_value)
    call check(.not. has_value, 'clear_gpu_direct')
  end subroutine

  ! Device and stream have a value only for GPU plans, gpu_direct only for distributed GPU plans.
  subroutine test_plans(processing_unit)
    integer(c_int), intent(in) :: processing_unit
    type(spfft_options) :: opts
    type(spfft_plan_c2c_float) :: c2c_float
    type(spfft_plan_c2c_double) :: c2c_double
    type(spfft_plan_r2c_float) :: r2c_float
    type(spfft_plan_r2c_double) :: r2c_double
    integer(c_int32_t) :: indices(3, 1), device_id
    type(c_ptr) :: stream
    logical :: on_gpu, enable, has_value

    on_gpu = processing_unit == SPFFT_PU_GPU
    indices = 0
    call opts%create()
    call opts%set_processing_unit(processing_unit)
    call c2c_float%create(1, 8, 8, 8, indices, opts)
    call c2c_double%create(1, 8, 8, 8, indices, opts)
    call r2c_float%create(1, 8, 8, 8, indices, opts)
    call r2c_double%create(1, 8, 8, 8, indices, opts)

    call spfft_gpu_plan_device_id(c2c_float, device_id, has_value)
    call check((has_value .eqv. on_gpu) .and. device_id >= 0, 'c2c_float device_id')
    call spfft_gpu_plan_device_id(c2c_double, device_id, has_value)
    call check((has_value .eqv. on_gpu) .and. device_id >= 0, 'c2c_double device_id')
    call spfft_gpu_plan_device_id(r2c_float, device_id, has_value)
    call check((has_value .eqv. on_gpu) .and. device_id >= 0, 'r2c_float device_id')
    call spfft_gpu_plan_device_id(r2c_double, device_id, has_value)
    call check((has_value .eqv. on_gpu) .and. device_id >= 0, 'r2c_double device_id')

    call spfft_gpu_plan_stream(c2c_float, stream, has_value)
    call check(has_value .eqv. on_gpu, 'c2c_float stream')
    call spfft_gpu_plan_stream(c2c_double, stream, has_value)
    call check(has_value .eqv. on_gpu, 'c2c_double stream')
    call spfft_gpu_plan_stream(r2c_float, stream, has_value)
    call check(has_value .eqv. on_gpu, 'r2c_float stream')
    call spfft_gpu_plan_stream(r2c_double, stream, has_value)
    call check(has_value .eqv. on_gpu, 'r2c_double stream')

    call spfft_gpu_plan_gpu_direct(c2c_float, enable, has_value)
    call check(.not. has_value, 'c2c_float gpu_direct')
    call spfft_gpu_plan_gpu_direct(c2c_double, enable, has_value)
    call check(.not. has_value, 'c2c_double gpu_direct')
    call spfft_gpu_plan_gpu_direct(r2c_float, enable, has_value)
    call check(.not. has_value, 'r2c_float gpu_direct')
    call spfft_gpu_plan_gpu_direct(r2c_double, enable, has_value)
    call check(.not. has_value, 'r2c_double gpu_direct')
  end subroutine

end program
