! SPDX-License-Identifier: BSD-3-Clause

! Test of the Fortran module spfft. Without arguments, runs all tests that return. The arguments
! "copy" and "error" test cases that must stop the program.

module test_fortran_util
  use, intrinsic :: iso_c_binding
  use spfft
  implicit none

  character(len=32) :: test_name = ''
  integer :: num_failures = 0

  ! Modified by the allocator callbacks through user_data.
  type, bind(C) :: allocation_count
    integer(c_int) :: num_allocated
    integer(c_int) :: num_deallocated
  end type

  interface
    function c_aligned_alloc(alignment, size) bind(C, name='aligned_alloc') result(ptr)
      import :: c_ptr, c_size_t
      integer(c_size_t), value :: alignment
      integer(c_size_t), value :: size
      type(c_ptr) :: ptr
    end function

    subroutine c_free(ptr) bind(C, name='free')
      import :: c_ptr
      type(c_ptr), value :: ptr
    end subroutine
  end interface

contains

  subroutine check(condition, message)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: message

    if (.not. condition) then
      num_failures = num_failures + 1
      print '(4a)', 'FAILED: ', trim(test_name), ': ', message
    end if
  end subroutine

  function count_alloc(size, alignment, memory_type, gpu_stream, user_data) bind(C) result(ptr)
    integer(c_size_t), value :: size
    integer(c_size_t), value :: alignment
    integer(c_int), value :: memory_type
    type(c_ptr), value :: gpu_stream
    type(c_ptr), value :: user_data
    type(c_ptr) :: ptr
    type(allocation_count), pointer :: counts

    ptr = c_null_ptr
    if (memory_type /= SPFFT_MEM_HOST .or. c_associated(gpu_stream)) return
    ! aligned_alloc requires a multiple of the alignment.
    ptr = c_aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment)
    call c_f_pointer(user_data, counts)
    counts%num_allocated = counts%num_allocated + 1
  end function

  subroutine count_dealloc(ptr, size, alignment, memory_type, gpu_stream, user_data) bind(C)
    type(c_ptr), value :: ptr
    integer(c_size_t), value :: size
    integer(c_size_t), value :: alignment
    integer(c_int), value :: memory_type
    type(c_ptr), value :: gpu_stream
    type(c_ptr), value :: user_data
    type(allocation_count), pointer :: counts

    if (size == 0 .or. alignment == 0 .or. memory_type /= SPFFT_MEM_HOST) return
    if (c_associated(gpu_stream)) return
    call c_free(ptr)
    call c_f_pointer(user_data, counts)
    counts%num_deallocated = counts%num_deallocated + 1
  end subroutine

end module

module test_fortran_plans
  use, intrinsic :: iso_c_binding
  use spfft
  use test_fortran_util
  implicit none

contains

#define TEST_NAME test_c2c_float
#define PLAN_NAME 'c2c_float'
#define PLAN_TYPE spfft_plan_c2c_float
#define REAL_KIND c_float
#define DENSE_TYPE complex
#define DENSE_VALUE(z) cmplx(z, kind=c_float)
#define IS_REAL .false.
#include "test_fortran_plan.inc"
#undef TEST_NAME
#undef PLAN_NAME
#undef PLAN_TYPE
#undef REAL_KIND
#undef DENSE_VALUE

#define TEST_NAME test_c2c_double
#define PLAN_NAME 'c2c_double'
#define PLAN_TYPE spfft_plan_c2c_double
#define REAL_KIND c_double
#define DENSE_VALUE(z) cmplx(z, kind=c_double)
#include "test_fortran_plan.inc"
#undef TEST_NAME
#undef PLAN_NAME
#undef PLAN_TYPE
#undef REAL_KIND
#undef DENSE_TYPE
#undef DENSE_VALUE
#undef IS_REAL

#define TEST_NAME test_r2c_float
#define PLAN_NAME 'r2c_float'
#define PLAN_TYPE spfft_plan_r2c_float
#define REAL_KIND c_float
#define DENSE_TYPE real
#define DENSE_VALUE(z) real(z, kind=c_float)
#define IS_REAL .true.
#include "test_fortran_plan.inc"
#undef TEST_NAME
#undef PLAN_NAME
#undef PLAN_TYPE
#undef REAL_KIND
#undef DENSE_VALUE

#define TEST_NAME test_r2c_double
#define PLAN_NAME 'r2c_double'
#define PLAN_TYPE spfft_plan_r2c_double
#define REAL_KIND c_double
#define DENSE_VALUE(z) real(z, kind=c_double)
#include "test_fortran_plan.inc"

end module

program test_fortran
  use, intrinsic :: iso_c_binding
  use spfft
  use test_fortran_util
  use test_fortran_plans
  implicit none

  character(len=16) :: mode

  call get_command_argument(1, mode)
  select case (mode)
  case ('copy')
    call stop_at_copy()
  case ('error')
    call stop_at_error()
  case default
    call test_library()
    call test_options()
    call test_allocator()
    call test_c2c_float()
    call test_c2c_double()
    call test_r2c_float()
    call test_r2c_double()
    if (num_failures > 0) error stop 1
    print '(a)', 'All tests passed.'
  end select

contains

  subroutine test_library()
    type(spfft_version_type) :: version
    type(spfft_comm) :: comm
    integer(c_int32_t) :: val
    integer(c_int) :: ierr
    logical :: has_gpu, has_gpu_device

    test_name = 'library'
    version = spfft_version()
    call check(version%major == 2 .and. version%minor >= 0 .and. version%patch >= 0, 'version')
    has_gpu = spfft_has_gpu()
    has_gpu_device = spfft_has_gpu_device()
    call check(has_gpu .or. .not. has_gpu_device, 'has_gpu_device')
#ifdef TEST_MPI
    call check(spfft_has_mpi(), 'has_mpi')
#else
    call check(.not. spfft_has_mpi(), 'has_mpi')
#endif
    call check(spfft_error_string(SPFFT_SUCCESS) == 'Success', 'error_string')
    call check(spfft_error_string(SPFFT_INPUT_ERROR) == 'Invalid input error', 'error_string')

    val = comm%rank(ierr)
    call check(val == 0 .and. ierr /= SPFFT_SUCCESS, 'rank without communicator')
    val = comm%size(ierr)
    call check(val == 0 .and. ierr /= SPFFT_SUCCESS, 'size without communicator')
    call check(len(spfft_last_error_message()) > 0, 'last_error_message')
    call comm%destroy(ierr)
    call check(ierr == SPFFT_SUCCESS, 'destroy without communicator')
  end subroutine

  subroutine test_options()
    type(spfft_options) :: opts, other_opts
    integer(c_int32_t) :: num_threads
    integer(c_int) :: ierr
    logical :: has_value

    test_name = 'options'
    call opts%set_num_threads(2, ierr)
    call check(ierr == SPFFT_INPUT_ERROR, 'set_num_threads before create')

    call opts%create()
    call check(opts%processing_unit() == SPFFT_PU_AUTO, 'default processing_unit')
    call opts%set_processing_unit(SPFFT_PU_HOST)
    call check(opts%processing_unit() == SPFFT_PU_HOST, 'processing_unit')

    call opts%get_num_threads(num_threads, has_value)
    call check(.not. has_value .and. num_threads == 0, 'default num_threads')
    call opts%set_num_threads(3)
    call opts%get_num_threads(num_threads, has_value)
    call check(has_value .and. num_threads == 3, 'num_threads')
    call opts%set_num_threads(0, ierr)
    call check(ierr == SPFFT_INPUT_ERROR, 'invalid num_threads')
    call opts%clear_num_threads()
    call opts%get_num_threads(num_threads, has_value)
    call check(.not. has_value, 'clear_num_threads')

    ! Move the handle to another object.
    call other_opts%adopt_c_handle(opts%release_c_handle())
    call check(.not. c_associated(opts%c_handle()), 'release_c_handle')
    call check(other_opts%processing_unit() == SPFFT_PU_HOST, 'adopt_c_handle')

    call other_opts%create()
    call check(other_opts%processing_unit() == SPFFT_PU_AUTO, 'options created again')
  end subroutine

  subroutine test_allocator()
    type(spfft_options) :: opts
    type(allocation_count), target :: counts
    type(c_funptr) :: allocate_fn, deallocate_fn
    type(c_ptr) :: user_data
    logical :: has_value

    test_name = 'allocator'
    counts = allocation_count(0, 0)
    call opts%create()
    call opts%set_processing_unit(SPFFT_PU_HOST)
    call opts%set_allocator(count_alloc, count_dealloc, c_loc(counts))
    call opts%get_allocator(allocate_fn, deallocate_fn, user_data, has_value)
    call check(has_value, 'get_allocator')
    call check(c_associated(allocate_fn, c_funloc(count_alloc)), 'allocate_fn')
    call check(c_associated(deallocate_fn, c_funloc(count_dealloc)), 'deallocate_fn')
    call check(c_associated(user_data, c_loc(counts)), 'user_data')

    call run_transform(opts)
    call check(counts%num_allocated > 0, 'allocator is used')
    ! Also checks that the finalizer destroys the plan.
    call check(counts%num_allocated == counts%num_deallocated, 'all memory is deallocated')

    call opts%clear_allocator()
    call opts%get_allocator(allocate_fn, deallocate_fn, user_data, has_value)
    call check(.not. has_value .and. .not. c_associated(allocate_fn), 'clear_allocator')
  end subroutine

  subroutine run_transform(opts)
    type(spfft_options), intent(in) :: opts
    type(spfft_plan_c2c_double) :: plan
    integer(c_int32_t) :: indices(3, 1)
    complex(c_double) :: freq(1), space(8, 8, 8)

    indices = 0
    freq = 1
    call plan%create(1, 8, 8, 8, indices, opts)
    call plan%backward(freq, space)
    call check(maxval(abs(space - 1)) < 1e-12_c_double, 'transform with allocator')
  end subroutine

  subroutine stop_at_copy()
    type(spfft_options) :: opts, opts_copy

    call opts%create()
    opts_copy = opts
    print '(a)', 'not reached'
  end subroutine

  subroutine stop_at_error()
    type(spfft_plan_c2c_double) :: plan
    integer(c_int32_t) :: indices(1, 3)

    indices = 0
    call plan%create(1, 8, 8, 8, indices)
    print '(a)', 'not reached'
  end subroutine

end program
