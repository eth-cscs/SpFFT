! SPDX-License-Identifier: BSD-3-Clause

! GPU options and plan queries. Only available in builds with GPU support.
!
! Queries of optional values set has_value to false, and the value to zero, if there is no value.

module spfft_gpu
  use, intrinsic :: iso_c_binding
  use spfft_errors, only: spfft_check_status
  use spfft, only: spfft_options, spfft_plan_c2c_float, spfft_plan_c2c_double, &
                   spfft_plan_r2c_float, spfft_plan_r2c_double
  implicit none
  private

  public :: spfft_gpu_backend
  public :: spfft_gpu_options_set_device_id
  public :: spfft_gpu_options_clear_device_id
  public :: spfft_gpu_options_device_id
  public :: spfft_gpu_options_set_stream
  public :: spfft_gpu_options_clear_stream
  public :: spfft_gpu_options_stream
  public :: spfft_gpu_options_set_gpu_direct
  public :: spfft_gpu_options_clear_gpu_direct
  public :: spfft_gpu_options_gpu_direct
  public :: spfft_gpu_plan_device_id
  public :: spfft_gpu_plan_stream
  public :: spfft_gpu_plan_gpu_direct

  ! GPU backend of the library (SpfftGpuBackend).
  integer(c_int), parameter, public :: SPFFT_GPU_BACKEND_CUDA = 1
  integer(c_int), parameter, public :: SPFFT_GPU_BACKEND_ROCM = 2

  ! Enumerators and flags are passed as integer(c_int), which is the same kind as
  ! integer(c_int32_t).
  abstract interface
    function c_handle_func(handle) bind(C) result(err)
      import :: c_int, c_ptr
      type(c_ptr), value :: handle
      integer(c_int) :: err
    end function

    function c_set_int32_func(handle, val) bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), value :: handle
      integer(c_int32_t), value :: val
      integer(c_int) :: err
    end function

    function c_get_int32_func(handle, val, has_value) bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), value :: handle
      integer(c_int32_t), intent(inout) :: val
      integer(c_int), intent(inout) :: has_value
      integer(c_int) :: err
    end function

    function c_get_ptr_func(handle, val, has_value) bind(C) result(err)
      import :: c_int, c_ptr
      type(c_ptr), value :: handle
      type(c_ptr), intent(inout) :: val
      integer(c_int), intent(inout) :: has_value
      integer(c_int) :: err
    end function
  end interface

  interface
    ! GPU backend of the linked library: SPFFT_GPU_BACKEND_CUDA or SPFFT_GPU_BACKEND_ROCM.
    function spfft_gpu_backend() bind(C, name='spfft_gpu_backend') result(backend)
      import :: c_int
      integer(c_int) :: backend
    end function

    function c_options_set_stream(opts, stream) bind(C, name='spfft_gpu_options_set_stream') &
      result(err)
      import :: c_int, c_ptr
      type(c_ptr), value :: opts
      type(c_ptr), value :: stream
      integer(c_int) :: err
    end function
  end interface

  procedure(c_set_int32_func), bind(C, name='spfft_gpu_options_set_device_id') :: &
    c_options_set_device_id
  procedure(c_handle_func), bind(C, name='spfft_gpu_options_clear_device_id') :: &
    c_options_clear_device_id
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_options_device_id') :: c_options_device_id
  procedure(c_handle_func), bind(C, name='spfft_gpu_options_clear_stream') :: &
    c_options_clear_stream
  procedure(c_get_ptr_func), bind(C, name='spfft_gpu_options_stream') :: c_options_stream
  procedure(c_set_int32_func), bind(C, name='spfft_gpu_options_set_gpu_direct') :: &
    c_options_set_gpu_direct
  procedure(c_handle_func), bind(C, name='spfft_gpu_options_clear_gpu_direct') :: &
    c_options_clear_gpu_direct
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_options_gpu_direct') :: &
    c_options_gpu_direct

  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_c2c_float_device_id') :: &
    c_c2c_float_device_id
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_c2c_double_device_id') :: &
    c_c2c_double_device_id
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_r2c_float_device_id') :: &
    c_r2c_float_device_id
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_r2c_double_device_id') :: &
    c_r2c_double_device_id

  procedure(c_get_ptr_func), bind(C, name='spfft_gpu_plan_3d_sparse_c2c_float_stream') :: &
    c_c2c_float_stream
  procedure(c_get_ptr_func), bind(C, name='spfft_gpu_plan_3d_sparse_c2c_double_stream') :: &
    c_c2c_double_stream
  procedure(c_get_ptr_func), bind(C, name='spfft_gpu_plan_3d_sparse_r2c_float_stream') :: &
    c_r2c_float_stream
  procedure(c_get_ptr_func), bind(C, name='spfft_gpu_plan_3d_sparse_r2c_double_stream') :: &
    c_r2c_double_stream

  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_c2c_float_gpu_direct') :: &
    c_c2c_float_gpu_direct
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_c2c_double_gpu_direct') :: &
    c_c2c_double_gpu_direct
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_r2c_float_gpu_direct') :: &
    c_r2c_float_gpu_direct
  procedure(c_get_int32_func), bind(C, name='spfft_gpu_plan_3d_sparse_r2c_double_gpu_direct') :: &
    c_r2c_double_gpu_direct

  ! GPU device ordinal of a plan. No value for host plans.
  interface spfft_gpu_plan_device_id
    module procedure c2c_float_device_id
    module procedure c2c_double_device_id
    module procedure r2c_float_device_id
    module procedure r2c_double_device_id
  end interface

  ! GPU stream of a plan, c_null_ptr for the default stream. No value for host plans.
  interface spfft_gpu_plan_stream
    module procedure c2c_float_stream
    module procedure c2c_double_stream
    module procedure r2c_float_stream
    module procedure r2c_double_stream
  end interface

  ! Whether a distributed GPU plan uses GPU-aware MPI. No value for host and local plans.
  interface spfft_gpu_plan_gpu_direct
    module procedure c2c_float_gpu_direct
    module procedure c2c_double_gpu_direct
    module procedure r2c_float_gpu_direct
    module procedure r2c_double_gpu_direct
  end interface

contains

  ! ============================================================
  ! Helpers
  ! ============================================================

  subroutine get_int32(c_get, handle, name, val, has_value, ierr)
    procedure(c_get_int32_func) :: c_get
    type(c_ptr), intent(in) :: handle
    character(len=*), intent(in) :: name
    integer(c_int32_t), intent(out) :: val
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr
    integer(c_int) :: status, c_has_value

    val = 0
    c_has_value = 0
    status = c_get(handle, val, c_has_value)
    has_value = c_has_value /= 0
    call spfft_check_status(status, name, ierr)
  end subroutine

  subroutine get_logical(c_get, handle, name, val, has_value, ierr)
    procedure(c_get_int32_func) :: c_get
    type(c_ptr), intent(in) :: handle
    character(len=*), intent(in) :: name
    logical, intent(out) :: val
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: c_val

    call get_int32(c_get, handle, name, c_val, has_value, ierr)
    val = c_val /= 0
  end subroutine

  subroutine get_ptr(c_get, handle, name, val, has_value, ierr)
    procedure(c_get_ptr_func) :: c_get
    type(c_ptr), intent(in) :: handle
    character(len=*), intent(in) :: name
    type(c_ptr), intent(out) :: val
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr
    integer(c_int) :: status, c_has_value

    val = c_null_ptr
    c_has_value = 0
    status = c_get(handle, val, c_has_value)
    has_value = c_has_value /= 0
    call spfft_check_status(status, name, ierr)
  end subroutine

  ! ============================================================
  ! Options
  ! ============================================================

  ! Set the GPU device ordinal (>= 0). By default, a plan uses the device that is active when it is
  ! created.
  subroutine spfft_gpu_options_set_device_id(opts, device_id, ierr)
    type(spfft_options), intent(inout) :: opts
    integer(c_int32_t), intent(in) :: device_id
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_set_device_id(opts%c_handle(), device_id), &
                            'spfft_gpu_options_set_device_id', ierr)
  end subroutine

  subroutine spfft_gpu_options_clear_device_id(opts, ierr)
    type(spfft_options), intent(inout) :: opts
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_clear_device_id(opts%c_handle()), &
                            'spfft_gpu_options_clear_device_id', ierr)
  end subroutine

  subroutine spfft_gpu_options_device_id(opts, device_id, has_value, ierr)
    type(spfft_options), intent(in) :: opts
    integer(c_int32_t), intent(out) :: device_id
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_int32(c_options_device_id, opts%c_handle(), 'spfft_gpu_options_device_id', &
                   device_id, has_value, ierr)
  end subroutine

  ! Set the GPU stream (cudaStream_t or hipStream_t, c_null_ptr for the default stream). Transforms
  ! of device memory are then enqueued on the stream and may return before they complete. By
  ! default, the library manages its own stream and transforms are synchronous.
  !
  ! The stream must belong to the device of the plan and outlive all plans using it.
  subroutine spfft_gpu_options_set_stream(opts, stream, ierr)
    type(spfft_options), intent(inout) :: opts
    type(c_ptr), intent(in) :: stream
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_set_stream(opts%c_handle(), stream), &
                            'spfft_gpu_options_set_stream', ierr)
  end subroutine

  subroutine spfft_gpu_options_clear_stream(opts, ierr)
    type(spfft_options), intent(inout) :: opts
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_clear_stream(opts%c_handle()), &
                            'spfft_gpu_options_clear_stream', ierr)
  end subroutine

  subroutine spfft_gpu_options_stream(opts, stream, has_value, ierr)
    type(spfft_options), intent(in) :: opts
    type(c_ptr), intent(out) :: stream
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_ptr(c_options_stream, opts%c_handle(), 'spfft_gpu_options_stream', stream, &
                 has_value, ierr)
  end subroutine

  ! Enable or disable GPU-aware MPI for distributed GPU plans. Enabled by default, unless the
  ! library was built with SPFFT_GPU_DIRECT=OFF.
  subroutine spfft_gpu_options_set_gpu_direct(opts, enable, ierr)
    type(spfft_options), intent(inout) :: opts
    logical, intent(in) :: enable
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_options_set_gpu_direct(opts%c_handle(), merge(1_c_int32_t, 0_c_int32_t, enable)), &
      'spfft_gpu_options_set_gpu_direct', ierr)
  end subroutine

  subroutine spfft_gpu_options_clear_gpu_direct(opts, ierr)
    type(spfft_options), intent(inout) :: opts
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_clear_gpu_direct(opts%c_handle()), &
                            'spfft_gpu_options_clear_gpu_direct', ierr)
  end subroutine

  subroutine spfft_gpu_options_gpu_direct(opts, enable, has_value, ierr)
    type(spfft_options), intent(in) :: opts
    logical, intent(out) :: enable
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_logical(c_options_gpu_direct, opts%c_handle(), 'spfft_gpu_options_gpu_direct', &
                     enable, has_value, ierr)
  end subroutine

  ! ============================================================
  ! Plan queries
  ! ============================================================

  subroutine c2c_float_device_id(plan, device_id, has_value, ierr)
    type(spfft_plan_c2c_float), intent(in) :: plan
    integer(c_int32_t), intent(out) :: device_id
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_int32(c_c2c_float_device_id, plan%c_handle(), &
                   'spfft_gpu_plan_device_id', device_id, has_value, ierr)
  end subroutine

  subroutine c2c_double_device_id(plan, device_id, has_value, ierr)
    type(spfft_plan_c2c_double), intent(in) :: plan
    integer(c_int32_t), intent(out) :: device_id
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_int32(c_c2c_double_device_id, plan%c_handle(), &
                   'spfft_gpu_plan_device_id', device_id, has_value, ierr)
  end subroutine

  subroutine r2c_float_device_id(plan, device_id, has_value, ierr)
    type(spfft_plan_r2c_float), intent(in) :: plan
    integer(c_int32_t), intent(out) :: device_id
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_int32(c_r2c_float_device_id, plan%c_handle(), &
                   'spfft_gpu_plan_device_id', device_id, has_value, ierr)
  end subroutine

  subroutine r2c_double_device_id(plan, device_id, has_value, ierr)
    type(spfft_plan_r2c_double), intent(in) :: plan
    integer(c_int32_t), intent(out) :: device_id
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_int32(c_r2c_double_device_id, plan%c_handle(), &
                   'spfft_gpu_plan_device_id', device_id, has_value, ierr)
  end subroutine

  subroutine c2c_float_stream(plan, stream, has_value, ierr)
    type(spfft_plan_c2c_float), intent(in) :: plan
    type(c_ptr), intent(out) :: stream
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_ptr(c_c2c_float_stream, plan%c_handle(), &
                 'spfft_gpu_plan_stream', stream, has_value, ierr)
  end subroutine

  subroutine c2c_double_stream(plan, stream, has_value, ierr)
    type(spfft_plan_c2c_double), intent(in) :: plan
    type(c_ptr), intent(out) :: stream
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_ptr(c_c2c_double_stream, plan%c_handle(), &
                 'spfft_gpu_plan_stream', stream, has_value, ierr)
  end subroutine

  subroutine r2c_float_stream(plan, stream, has_value, ierr)
    type(spfft_plan_r2c_float), intent(in) :: plan
    type(c_ptr), intent(out) :: stream
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_ptr(c_r2c_float_stream, plan%c_handle(), &
                 'spfft_gpu_plan_stream', stream, has_value, ierr)
  end subroutine

  subroutine r2c_double_stream(plan, stream, has_value, ierr)
    type(spfft_plan_r2c_double), intent(in) :: plan
    type(c_ptr), intent(out) :: stream
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_ptr(c_r2c_double_stream, plan%c_handle(), &
                 'spfft_gpu_plan_stream', stream, has_value, ierr)
  end subroutine

  subroutine c2c_float_gpu_direct(plan, enable, has_value, ierr)
    type(spfft_plan_c2c_float), intent(in) :: plan
    logical, intent(out) :: enable
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_logical(c_c2c_float_gpu_direct, plan%c_handle(), &
                     'spfft_gpu_plan_gpu_direct', enable, has_value, ierr)
  end subroutine

  subroutine c2c_double_gpu_direct(plan, enable, has_value, ierr)
    type(spfft_plan_c2c_double), intent(in) :: plan
    logical, intent(out) :: enable
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_logical(c_c2c_double_gpu_direct, plan%c_handle(), &
                     'spfft_gpu_plan_gpu_direct', enable, has_value, ierr)
  end subroutine

  subroutine r2c_float_gpu_direct(plan, enable, has_value, ierr)
    type(spfft_plan_r2c_float), intent(in) :: plan
    logical, intent(out) :: enable
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_logical(c_r2c_float_gpu_direct, plan%c_handle(), &
                     'spfft_gpu_plan_gpu_direct', enable, has_value, ierr)
  end subroutine

  subroutine r2c_double_gpu_direct(plan, enable, has_value, ierr)
    type(spfft_plan_r2c_double), intent(in) :: plan
    logical, intent(out) :: enable
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_logical(c_r2c_double_gpu_direct, plan%c_handle(), &
                     'spfft_gpu_plan_gpu_direct', enable, has_value, ierr)
  end subroutine

end module
