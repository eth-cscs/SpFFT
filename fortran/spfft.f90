! SPDX-License-Identifier: BSD-3-Clause

! Fortran interface of SpFFT: a thin layer on top of the C API (<spfft/spfft.h>).
!
! The types spfft_plan_<c2c|r2c>_<float|double>, spfft_options and spfft_comm own the C handles
! and release them when they are finalized or by calling destroy(). They cannot be copied:
! assigning an object that holds a handle stops the program. To move a handle to another object, use
! call b%adopt_c_handle(a%release_c_handle()).
!
! Every procedure that can fail has an optional last argument ierr, which is set to an error code
! (SPFFT_SUCCESS if there was no error). Without ierr, an error is printed and stops the program.
!
! MPI communicators and GPU settings are in the modules spfft_mpi and spfft_gpu, which exist only in
! builds with these features.

module spfft
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: error_unit
  use spfft_errors
  implicit none
  private

  ! Error handling, from spfft_errors.
  public :: spfft_error_string
  public :: spfft_last_error_message
  public :: SPFFT_SUCCESS
  public :: SPFFT_GENERIC_ERROR
  public :: SPFFT_MEMORY_ALLOC_ERROR
  public :: SPFFT_UNKNOWN_ERROR
  public :: SPFFT_INTERNAL_ERROR
  public :: SPFFT_INPUT_ERROR
  public :: SPFFT_GPU_ERROR
  public :: SPFFT_GPU_FFT_ERROR
  public :: SPFFT_MPI_ERROR
  public :: SPFFT_NOT_IMPLEMENTED_ERROR

  public :: spfft_version
  public :: spfft_has_mpi
  public :: spfft_has_gpu
  public :: spfft_has_gpu_device
  public :: spfft_alloc_func
  public :: spfft_dealloc_func

  ! Scaling applied to the output of a transform (SpfftScalingType).
  integer(c_int), parameter, public :: SPFFT_NO_SCALING = 0
  integer(c_int), parameter, public :: SPFFT_FULL_SCALING = 1 ! 1 / (dim_x * dim_y * dim_z)

  ! Processing unit of a plan (SpfftProcessingUnit).
  integer(c_int), parameter, public :: SPFFT_PU_AUTO = 0 ! GPU if available, otherwise host
  integer(c_int), parameter, public :: SPFFT_PU_HOST = 1
  integer(c_int), parameter, public :: SPFFT_PU_GPU = 2

  ! Memory space requested from an allocator (SpfftMemoryType).
  integer(c_int), parameter, public :: SPFFT_MEM_HOST = 0
  integer(c_int), parameter, public :: SPFFT_MEM_PINNED = 1
  integer(c_int), parameter, public :: SPFFT_MEM_GPU = 2

  ! Semantic version of the library (SpfftVersion).
  type, bind(C), public :: spfft_version_type
    integer(c_int32_t) :: major
    integer(c_int32_t) :: minor
    integer(c_int32_t) :: patch
  end type

  type, bind(C) :: c_allocator
    type(c_funptr) :: allocate_fn
    type(c_funptr) :: deallocate_fn
    type(c_ptr) :: user_data
  end type

  ! ============================================================
  ! Allocator callbacks
  ! ============================================================

  abstract interface
    ! Allocate size > 0 bytes with the given alignment (a power of two) in the memory space
    ! memory_type (SPFFT_MEM_*). Returns c_null_ptr on failure. gpu_stream is the stream for
    ! stream-ordered allocations, or c_null_ptr if there is none (or it is the default stream).
    function spfft_alloc_func(size, alignment, memory_type, gpu_stream, user_data) bind(C) &
      result(ptr)
      import :: c_int, c_ptr, c_size_t
      integer(c_size_t), value :: size
      integer(c_size_t), value :: alignment
      integer(c_int), value :: memory_type
      type(c_ptr), value :: gpu_stream
      type(c_ptr), value :: user_data
      type(c_ptr) :: ptr
    end function

    ! Free memory from spfft_alloc_func. Work enqueued on gpu_stream may still use GPU and pinned
    ! memory, so it must not be freed on the host or reused on another stream before that work
    ! completes.
    subroutine spfft_dealloc_func(ptr, size, alignment, memory_type, gpu_stream, user_data) &
      bind(C)
      import :: c_int, c_ptr, c_size_t
      type(c_ptr), value :: ptr
      integer(c_size_t), value :: size
      integer(c_size_t), value :: alignment
      integer(c_int), value :: memory_type
      type(c_ptr), value :: gpu_stream
      type(c_ptr), value :: user_data
    end subroutine
  end interface

  ! ============================================================
  ! C API
  !
  ! All handles are pointers, so functions of different plan types share an interface. Enumerators
  ! are passed as integer(c_int), which is the same kind as integer(c_int32_t).
  ! ============================================================

  abstract interface
    function c_create_func(handle) bind(C) result(err)
      import :: c_int, c_ptr
      type(c_ptr), intent(out) :: handle
      integer(c_int) :: err
    end function

    ! Functions with a handle as the only argument, such as destroy.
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

    ! Outputs are intent(inout), as the C API leaves them unmodified on failure.
    function c_get_int32_func(handle, val) bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), value :: handle
      integer(c_int32_t), intent(inout) :: val
      integer(c_int) :: err
    end function

    function c_get_int64_func(handle, val) bind(C) result(err)
      import :: c_int, c_int64_t, c_ptr
      type(c_ptr), value :: handle
      integer(c_int64_t), intent(inout) :: val
      integer(c_int) :: err
    end function

    function c_plan_create_func(plan, dim_x, dim_y, dim_z, num_elements, indices, &
                                opts) bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), intent(out) :: plan
      integer(c_int32_t), value :: dim_x
      integer(c_int32_t), value :: dim_y
      integer(c_int32_t), value :: dim_z
      integer(c_int32_t), value :: num_elements
      integer(c_int32_t), intent(in) :: indices(*)
      type(c_ptr), value :: opts
      integer(c_int) :: err
    end function

    function c_plan_create_distributed_func(plan, comm, dim_x, dim_y, dim_z, &
                                            dim_z_local, num_local_elements, indices, opts) &
      bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), intent(out) :: plan
      type(c_ptr), value :: comm
      integer(c_int32_t), value :: dim_x
      integer(c_int32_t), value :: dim_y
      integer(c_int32_t), value :: dim_z
      integer(c_int32_t), value :: dim_z_local
      integer(c_int32_t), value :: num_local_elements
      integer(c_int32_t), intent(in) :: indices(*)
      type(c_ptr), value :: opts
      integer(c_int) :: err
    end function

    function c_plan_transform_func(plan, batch_size, input, output, scaling) bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), value :: plan
      integer(c_int32_t), value :: batch_size
      type(c_ptr), value :: input
      type(c_ptr), value :: output
      integer(c_int), value :: scaling
      integer(c_int) :: err
    end function

    function c_plan_multiply_func(plan, batch_size, input, multiplier, output, scaling) &
      bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), value :: plan
      integer(c_int32_t), value :: batch_size
      type(c_ptr), value :: input
      type(c_ptr), value :: multiplier
      type(c_ptr), value :: output
      integer(c_int), value :: scaling
      integer(c_int) :: err
    end function

    function c_plan_buffer_size_func(plan, batch_size, val) bind(C) result(err)
      import :: c_int, c_int32_t, c_ptr, c_size_t
      type(c_ptr), value :: plan
      integer(c_int32_t), value :: batch_size
      integer(c_size_t), intent(inout) :: val
      integer(c_int) :: err
    end function

    function c_plan_communicator_func(plan, comm, has_value) bind(C) result(err)
      import :: c_int, c_ptr
      type(c_ptr), value :: plan
      type(c_ptr), intent(inout) :: comm
      integer(c_int), intent(inout) :: has_value
      integer(c_int) :: err
    end function
  end interface

  interface
    ! Runtime version of the linked library.
    function spfft_version() bind(C, name='spfft_version') result(version)
      import :: spfft_version_type
      type(spfft_version_type) :: version
    end function

    function c_has_mpi() bind(C, name='spfft_has_mpi') result(val)
      import :: c_int
      integer(c_int) :: val
    end function

    function c_has_gpu() bind(C, name='spfft_has_gpu') result(val)
      import :: c_int
      integer(c_int) :: val
    end function

    function c_has_gpu_device() bind(C, name='spfft_has_gpu_device') result(val)
      import :: c_int
      integer(c_int) :: val
    end function

    function c_options_num_threads(opts, num_threads, has_value) &
      bind(C, name='spfft_options_num_threads') result(err)
      import :: c_int, c_int32_t, c_ptr
      type(c_ptr), value :: opts
      integer(c_int32_t), intent(inout) :: num_threads
      integer(c_int), intent(inout) :: has_value
      integer(c_int) :: err
    end function

    function c_options_set_allocator(opts, allocator) &
      bind(C, name='spfft_options_set_allocator') result(err)
      import :: c_int, c_ptr
      type(c_ptr), value :: opts
      type(c_ptr), value :: allocator
      integer(c_int) :: err
    end function

    function c_options_allocator(opts, allocator, has_value) &
      bind(C, name='spfft_options_allocator') result(err)
      import :: c_allocator, c_int, c_ptr
      type(c_ptr), value :: opts
      type(c_allocator), intent(inout) :: allocator
      integer(c_int), intent(inout) :: has_value
      integer(c_int) :: err
    end function
  end interface

  procedure(c_handle_func), bind(C, name='spfft_comm_destroy') :: c_comm_destroy
  procedure(c_get_int32_func), bind(C, name='spfft_comm_rank') :: c_comm_rank
  procedure(c_get_int32_func), bind(C, name='spfft_comm_size') :: c_comm_size

  procedure(c_create_func), bind(C, name='spfft_options_create') :: c_options_create
  procedure(c_handle_func), bind(C, name='spfft_options_destroy') :: c_options_destroy
  procedure(c_set_int32_func), bind(C, name='spfft_options_set_processing_unit') :: &
    c_options_set_processing_unit
  procedure(c_get_int32_func), bind(C, name='spfft_options_processing_unit') :: &
    c_options_processing_unit
  procedure(c_set_int32_func), bind(C, name='spfft_options_set_num_threads') :: &
    c_options_set_num_threads
  procedure(c_handle_func), bind(C, name='spfft_options_clear_num_threads') :: &
    c_options_clear_num_threads

  procedure(c_plan_create_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_create') :: c_c2c_float_create
  procedure(c_plan_create_distributed_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_create_distributed') :: c_c2c_float_create_distributed
  procedure(c_handle_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_destroy') :: c_c2c_float_destroy
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_backward') :: c_c2c_float_backward
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_forward') :: c_c2c_float_forward
  procedure(c_plan_multiply_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_backward_multiply_forward') :: c_c2c_float_backward_multiply_forward
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_dim_x') :: c_c2c_float_dim_x
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_dim_y') :: c_c2c_float_dim_y
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_dim_z') :: c_c2c_float_dim_z
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_dim_z_local') :: c_c2c_float_dim_z_local
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_local_z_offset') :: c_c2c_float_local_z_offset
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_num_local_elements') :: c_c2c_float_num_local_elements
  procedure(c_get_int64_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_num_global_elements') :: c_c2c_float_num_global_elements
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_dense_buffer_size') :: c_c2c_float_dense_buffer_size
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_sparse_buffer_size') :: c_c2c_float_sparse_buffer_size
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_processing_unit') :: c_c2c_float_processing_unit
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_num_threads') :: c_c2c_float_num_threads
  procedure(c_plan_communicator_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_float_communicator') :: c_c2c_float_communicator

  procedure(c_plan_create_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_create') :: c_c2c_double_create
  procedure(c_plan_create_distributed_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_create_distributed') :: c_c2c_double_create_distributed
  procedure(c_handle_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_destroy') :: c_c2c_double_destroy
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_backward') :: c_c2c_double_backward
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_forward') :: c_c2c_double_forward
  procedure(c_plan_multiply_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_backward_multiply_forward') :: c_c2c_double_backward_multiply_forward
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_dim_x') :: c_c2c_double_dim_x
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_dim_y') :: c_c2c_double_dim_y
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_dim_z') :: c_c2c_double_dim_z
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_dim_z_local') :: c_c2c_double_dim_z_local
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_local_z_offset') :: c_c2c_double_local_z_offset
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_num_local_elements') :: c_c2c_double_num_local_elements
  procedure(c_get_int64_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_num_global_elements') :: c_c2c_double_num_global_elements
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_dense_buffer_size') :: c_c2c_double_dense_buffer_size
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_sparse_buffer_size') :: c_c2c_double_sparse_buffer_size
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_processing_unit') :: c_c2c_double_processing_unit
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_num_threads') :: c_c2c_double_num_threads
  procedure(c_plan_communicator_func), &
    bind(C, name='spfft_plan_3d_sparse_c2c_double_communicator') :: c_c2c_double_communicator

  procedure(c_plan_create_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_create') :: c_r2c_float_create
  procedure(c_plan_create_distributed_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_create_distributed') :: c_r2c_float_create_distributed
  procedure(c_handle_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_destroy') :: c_r2c_float_destroy
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_backward') :: c_r2c_float_backward
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_forward') :: c_r2c_float_forward
  procedure(c_plan_multiply_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_backward_multiply_forward') :: c_r2c_float_backward_multiply_forward
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_dim_x') :: c_r2c_float_dim_x
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_dim_y') :: c_r2c_float_dim_y
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_dim_z') :: c_r2c_float_dim_z
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_dim_z_local') :: c_r2c_float_dim_z_local
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_local_z_offset') :: c_r2c_float_local_z_offset
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_num_local_elements') :: c_r2c_float_num_local_elements
  procedure(c_get_int64_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_num_global_elements') :: c_r2c_float_num_global_elements
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_dense_buffer_size') :: c_r2c_float_dense_buffer_size
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_sparse_buffer_size') :: c_r2c_float_sparse_buffer_size
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_processing_unit') :: c_r2c_float_processing_unit
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_num_threads') :: c_r2c_float_num_threads
  procedure(c_plan_communicator_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_float_communicator') :: c_r2c_float_communicator

  procedure(c_plan_create_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_create') :: c_r2c_double_create
  procedure(c_plan_create_distributed_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_create_distributed') :: c_r2c_double_create_distributed
  procedure(c_handle_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_destroy') :: c_r2c_double_destroy
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_backward') :: c_r2c_double_backward
  procedure(c_plan_transform_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_forward') :: c_r2c_double_forward
  procedure(c_plan_multiply_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_backward_multiply_forward') :: c_r2c_double_backward_multiply_forward
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_dim_x') :: c_r2c_double_dim_x
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_dim_y') :: c_r2c_double_dim_y
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_dim_z') :: c_r2c_double_dim_z
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_dim_z_local') :: c_r2c_double_dim_z_local
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_local_z_offset') :: c_r2c_double_local_z_offset
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_num_local_elements') :: c_r2c_double_num_local_elements
  procedure(c_get_int64_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_num_global_elements') :: c_r2c_double_num_global_elements
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_dense_buffer_size') :: c_r2c_double_dense_buffer_size
  procedure(c_plan_buffer_size_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_sparse_buffer_size') :: c_r2c_double_sparse_buffer_size
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_processing_unit') :: c_r2c_double_processing_unit
  procedure(c_get_int32_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_num_threads') :: c_r2c_double_num_threads
  procedure(c_plan_communicator_func), &
    bind(C, name='spfft_plan_3d_sparse_r2c_double_communicator') :: c_r2c_double_communicator

  ! ============================================================
  ! Communicator
  ! ============================================================

  ! Communicator of distributed plans, created with spfft_mpi_comm_create() from the module
  ! spfft_mpi. It may be destroyed after creating a plan with it. The MPI communicator is freed when
  ! the last object using it is destroyed, which must happen before MPI_Finalize.
  type, public :: spfft_comm
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    procedure :: destroy => comm_destroy
    procedure :: rank => comm_rank
    procedure :: size => comm_size
    ! C handle (SpfftComm), still owned by this object, or c_null_ptr.
    procedure :: c_handle => comm_c_handle
    ! Take ownership of a C handle, releasing the current one.
    procedure :: adopt_c_handle => comm_adopt_c_handle
    ! Return the C handle and give up its ownership.
    procedure :: release_c_handle => comm_release_c_handle
    procedure, private :: comm_assign
    generic :: assignment(=) => comm_assign
    final :: comm_finalize
  end type

  ! ============================================================
  ! Options
  ! ============================================================

  ! Options for creating plans. Call create() before changing any setting.
  type, public :: spfft_options
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    ! Create default options. Resets options that were created before.
    procedure :: create => options_create
    procedure :: destroy => options_destroy
    procedure :: set_processing_unit => options_set_processing_unit
    procedure :: processing_unit => options_processing_unit
    ! Number of CPU threads (>= 1) for host execution.
    procedure :: set_num_threads => options_set_num_threads
    procedure :: clear_num_threads => options_clear_num_threads
    procedure :: get_num_threads => options_get_num_threads
    ! Callbacks for scratch and internal allocations. They must be module or external procedures,
    ! and they and user_data must stay valid until all plans using them are destroyed.
    procedure :: set_allocator => options_set_allocator
    procedure :: clear_allocator => options_clear_allocator
    procedure :: get_allocator => options_get_allocator
    ! C handle (SpfftOptions), still owned by this object, or c_null_ptr.
    procedure :: c_handle => options_c_handle
    ! Take ownership of a C handle, releasing the current one.
    procedure :: adopt_c_handle => options_adopt_c_handle
    ! Return the C handle and give up its ownership.
    procedure :: release_c_handle => options_release_c_handle
    procedure, private :: options_assign
    generic :: assignment(=) => options_assign
    final :: options_finalize
  end type

  ! ============================================================
  ! Plans
  !
  ! The C2C and R2C plans transform between sparse complex frequencies and a dense complex (C2C) or
  ! real (R2C) grid. The arrays are contiguous and may have any rank, for example
  !
  !   integer(c_int32_t)   indices(3, num_local_elements)             (x, y, z) of each element
  !   complex(c_double)    sparse(num_local_elements, batch_size)
  !   complex(c_double)    dense(dim_x, dim_y, dim_z_local, batch_size)
  !   real(c_double)       multiplier(dim_x, dim_y, dim_z_local)
  !
  ! The indices are frequencies, not array subscripts: they start at 0 and may be negative.
  !
  ! backward computes the dense grid from the sparse frequencies (exponent sign +1), forward the
  ! reverse (exponent sign -1). Transforms are out-of-place: their arguments must not overlap. The
  ! *_ptr variants take the addresses of the buffers, e.g. of GPU memory.
  !
  ! See the C++ and C API documentation for the full description of plans.
  ! ============================================================

  type, public :: spfft_plan_c2c_float
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    ! Create a local or a distributed plan, releasing a plan that was created before.
    procedure :: create => c2c_float_create
    procedure :: create_distributed => c2c_float_create_distributed
    procedure :: destroy => c2c_float_destroy
    procedure :: backward => c2c_float_backward
    procedure :: backward_ptr => c2c_float_backward_ptr
    procedure :: forward => c2c_float_forward
    procedure :: forward_ptr => c2c_float_forward_ptr
    ! Unscaled backward transform, pointwise multiplication of each batch by a real field, and
    ! forward transform.
    procedure :: backward_multiply_forward => c2c_float_multiply
    procedure :: backward_multiply_forward_ptr => c2c_float_multiply_ptr
    procedure :: dim_x => c2c_float_dim_x
    procedure :: dim_y => c2c_float_dim_y
    procedure :: dim_z => c2c_float_dim_z
    procedure :: dim_z_local => c2c_float_dim_z_local
    ! Number of z-slices before the local ones: local slice k (from 1) is slice local_z_offset + k.
    procedure :: local_z_offset => c2c_float_local_z_offset
    procedure :: num_local_elements => c2c_float_num_local_elements
    procedure :: num_global_elements => c2c_float_num_global_elements
    ! Buffer sizes for a batch size, in complex elements.
    procedure :: dense_buffer_size => c2c_float_dense_buffer_size
    procedure :: sparse_buffer_size => c2c_float_sparse_buffer_size
    procedure :: processing_unit => c2c_float_processing_unit
    procedure :: num_threads => c2c_float_num_threads
    ! Communicator of a distributed plan (has_value is false for local plans).
    procedure :: get_communicator => c2c_float_get_communicator
    ! C handle, still owned by this object, or c_null_ptr.
    procedure :: c_handle => c2c_float_c_handle
    ! Take ownership of a C handle, releasing the current one.
    procedure :: adopt_c_handle => c2c_float_adopt_c_handle
    ! Return the C handle and give up its ownership.
    procedure :: release_c_handle => c2c_float_release_c_handle
    procedure, private :: c2c_float_assign
    generic :: assignment(=) => c2c_float_assign
    final :: c2c_float_finalize
  end type

  type, public :: spfft_plan_c2c_double
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    ! Create a local or a distributed plan, releasing a plan that was created before.
    procedure :: create => c2c_double_create
    procedure :: create_distributed => c2c_double_create_distributed
    procedure :: destroy => c2c_double_destroy
    procedure :: backward => c2c_double_backward
    procedure :: backward_ptr => c2c_double_backward_ptr
    procedure :: forward => c2c_double_forward
    procedure :: forward_ptr => c2c_double_forward_ptr
    ! Unscaled backward transform, pointwise multiplication of each batch by a real field, and
    ! forward transform.
    procedure :: backward_multiply_forward => c2c_double_multiply
    procedure :: backward_multiply_forward_ptr => c2c_double_multiply_ptr
    procedure :: dim_x => c2c_double_dim_x
    procedure :: dim_y => c2c_double_dim_y
    procedure :: dim_z => c2c_double_dim_z
    procedure :: dim_z_local => c2c_double_dim_z_local
    ! Number of z-slices before the local ones: local slice k (from 1) is slice local_z_offset + k.
    procedure :: local_z_offset => c2c_double_local_z_offset
    procedure :: num_local_elements => c2c_double_num_local_elements
    procedure :: num_global_elements => c2c_double_num_global_elements
    ! Buffer sizes for a batch size, in complex elements.
    procedure :: dense_buffer_size => c2c_double_dense_buffer_size
    procedure :: sparse_buffer_size => c2c_double_sparse_buffer_size
    procedure :: processing_unit => c2c_double_processing_unit
    procedure :: num_threads => c2c_double_num_threads
    ! Communicator of a distributed plan (has_value is false for local plans).
    procedure :: get_communicator => c2c_double_get_communicator
    ! C handle, still owned by this object, or c_null_ptr.
    procedure :: c_handle => c2c_double_c_handle
    ! Take ownership of a C handle, releasing the current one.
    procedure :: adopt_c_handle => c2c_double_adopt_c_handle
    ! Return the C handle and give up its ownership.
    procedure :: release_c_handle => c2c_double_release_c_handle
    procedure, private :: c2c_double_assign
    generic :: assignment(=) => c2c_double_assign
    final :: c2c_double_finalize
  end type

  type, public :: spfft_plan_r2c_float
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    ! Create a local or a distributed plan, releasing a plan that was created before.
    procedure :: create => r2c_float_create
    procedure :: create_distributed => r2c_float_create_distributed
    procedure :: destroy => r2c_float_destroy
    procedure :: backward => r2c_float_backward
    procedure :: backward_ptr => r2c_float_backward_ptr
    procedure :: forward => r2c_float_forward
    procedure :: forward_ptr => r2c_float_forward_ptr
    ! Unscaled backward transform, pointwise multiplication of each batch by a real field, and
    ! forward transform.
    procedure :: backward_multiply_forward => r2c_float_multiply
    procedure :: backward_multiply_forward_ptr => r2c_float_multiply_ptr
    procedure :: dim_x => r2c_float_dim_x
    procedure :: dim_y => r2c_float_dim_y
    procedure :: dim_z => r2c_float_dim_z
    procedure :: dim_z_local => r2c_float_dim_z_local
    ! Number of z-slices before the local ones: local slice k (from 1) is slice local_z_offset + k.
    procedure :: local_z_offset => r2c_float_local_z_offset
    procedure :: num_local_elements => r2c_float_num_local_elements
    procedure :: num_global_elements => r2c_float_num_global_elements
    ! Buffer sizes for a batch size, in real (dense) and complex (sparse) elements.
    procedure :: dense_buffer_size => r2c_float_dense_buffer_size
    procedure :: sparse_buffer_size => r2c_float_sparse_buffer_size
    procedure :: processing_unit => r2c_float_processing_unit
    procedure :: num_threads => r2c_float_num_threads
    ! Communicator of a distributed plan (has_value is false for local plans).
    procedure :: get_communicator => r2c_float_get_communicator
    ! C handle, still owned by this object, or c_null_ptr.
    procedure :: c_handle => r2c_float_c_handle
    ! Take ownership of a C handle, releasing the current one.
    procedure :: adopt_c_handle => r2c_float_adopt_c_handle
    ! Return the C handle and give up its ownership.
    procedure :: release_c_handle => r2c_float_release_c_handle
    procedure, private :: r2c_float_assign
    generic :: assignment(=) => r2c_float_assign
    final :: r2c_float_finalize
  end type

  type, public :: spfft_plan_r2c_double
    private
    type(c_ptr) :: handle = c_null_ptr
  contains
    ! Create a local or a distributed plan, releasing a plan that was created before.
    procedure :: create => r2c_double_create
    procedure :: create_distributed => r2c_double_create_distributed
    procedure :: destroy => r2c_double_destroy
    procedure :: backward => r2c_double_backward
    procedure :: backward_ptr => r2c_double_backward_ptr
    procedure :: forward => r2c_double_forward
    procedure :: forward_ptr => r2c_double_forward_ptr
    ! Unscaled backward transform, pointwise multiplication of each batch by a real field, and
    ! forward transform.
    procedure :: backward_multiply_forward => r2c_double_multiply
    procedure :: backward_multiply_forward_ptr => r2c_double_multiply_ptr
    procedure :: dim_x => r2c_double_dim_x
    procedure :: dim_y => r2c_double_dim_y
    procedure :: dim_z => r2c_double_dim_z
    procedure :: dim_z_local => r2c_double_dim_z_local
    ! Number of z-slices before the local ones: local slice k (from 1) is slice local_z_offset + k.
    procedure :: local_z_offset => r2c_double_local_z_offset
    procedure :: num_local_elements => r2c_double_num_local_elements
    procedure :: num_global_elements => r2c_double_num_global_elements
    ! Buffer sizes for a batch size, in real (dense) and complex (sparse) elements.
    procedure :: dense_buffer_size => r2c_double_dense_buffer_size
    procedure :: sparse_buffer_size => r2c_double_sparse_buffer_size
    procedure :: processing_unit => r2c_double_processing_unit
    procedure :: num_threads => r2c_double_num_threads
    ! Communicator of a distributed plan (has_value is false for local plans).
    procedure :: get_communicator => r2c_double_get_communicator
    ! C handle, still owned by this object, or c_null_ptr.
    procedure :: c_handle => r2c_double_c_handle
    ! Take ownership of a C handle, releasing the current one.
    procedure :: adopt_c_handle => r2c_double_adopt_c_handle
    ! Return the C handle and give up its ownership.
    procedure :: release_c_handle => r2c_double_release_c_handle
    procedure, private :: r2c_double_assign
    generic :: assignment(=) => r2c_double_assign
    final :: r2c_double_finalize
  end type

contains

  ! ============================================================
  ! Capabilities
  ! ============================================================

  ! Whether the library was built with MPI support.
  function spfft_has_mpi() result(val)
    logical :: val

    val = c_has_mpi() /= 0
  end function

  ! Whether the library was built with GPU support.
  function spfft_has_gpu() result(val)
    logical :: val

    val = c_has_gpu() /= 0
  end function

  ! Whether the library was built with GPU support and a GPU is available at runtime.
  function spfft_has_gpu_device() result(val)
    logical :: val

    val = c_has_gpu_device() /= 0
  end function

  ! ============================================================
  ! Helpers
  ! ============================================================

  ! Destroy a handle and set it to c_null_ptr. Without a handle, no C function is called, so the
  ! last error message is kept.
  function destroy_handle(c_destroy, handle) result(status)
    procedure(c_handle_func) :: c_destroy
    type(c_ptr), intent(inout) :: handle
    integer(c_int) :: status

    status = SPFFT_SUCCESS
    if (c_associated(handle)) status = c_destroy(handle)
    handle = c_null_ptr
  end function

  ! Only objects without a handle can be assigned: a copied handle would be destroyed twice.
  subroutine check_assignment(rhs_handle, type_name)
    type(c_ptr), intent(in) :: rhs_handle
    character(len=*), intent(in) :: type_name

    if (c_associated(rhs_handle)) then
      write (error_unit, '(a)') type_name//' cannot be copied'
      error stop 1
    end if
  end subroutine

  ! Number of index triplets, or -1 if indices is not a (3, n) array with n in the range of
  ! integer(c_int32_t). The C API rejects a negative number. In a distributed plan it does so on all
  ! ranks, which an error raised here could not.
  function count_elements(indices) result(num_elements)
    integer(c_int32_t), intent(in) :: indices(:, :)
    integer(c_int32_t) :: num_elements

    num_elements = -1
    if (size(indices, 1) /= 3) return
    if (size(indices, 2, c_int64_t) > huge(num_elements)) return
    num_elements = size(indices, 2, c_int32_t)
  end function

  function options_or_null(opts) result(handle)
    type(spfft_options), intent(in), optional :: opts
    type(c_ptr) :: handle

    handle = c_null_ptr
    if (present(opts)) handle = opts%handle
  end function

  function scaling_or_default(scaling) result(val)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int) :: val

    val = SPFFT_NO_SCALING
    if (present(scaling)) val = scaling
  end function

  subroutine create_plan(c_create, c_destroy, handle, name, dim_x, dim_y, dim_z, &
                         indices, opts, ierr)
    procedure(c_plan_create_func) :: c_create
    procedure(c_handle_func) :: c_destroy
    type(c_ptr), intent(inout) :: handle
    character(len=*), intent(in) :: name
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr
    integer(c_int) :: status

    status = destroy_handle(c_destroy, handle)
    if (status == SPFFT_SUCCESS) then
      status = c_create(handle, dim_x, dim_y, dim_z, count_elements(indices), &
                        indices, options_or_null(opts))
    end if
    call spfft_check_status(status, create_name(name, indices), ierr)
  end subroutine

  subroutine create_distributed_plan(c_create, c_destroy, handle, name, comm, dim_x, &
                                     dim_y, dim_z, dim_z_local, indices, opts, ierr)
    procedure(c_plan_create_distributed_func) :: c_create
    procedure(c_handle_func) :: c_destroy
    type(c_ptr), intent(inout) :: handle
    character(len=*), intent(in) :: name
    type(spfft_comm), intent(in) :: comm
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z, dim_z_local
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr
    integer(c_int) :: status

    status = destroy_handle(c_destroy, handle)
    if (status == SPFFT_SUCCESS) then
      status = c_create(handle, comm%handle, dim_x, dim_y, dim_z, dim_z_local, &
                        count_elements(indices), indices, options_or_null(opts))
    end if
    call spfft_check_status(status, create_name(name, indices), ierr)
  end subroutine

  ! Name for the error message, with a hint if the shape of indices is the likely cause.
  function create_name(name, indices) result(str)
    character(len=*), intent(in) :: name
    integer(c_int32_t), intent(in) :: indices(:, :)
    character(len=:), allocatable :: str

    str = name
    if (count_elements(indices) < 0) str = name//' (indices must have the shape (3, n))'
  end function

  subroutine get_plan_communicator(c_communicator, handle, name, comm, has_value, ierr)
    procedure(c_plan_communicator_func) :: c_communicator
    type(c_ptr), intent(in) :: handle
    character(len=*), intent(in) :: name
    type(spfft_comm), intent(inout) :: comm
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr
    type(c_ptr) :: comm_handle
    integer(c_int) :: status, c_has_value

    call comm%destroy()
    comm_handle = c_null_ptr
    c_has_value = 0
    status = c_communicator(handle, comm_handle, c_has_value)
    comm%handle = comm_handle
    has_value = c_has_value /= 0
    call spfft_check_status(status, name, ierr)
  end subroutine

  ! ============================================================
  ! Communicator
  ! ============================================================

  subroutine comm_destroy(self, ierr)
    class(spfft_comm), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(destroy_handle(c_comm_destroy, self%handle), &
                            'spfft_comm%destroy', ierr)
  end subroutine

  impure elemental subroutine comm_finalize(self)
    type(spfft_comm), intent(inout) :: self
    integer(c_int) :: status

    status = destroy_handle(c_comm_destroy, self%handle)
  end subroutine

  impure elemental subroutine comm_assign(lhs, rhs)
    class(spfft_comm), intent(inout) :: lhs
    class(spfft_comm), intent(in) :: rhs

    call check_assignment(rhs%handle, 'spfft_comm')
    call lhs%destroy()
  end subroutine

  function comm_c_handle(self) result(handle)
    class(spfft_comm), intent(in) :: self
    type(c_ptr) :: handle

    handle = self%handle
  end function

  subroutine comm_adopt_c_handle(self, handle)
    class(spfft_comm), intent(inout) :: self
    type(c_ptr), intent(in) :: handle

    call self%destroy()
    self%handle = handle
  end subroutine

  function comm_release_c_handle(self) result(handle)
    class(spfft_comm), intent(inout) :: self
    type(c_ptr) :: handle

    handle = self%handle
    self%handle = c_null_ptr
  end function

  function comm_rank(self, ierr) result(val)
    class(spfft_comm), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_comm_rank(self%handle, val), &
                            'spfft_comm%rank', ierr)
  end function

  function comm_size(self, ierr) result(val)
    class(spfft_comm), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_comm_size(self%handle, val), &
                            'spfft_comm%size', ierr)
  end function

  ! ============================================================
  ! Options
  ! ============================================================

  subroutine options_create(self, ierr)
    class(spfft_options), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int) :: status

    status = destroy_handle(c_options_destroy, self%handle)
    if (status == SPFFT_SUCCESS) status = c_options_create(self%handle)
    call spfft_check_status(status, 'spfft_options%create', ierr)
  end subroutine

  subroutine options_destroy(self, ierr)
    class(spfft_options), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(destroy_handle(c_options_destroy, self%handle), &
                            'spfft_options%destroy', ierr)
  end subroutine

  impure elemental subroutine options_finalize(self)
    type(spfft_options), intent(inout) :: self
    integer(c_int) :: status

    status = destroy_handle(c_options_destroy, self%handle)
  end subroutine

  impure elemental subroutine options_assign(lhs, rhs)
    class(spfft_options), intent(inout) :: lhs
    class(spfft_options), intent(in) :: rhs

    call check_assignment(rhs%handle, 'spfft_options')
    call lhs%destroy()
  end subroutine

  function options_c_handle(self) result(handle)
    class(spfft_options), intent(in) :: self
    type(c_ptr) :: handle

    handle = self%handle
  end function

  subroutine options_adopt_c_handle(self, handle)
    class(spfft_options), intent(inout) :: self
    type(c_ptr), intent(in) :: handle

    call self%destroy()
    self%handle = handle
  end subroutine

  function options_release_c_handle(self) result(handle)
    class(spfft_options), intent(inout) :: self
    type(c_ptr) :: handle

    handle = self%handle
    self%handle = c_null_ptr
  end function

  subroutine options_set_processing_unit(self, processing_unit, ierr)
    class(spfft_options), intent(inout) :: self
    integer(c_int), intent(in) :: processing_unit
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_set_processing_unit(self%handle, processing_unit), &
                            'spfft_options%set_processing_unit', ierr)
  end subroutine

  function options_processing_unit(self, ierr) result(val)
    class(spfft_options), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_options_processing_unit(self%handle, val), &
                            'spfft_options%processing_unit', ierr)
  end function

  subroutine options_set_num_threads(self, num_threads, ierr)
    class(spfft_options), intent(inout) :: self
    integer(c_int32_t), intent(in) :: num_threads
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_set_num_threads(self%handle, num_threads), &
                            'spfft_options%set_num_threads', ierr)
  end subroutine

  subroutine options_clear_num_threads(self, ierr)
    class(spfft_options), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_clear_num_threads(self%handle), &
                            'spfft_options%clear_num_threads', ierr)
  end subroutine

  ! num_threads is 0 if it is not set (has_value is false).
  subroutine options_get_num_threads(self, num_threads, has_value, ierr)
    class(spfft_options), intent(in) :: self
    integer(c_int32_t), intent(out) :: num_threads
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr
    integer(c_int) :: status, c_has_value

    num_threads = 0
    c_has_value = 0
    status = c_options_num_threads(self%handle, num_threads, c_has_value)
    has_value = c_has_value /= 0
    call spfft_check_status(status, 'spfft_options%get_num_threads', ierr)
  end subroutine

  subroutine options_set_allocator(self, allocate_fn, deallocate_fn, user_data, ierr)
    class(spfft_options), intent(inout) :: self
    procedure(spfft_alloc_func) :: allocate_fn
    procedure(spfft_dealloc_func) :: deallocate_fn
    type(c_ptr), intent(in), optional :: user_data
    integer(c_int), intent(out), optional :: ierr
    type(c_allocator), target :: allocator

    allocator%allocate_fn = c_funloc(allocate_fn)
    allocator%deallocate_fn = c_funloc(deallocate_fn)
    allocator%user_data = c_null_ptr
    if (present(user_data)) allocator%user_data = user_data
    ! The C API copies the descriptor.
    call spfft_check_status(c_options_set_allocator(self%handle, c_loc(allocator)), &
                            'spfft_options%set_allocator', ierr)
  end subroutine

  subroutine options_clear_allocator(self, ierr)
    class(spfft_options), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(c_options_set_allocator(self%handle, c_null_ptr), &
                            'spfft_options%clear_allocator', ierr)
  end subroutine

  ! The outputs are null if no allocator is set (has_value is false).
  subroutine options_get_allocator(self, allocate_fn, deallocate_fn, user_data, has_value, ierr)
    class(spfft_options), intent(in) :: self
    type(c_funptr), intent(out) :: allocate_fn
    type(c_funptr), intent(out) :: deallocate_fn
    type(c_ptr), intent(out) :: user_data
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr
    type(c_allocator) :: allocator
    integer(c_int) :: status, c_has_value

    allocator = c_allocator(c_null_funptr, c_null_funptr, c_null_ptr)
    c_has_value = 0
    status = c_options_allocator(self%handle, allocator, c_has_value)
    allocate_fn = allocator%allocate_fn
    deallocate_fn = allocator%deallocate_fn
    user_data = allocator%user_data
    has_value = c_has_value /= 0
    call spfft_check_status(status, 'spfft_options%get_allocator', ierr)
  end subroutine

  ! ============================================================
  ! Plan C2C float
  ! ============================================================

  subroutine c2c_float_create(self, dim_x, dim_y, dim_z, indices, opts, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_plan(c_c2c_float_create, c_c2c_float_destroy, self%handle, &
                     'spfft_plan_c2c_float%create', dim_x, dim_y, dim_z, &
                     indices, opts, ierr)
  end subroutine

  ! Collective over comm. dim_z_local is the number of z-slices on this rank.
  subroutine c2c_float_create_distributed(self, comm, dim_x, dim_y, dim_z, &
                                          dim_z_local, indices, opts, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    type(spfft_comm), intent(in) :: comm
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z, dim_z_local
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_distributed_plan(c_c2c_float_create_distributed, c_c2c_float_destroy, &
                                 self%handle, 'spfft_plan_c2c_float%create_distributed', comm, &
                                 dim_x, dim_y, dim_z, dim_z_local, indices, opts, ierr)
  end subroutine

  subroutine c2c_float_destroy(self, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(destroy_handle(c_c2c_float_destroy, self%handle), &
                            'spfft_plan_c2c_float%destroy', ierr)
  end subroutine

  impure elemental subroutine c2c_float_finalize(self)
    type(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int) :: status

    status = destroy_handle(c_c2c_float_destroy, self%handle)
  end subroutine

  impure elemental subroutine c2c_float_assign(lhs, rhs)
    class(spfft_plan_c2c_float), intent(inout) :: lhs
    class(spfft_plan_c2c_float), intent(in) :: rhs

    call check_assignment(rhs%handle, 'spfft_plan_c2c_float')
    call lhs%destroy()
  end subroutine

  function c2c_float_c_handle(self) result(handle)
    class(spfft_plan_c2c_float), intent(in) :: self
    type(c_ptr) :: handle

    handle = self%handle
  end function

  subroutine c2c_float_adopt_c_handle(self, handle)
    class(spfft_plan_c2c_float), intent(inout) :: self
    type(c_ptr), intent(in) :: handle

    call self%destroy()
    self%handle = handle
  end subroutine

  function c2c_float_release_c_handle(self) result(handle)
    class(spfft_plan_c2c_float), intent(inout) :: self
    type(c_ptr) :: handle

    handle = self%handle
    self%handle = c_null_ptr
  end function

  subroutine c2c_float_backward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_float), intent(in), target :: input(*)
    complex(c_float), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine c2c_float_backward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_c2c_float_backward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_c2c_float%backward', ierr)
  end subroutine

  subroutine c2c_float_forward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_float), intent(in), target :: input(*)
    complex(c_float), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%forward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine c2c_float_forward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_c2c_float_forward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_c2c_float%forward', ierr)
  end subroutine

  subroutine c2c_float_multiply(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_float), intent(in), target :: input(*)
    real(c_float), intent(in), target :: multiplier(*)
    complex(c_float), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_multiply_forward_ptr(batch_size, c_loc(input), c_loc(multiplier), &
                                            c_loc(output), scaling, ierr)
  end subroutine

  subroutine c2c_float_multiply_ptr(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_c2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: multiplier
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_c2c_float_backward_multiply_forward(self%handle, batch_size, input, multiplier, output, &
                                           scaling_or_default(scaling)), &
      'spfft_plan_c2c_float%backward_multiply_forward', ierr)
  end subroutine

  function c2c_float_dim_x(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_dim_x(self%handle, val), &
                            'spfft_plan_c2c_float%dim_x', ierr)
  end function

  function c2c_float_dim_y(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_dim_y(self%handle, val), &
                            'spfft_plan_c2c_float%dim_y', ierr)
  end function

  function c2c_float_dim_z(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_dim_z(self%handle, val), &
                            'spfft_plan_c2c_float%dim_z', ierr)
  end function

  function c2c_float_dim_z_local(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_dim_z_local(self%handle, val), &
                            'spfft_plan_c2c_float%dim_z_local', ierr)
  end function

  function c2c_float_local_z_offset(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_local_z_offset(self%handle, val), &
                            'spfft_plan_c2c_float%local_z_offset', ierr)
  end function

  function c2c_float_num_local_elements(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_num_local_elements(self%handle, val), &
                            'spfft_plan_c2c_float%num_local_elements', ierr)
  end function

  function c2c_float_num_global_elements(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int64_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_num_global_elements(self%handle, val), &
                            'spfft_plan_c2c_float%num_global_elements', ierr)
  end function

  function c2c_float_dense_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_dense_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_c2c_float%dense_buffer_size', ierr)
  end function

  function c2c_float_sparse_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_sparse_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_c2c_float%sparse_buffer_size', ierr)
  end function

  function c2c_float_processing_unit(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_processing_unit(self%handle, val), &
                            'spfft_plan_c2c_float%processing_unit', ierr)
  end function

  function c2c_float_num_threads(self, ierr) result(val)
    class(spfft_plan_c2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_float_num_threads(self%handle, val), &
                            'spfft_plan_c2c_float%num_threads', ierr)
  end function

  subroutine c2c_float_get_communicator(self, comm, has_value, ierr)
    class(spfft_plan_c2c_float), intent(in) :: self
    type(spfft_comm), intent(inout) :: comm
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_plan_communicator(c_c2c_float_communicator, self%handle, &
                               'spfft_plan_c2c_float%get_communicator', comm, has_value, ierr)
  end subroutine

  ! ============================================================
  ! Plan C2C double
  ! ============================================================

  subroutine c2c_double_create(self, dim_x, dim_y, dim_z, indices, opts, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_plan(c_c2c_double_create, c_c2c_double_destroy, self%handle, &
                     'spfft_plan_c2c_double%create', dim_x, dim_y, dim_z, &
                     indices, opts, ierr)
  end subroutine

  ! Collective over comm. dim_z_local is the number of z-slices on this rank.
  subroutine c2c_double_create_distributed(self, comm, dim_x, dim_y, dim_z, &
                                           dim_z_local, indices, opts, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    type(spfft_comm), intent(in) :: comm
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z, dim_z_local
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_distributed_plan(c_c2c_double_create_distributed, c_c2c_double_destroy, &
                                 self%handle, 'spfft_plan_c2c_double%create_distributed', comm, &
                                 dim_x, dim_y, dim_z, dim_z_local, indices, opts, ierr)
  end subroutine

  subroutine c2c_double_destroy(self, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(destroy_handle(c_c2c_double_destroy, self%handle), &
                            'spfft_plan_c2c_double%destroy', ierr)
  end subroutine

  impure elemental subroutine c2c_double_finalize(self)
    type(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int) :: status

    status = destroy_handle(c_c2c_double_destroy, self%handle)
  end subroutine

  impure elemental subroutine c2c_double_assign(lhs, rhs)
    class(spfft_plan_c2c_double), intent(inout) :: lhs
    class(spfft_plan_c2c_double), intent(in) :: rhs

    call check_assignment(rhs%handle, 'spfft_plan_c2c_double')
    call lhs%destroy()
  end subroutine

  function c2c_double_c_handle(self) result(handle)
    class(spfft_plan_c2c_double), intent(in) :: self
    type(c_ptr) :: handle

    handle = self%handle
  end function

  subroutine c2c_double_adopt_c_handle(self, handle)
    class(spfft_plan_c2c_double), intent(inout) :: self
    type(c_ptr), intent(in) :: handle

    call self%destroy()
    self%handle = handle
  end subroutine

  function c2c_double_release_c_handle(self) result(handle)
    class(spfft_plan_c2c_double), intent(inout) :: self
    type(c_ptr) :: handle

    handle = self%handle
    self%handle = c_null_ptr
  end function

  subroutine c2c_double_backward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_double), intent(in), target :: input(*)
    complex(c_double), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine c2c_double_backward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_c2c_double_backward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_c2c_double%backward', ierr)
  end subroutine

  subroutine c2c_double_forward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_double), intent(in), target :: input(*)
    complex(c_double), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%forward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine c2c_double_forward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_c2c_double_forward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_c2c_double%forward', ierr)
  end subroutine

  subroutine c2c_double_multiply(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_double), intent(in), target :: input(*)
    real(c_double), intent(in), target :: multiplier(*)
    complex(c_double), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_multiply_forward_ptr(batch_size, c_loc(input), c_loc(multiplier), &
                                            c_loc(output), scaling, ierr)
  end subroutine

  subroutine c2c_double_multiply_ptr(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_c2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: multiplier
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_c2c_double_backward_multiply_forward(self%handle, batch_size, input, multiplier, output, &
                                            scaling_or_default(scaling)), &
      'spfft_plan_c2c_double%backward_multiply_forward', ierr)
  end subroutine

  function c2c_double_dim_x(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_dim_x(self%handle, val), &
                            'spfft_plan_c2c_double%dim_x', ierr)
  end function

  function c2c_double_dim_y(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_dim_y(self%handle, val), &
                            'spfft_plan_c2c_double%dim_y', ierr)
  end function

  function c2c_double_dim_z(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_dim_z(self%handle, val), &
                            'spfft_plan_c2c_double%dim_z', ierr)
  end function

  function c2c_double_dim_z_local(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_dim_z_local(self%handle, val), &
                            'spfft_plan_c2c_double%dim_z_local', ierr)
  end function

  function c2c_double_local_z_offset(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_local_z_offset(self%handle, val), &
                            'spfft_plan_c2c_double%local_z_offset', ierr)
  end function

  function c2c_double_num_local_elements(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_num_local_elements(self%handle, val), &
                            'spfft_plan_c2c_double%num_local_elements', ierr)
  end function

  function c2c_double_num_global_elements(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int64_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_num_global_elements(self%handle, val), &
                            'spfft_plan_c2c_double%num_global_elements', ierr)
  end function

  function c2c_double_dense_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_dense_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_c2c_double%dense_buffer_size', ierr)
  end function

  function c2c_double_sparse_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_sparse_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_c2c_double%sparse_buffer_size', ierr)
  end function

  function c2c_double_processing_unit(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_processing_unit(self%handle, val), &
                            'spfft_plan_c2c_double%processing_unit', ierr)
  end function

  function c2c_double_num_threads(self, ierr) result(val)
    class(spfft_plan_c2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_c2c_double_num_threads(self%handle, val), &
                            'spfft_plan_c2c_double%num_threads', ierr)
  end function

  subroutine c2c_double_get_communicator(self, comm, has_value, ierr)
    class(spfft_plan_c2c_double), intent(in) :: self
    type(spfft_comm), intent(inout) :: comm
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_plan_communicator(c_c2c_double_communicator, self%handle, &
                               'spfft_plan_c2c_double%get_communicator', comm, has_value, ierr)
  end subroutine

  ! ============================================================
  ! Plan R2C float
  ! ============================================================

  subroutine r2c_float_create(self, dim_x, dim_y, dim_z, indices, opts, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_plan(c_r2c_float_create, c_r2c_float_destroy, self%handle, &
                     'spfft_plan_r2c_float%create', dim_x, dim_y, dim_z, &
                     indices, opts, ierr)
  end subroutine

  ! Collective over comm. dim_z_local is the number of z-slices on this rank.
  subroutine r2c_float_create_distributed(self, comm, dim_x, dim_y, dim_z, &
                                          dim_z_local, indices, opts, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    type(spfft_comm), intent(in) :: comm
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z, dim_z_local
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_distributed_plan(c_r2c_float_create_distributed, c_r2c_float_destroy, &
                                 self%handle, 'spfft_plan_r2c_float%create_distributed', comm, &
                                 dim_x, dim_y, dim_z, dim_z_local, indices, opts, ierr)
  end subroutine

  subroutine r2c_float_destroy(self, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(destroy_handle(c_r2c_float_destroy, self%handle), &
                            'spfft_plan_r2c_float%destroy', ierr)
  end subroutine

  impure elemental subroutine r2c_float_finalize(self)
    type(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int) :: status

    status = destroy_handle(c_r2c_float_destroy, self%handle)
  end subroutine

  impure elemental subroutine r2c_float_assign(lhs, rhs)
    class(spfft_plan_r2c_float), intent(inout) :: lhs
    class(spfft_plan_r2c_float), intent(in) :: rhs

    call check_assignment(rhs%handle, 'spfft_plan_r2c_float')
    call lhs%destroy()
  end subroutine

  function r2c_float_c_handle(self) result(handle)
    class(spfft_plan_r2c_float), intent(in) :: self
    type(c_ptr) :: handle

    handle = self%handle
  end function

  subroutine r2c_float_adopt_c_handle(self, handle)
    class(spfft_plan_r2c_float), intent(inout) :: self
    type(c_ptr), intent(in) :: handle

    call self%destroy()
    self%handle = handle
  end subroutine

  function r2c_float_release_c_handle(self) result(handle)
    class(spfft_plan_r2c_float), intent(inout) :: self
    type(c_ptr) :: handle

    handle = self%handle
    self%handle = c_null_ptr
  end function

  subroutine r2c_float_backward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_float), intent(in), target :: input(*)
    real(c_float), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine r2c_float_backward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_r2c_float_backward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_r2c_float%backward', ierr)
  end subroutine

  subroutine r2c_float_forward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    real(c_float), intent(in), target :: input(*)
    complex(c_float), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%forward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine r2c_float_forward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_r2c_float_forward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_r2c_float%forward', ierr)
  end subroutine

  subroutine r2c_float_multiply(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_float), intent(in), target :: input(*)
    real(c_float), intent(in), target :: multiplier(*)
    complex(c_float), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_multiply_forward_ptr(batch_size, c_loc(input), c_loc(multiplier), &
                                            c_loc(output), scaling, ierr)
  end subroutine

  subroutine r2c_float_multiply_ptr(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_r2c_float), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: multiplier
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_r2c_float_backward_multiply_forward(self%handle, batch_size, input, multiplier, output, &
                                           scaling_or_default(scaling)), &
      'spfft_plan_r2c_float%backward_multiply_forward', ierr)
  end subroutine

  function r2c_float_dim_x(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_dim_x(self%handle, val), &
                            'spfft_plan_r2c_float%dim_x', ierr)
  end function

  function r2c_float_dim_y(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_dim_y(self%handle, val), &
                            'spfft_plan_r2c_float%dim_y', ierr)
  end function

  function r2c_float_dim_z(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_dim_z(self%handle, val), &
                            'spfft_plan_r2c_float%dim_z', ierr)
  end function

  function r2c_float_dim_z_local(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_dim_z_local(self%handle, val), &
                            'spfft_plan_r2c_float%dim_z_local', ierr)
  end function

  function r2c_float_local_z_offset(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_local_z_offset(self%handle, val), &
                            'spfft_plan_r2c_float%local_z_offset', ierr)
  end function

  function r2c_float_num_local_elements(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_num_local_elements(self%handle, val), &
                            'spfft_plan_r2c_float%num_local_elements', ierr)
  end function

  function r2c_float_num_global_elements(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int64_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_num_global_elements(self%handle, val), &
                            'spfft_plan_r2c_float%num_global_elements', ierr)
  end function

  function r2c_float_dense_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_dense_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_r2c_float%dense_buffer_size', ierr)
  end function

  function r2c_float_sparse_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_sparse_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_r2c_float%sparse_buffer_size', ierr)
  end function

  function r2c_float_processing_unit(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_processing_unit(self%handle, val), &
                            'spfft_plan_r2c_float%processing_unit', ierr)
  end function

  function r2c_float_num_threads(self, ierr) result(val)
    class(spfft_plan_r2c_float), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_float_num_threads(self%handle, val), &
                            'spfft_plan_r2c_float%num_threads', ierr)
  end function

  subroutine r2c_float_get_communicator(self, comm, has_value, ierr)
    class(spfft_plan_r2c_float), intent(in) :: self
    type(spfft_comm), intent(inout) :: comm
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_plan_communicator(c_r2c_float_communicator, self%handle, &
                               'spfft_plan_r2c_float%get_communicator', comm, has_value, ierr)
  end subroutine

  ! ============================================================
  ! Plan R2C double
  ! ============================================================

  subroutine r2c_double_create(self, dim_x, dim_y, dim_z, indices, opts, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_plan(c_r2c_double_create, c_r2c_double_destroy, self%handle, &
                     'spfft_plan_r2c_double%create', dim_x, dim_y, dim_z, &
                     indices, opts, ierr)
  end subroutine

  ! Collective over comm. dim_z_local is the number of z-slices on this rank.
  subroutine r2c_double_create_distributed(self, comm, dim_x, dim_y, dim_z, &
                                           dim_z_local, indices, opts, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    type(spfft_comm), intent(in) :: comm
    integer(c_int32_t), intent(in) :: dim_x, dim_y, dim_z, dim_z_local
    integer(c_int32_t), intent(in), contiguous :: indices(:, :)
    type(spfft_options), intent(in), optional :: opts
    integer(c_int), intent(out), optional :: ierr

    call create_distributed_plan(c_r2c_double_create_distributed, c_r2c_double_destroy, &
                                 self%handle, 'spfft_plan_r2c_double%create_distributed', comm, &
                                 dim_x, dim_y, dim_z, dim_z_local, indices, opts, ierr)
  end subroutine

  subroutine r2c_double_destroy(self, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status(destroy_handle(c_r2c_double_destroy, self%handle), &
                            'spfft_plan_r2c_double%destroy', ierr)
  end subroutine

  impure elemental subroutine r2c_double_finalize(self)
    type(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int) :: status

    status = destroy_handle(c_r2c_double_destroy, self%handle)
  end subroutine

  impure elemental subroutine r2c_double_assign(lhs, rhs)
    class(spfft_plan_r2c_double), intent(inout) :: lhs
    class(spfft_plan_r2c_double), intent(in) :: rhs

    call check_assignment(rhs%handle, 'spfft_plan_r2c_double')
    call lhs%destroy()
  end subroutine

  function r2c_double_c_handle(self) result(handle)
    class(spfft_plan_r2c_double), intent(in) :: self
    type(c_ptr) :: handle

    handle = self%handle
  end function

  subroutine r2c_double_adopt_c_handle(self, handle)
    class(spfft_plan_r2c_double), intent(inout) :: self
    type(c_ptr), intent(in) :: handle

    call self%destroy()
    self%handle = handle
  end subroutine

  function r2c_double_release_c_handle(self) result(handle)
    class(spfft_plan_r2c_double), intent(inout) :: self
    type(c_ptr) :: handle

    handle = self%handle
    self%handle = c_null_ptr
  end function

  subroutine r2c_double_backward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_double), intent(in), target :: input(*)
    real(c_double), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine r2c_double_backward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_r2c_double_backward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_r2c_double%backward', ierr)
  end subroutine

  subroutine r2c_double_forward(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    real(c_double), intent(in), target :: input(*)
    complex(c_double), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%forward_ptr(batch_size, c_loc(input), c_loc(output), scaling, ierr)
  end subroutine

  subroutine r2c_double_forward_ptr(self, batch_size, input, output, scaling, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_r2c_double_forward(self%handle, batch_size, input, output, scaling_or_default(scaling)), &
      'spfft_plan_r2c_double%forward', ierr)
  end subroutine

  subroutine r2c_double_multiply(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    complex(c_double), intent(in), target :: input(*)
    real(c_double), intent(in), target :: multiplier(*)
    complex(c_double), intent(inout), target :: output(*)
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call self%backward_multiply_forward_ptr(batch_size, c_loc(input), c_loc(multiplier), &
                                            c_loc(output), scaling, ierr)
  end subroutine

  subroutine r2c_double_multiply_ptr(self, batch_size, input, multiplier, output, scaling, ierr)
    class(spfft_plan_r2c_double), intent(inout) :: self
    integer(c_int32_t), intent(in) :: batch_size
    type(c_ptr), intent(in) :: input
    type(c_ptr), intent(in) :: multiplier
    type(c_ptr), intent(in) :: output
    integer(c_int), intent(in), optional :: scaling
    integer(c_int), intent(out), optional :: ierr

    call spfft_check_status( &
      c_r2c_double_backward_multiply_forward(self%handle, batch_size, input, multiplier, output, &
                                            scaling_or_default(scaling)), &
      'spfft_plan_r2c_double%backward_multiply_forward', ierr)
  end subroutine

  function r2c_double_dim_x(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_dim_x(self%handle, val), &
                            'spfft_plan_r2c_double%dim_x', ierr)
  end function

  function r2c_double_dim_y(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_dim_y(self%handle, val), &
                            'spfft_plan_r2c_double%dim_y', ierr)
  end function

  function r2c_double_dim_z(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_dim_z(self%handle, val), &
                            'spfft_plan_r2c_double%dim_z', ierr)
  end function

  function r2c_double_dim_z_local(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_dim_z_local(self%handle, val), &
                            'spfft_plan_r2c_double%dim_z_local', ierr)
  end function

  function r2c_double_local_z_offset(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_local_z_offset(self%handle, val), &
                            'spfft_plan_r2c_double%local_z_offset', ierr)
  end function

  function r2c_double_num_local_elements(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_num_local_elements(self%handle, val), &
                            'spfft_plan_r2c_double%num_local_elements', ierr)
  end function

  function r2c_double_num_global_elements(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int64_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_num_global_elements(self%handle, val), &
                            'spfft_plan_r2c_double%num_global_elements', ierr)
  end function

  function r2c_double_dense_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_dense_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_r2c_double%dense_buffer_size', ierr)
  end function

  function r2c_double_sparse_buffer_size(self, batch_size, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int32_t), intent(in) :: batch_size
    integer(c_int), intent(out), optional :: ierr
    integer(c_size_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_sparse_buffer_size(self%handle, batch_size, val), &
                            'spfft_plan_r2c_double%sparse_buffer_size', ierr)
  end function

  function r2c_double_processing_unit(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_processing_unit(self%handle, val), &
                            'spfft_plan_r2c_double%processing_unit', ierr)
  end function

  function r2c_double_num_threads(self, ierr) result(val)
    class(spfft_plan_r2c_double), intent(in) :: self
    integer(c_int), intent(out), optional :: ierr
    integer(c_int32_t) :: val

    val = 0
    call spfft_check_status(c_r2c_double_num_threads(self%handle, val), &
                            'spfft_plan_r2c_double%num_threads', ierr)
  end function

  subroutine r2c_double_get_communicator(self, comm, has_value, ierr)
    class(spfft_plan_r2c_double), intent(in) :: self
    type(spfft_comm), intent(inout) :: comm
    logical, intent(out) :: has_value
    integer(c_int), intent(out), optional :: ierr

    call get_plan_communicator(c_r2c_double_communicator, self%handle, &
                               'spfft_plan_r2c_double%get_communicator', comm, has_value, ierr)
  end subroutine

end module
