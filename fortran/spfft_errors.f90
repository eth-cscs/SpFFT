! SPDX-License-Identifier: BSD-3-Clause

! Error codes and error handling shared by the SpFFT modules. Applications use the module spfft,
! which re-exports everything they need from here.

module spfft_errors
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: error_unit
  implicit none
  private

  public :: spfft_error_string
  public :: spfft_last_error_message
  public :: spfft_check_status

  ! Error codes (SpfftError).
  integer(c_int), parameter, public :: SPFFT_SUCCESS = 0
  integer(c_int), parameter, public :: SPFFT_GENERIC_ERROR = 1
  integer(c_int), parameter, public :: SPFFT_MEMORY_ALLOC_ERROR = 2
  integer(c_int), parameter, public :: SPFFT_UNKNOWN_ERROR = 3
  integer(c_int), parameter, public :: SPFFT_INTERNAL_ERROR = 4
  integer(c_int), parameter, public :: SPFFT_INPUT_ERROR = 5
  integer(c_int), parameter, public :: SPFFT_GPU_ERROR = 6
  integer(c_int), parameter, public :: SPFFT_GPU_FFT_ERROR = 7
  integer(c_int), parameter, public :: SPFFT_MPI_ERROR = 8
  integer(c_int), parameter, public :: SPFFT_NOT_IMPLEMENTED_ERROR = 9

  interface
    function c_error_string(err) bind(C, name='spfft_error_string') result(str)
      import :: c_int, c_ptr
      integer(c_int), value :: err
      type(c_ptr) :: str
    end function

    function c_last_error_message() bind(C, name='spfft_last_error_message') result(str)
      import :: c_ptr
      type(c_ptr) :: str
    end function

    function c_strlen(str) bind(C, name='strlen') result(length)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: str
      integer(c_size_t) :: length
    end function
  end interface

contains

  ! Short description of an error code.
  function spfft_error_string(err) result(str)
    integer(c_int), intent(in) :: err
    character(len=:), allocatable :: str

    str = to_string(c_error_string(err))
  end function

  ! Detailed message of the last SpFFT call on the calling thread, empty if it succeeded. Any
  ! further SpFFT call, including the finalization of an SpFFT object, replaces the message.
  function spfft_last_error_message() result(str)
    character(len=:), allocatable :: str

    str = to_string(c_last_error_message())
  end function

  ! Report the status of a C API call: return it in ierr if present, otherwise print any error and
  ! stop the program. For use by the SpFFT modules only.
  subroutine spfft_check_status(status, name, ierr)
    integer(c_int), intent(in) :: status
    character(len=*), intent(in) :: name
    integer(c_int), intent(out), optional :: ierr

    if (present(ierr)) then
      ierr = status
    else if (status /= SPFFT_SUCCESS) then
      write (error_unit, '(a)') name//' failed: '//spfft_error_string(status)// &
        ' ('//spfft_last_error_message()//')'
      error stop 1
    end if
  end subroutine

  function to_string(c_str) result(str)
    type(c_ptr), intent(in) :: c_str
    character(len=:), allocatable :: str
    character(kind=c_char), pointer :: chars(:)
    integer :: i

    call c_f_pointer(c_str, chars, [c_strlen(c_str)])
    allocate (character(len=size(chars)) :: str)
    do i = 1, size(chars)
      str(i:i) = chars(i)
    end do
  end function

end module
