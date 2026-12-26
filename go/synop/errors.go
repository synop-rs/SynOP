package synop

/*
#include "synop/synop_c.h"
*/
import "C"

import (
	"fmt"
	"runtime"
)

// Status represents a fixed-width SynOP C99 ABI status code (`SynopStatus`).
type Status int32

const (
	StatusOK          Status = C.SYNOP_OK
	StatusNullPointer Status = C.SYNOP_ERR_NULL_POINTER
	StatusInvalidArg  Status = C.SYNOP_ERR_INVALID_ARG
	StatusNonFinite   Status = C.SYNOP_ERR_NON_FINITE
	StatusOutOfDomain Status = C.SYNOP_ERR_OUT_OF_DOMAIN
	StatusCompute     Status = C.SYNOP_ERR_COMPUTE
	StatusRL          Status = C.SYNOP_ERR_RL
	StatusPanic       Status = C.SYNOP_ERR_PANIC
)

// String returns a human-readable symbolic name for the status code.
func (s Status) String() string {
	switch s {
	case StatusOK:
		return "SYNOP_OK"
	case StatusNullPointer:
		return "SYNOP_ERR_NULL_POINTER"
	case StatusInvalidArg:
		return "SYNOP_ERR_INVALID_ARG"
	case StatusNonFinite:
		return "SYNOP_ERR_NON_FINITE"
	case StatusOutOfDomain:
		return "SYNOP_ERR_OUT_OF_DOMAIN"
	case StatusCompute:
		return "SYNOP_ERR_COMPUTE"
	case StatusRL:
		return "SYNOP_ERR_RL"
	case StatusPanic:
		return "SYNOP_ERR_PANIC"
	default:
		return fmt.Sprintf("SYNOP_STATUS(%d)", int32(s))
	}
}

// Sentinel errors for idiomatic checks with errors.Is(err, synop.ErrNonFinite).
var (
	ErrNullPointer = &Error{Status: StatusNullPointer, Message: StatusNullPointer.String()}
	ErrInvalidArg  = &Error{Status: StatusInvalidArg, Message: StatusInvalidArg.String()}
	ErrNonFinite   = &Error{Status: StatusNonFinite, Message: StatusNonFinite.String()}
	ErrOutOfDomain = &Error{Status: StatusOutOfDomain, Message: StatusOutOfDomain.String()}
	ErrCompute     = &Error{Status: StatusCompute, Message: StatusCompute.String()}
	ErrRL          = &Error{Status: StatusRL, Message: StatusRL.String()}
	ErrPanic       = &Error{Status: StatusPanic, Message: StatusPanic.String()}
)

// Error represents a structured PanicFirewall error returned across the SynOP C99 ABI.
type Error struct {
	Status  Status
	Message string
}

// Error implements the standard Go error interface.
func (e *Error) Error() string {
	if e == nil {
		return "<nil>"
	}
	if e.Message == "" {
		return fmt.Sprintf("synop: %s", e.Status.String())
	}
	return fmt.Sprintf("synop: %s: %s", e.Status.String(), e.Message)
}

// StatusCode returns the underlying SynOP C99 status code.
func (e *Error) StatusCode() Status {
	if e == nil {
		return StatusOK
	}
	return e.Status
}

// Is allows matching any *Error by Status with errors.Is (e.g., errors.Is(err, synop.ErrNonFinite)).
func (e *Error) Is(target error) bool {
	if e == nil || target == nil {
		return false
	}
	other, ok := target.(*Error)
	if !ok {
		return false
	}
	return e.Status == other.Status
}

// LastErrorCode returns the last thread-local SynopStatus code recorded on the current OS thread.
func LastErrorCode() Status {
	return Status(C.synop_last_error_code())
}

// ClearLastError clears the thread-local PanicFirewall error slot on the current OS thread.
func ClearLastError() {
	C.synop_clear_last_error()
}

// checkFFI pins the goroutine to its current OS thread so the FFI invocation and any
// subsequent thread-local synop_last_error_utf8() lookup execute on the exact same thread.
func checkFFI(fn func() C.SynopStatus) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	st := fn()
	if st == C.SYNOP_OK {
		return nil
	}
	return readLastError(Status(st))
}

func readLastError(code Status) *Error {
	var msgLen C.size_t
	ptr := C.synop_last_error_utf8(&msgLen)
	msg := ""
	if ptr != nil && msgLen > 0 {
		msg = C.GoStringN(ptr, C.int(msgLen))
	}
	if msg == "" {
		msg = code.String()
	}
	return &Error{
		Status:  code,
		Message: msg,
	}
}
