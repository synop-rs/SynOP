package synop

/*
#include "synop/synop_c.h"
*/
import "C"

import (
	"fmt"
	"io"
	"runtime"
	"unsafe"
)

// NumericStatusInfo is a snapshot of the 4-byte DeviceNumericStatus latch on
// the shared SynOP compute context.
type NumericStatusInfo struct {
	RawBits    uint32
	FirstOpTag uint32
	IsClean    bool
	HasNaN     bool
	HasPosInf  bool
	HasNegInf  bool
}

// FiniteTensor wraps a tensor proven to contain only strictly finite values
// (`!NaN && !±Inf`), mirroring Rust `TypedTensor<Finite>`.
type FiniteTensor struct {
	inner *Tensor
}

var _ io.Closer = (*FiniteTensor)(nil)

func (f *FiniteTensor) handle() (*C.SynopTensorHandle, error) {
	if f == nil || f.inner == nil {
		return nil, &Error{
			Status:  StatusNullPointer,
			Message: "finite tensor handle is nil or closed",
		}
	}
	return f.inner.handle()
}

// NewFiniteTensorFromFloat32 constructs a proven-finite F32 tensor, rejecting
// NaN and ±Inf at the FFI boundary with StatusNonFinite.
func NewFiniteTensorFromFloat32(data []float32, shape []int64) (*FiniteTensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_from_f32_finite(
			f32Ptr(data),
			C.size_t(len(data)),
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return &FiniteTensor{inner: wrapTensor(raw)}, nil
}

// VerifyFinite verifies that every element of t is strictly finite and returns
// an independent FiniteTensor handle owning a storage clone of t.
func VerifyFinite(t *Tensor) (*FiniteTensor, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	if err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_assert_finite(h)
	}); err != nil {
		return nil, err
	}
	cloned, err := t.Clone()
	if err != nil {
		return nil, err
	}
	return &FiniteTensor{inner: cloned}, nil
}

// AddFinite performs `Finite + Finite -> Finite` addition.
func (f *FiniteTensor) AddFinite(other *FiniteTensor) (*FiniteTensor, error) {
	ha, err := f.handle()
	if err != nil {
		return nil, err
	}
	hb, err := other.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(f)
	defer runtime.KeepAlive(other)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_add_finite(ha, hb, &raw)
	})
	if err != nil {
		return nil, err
	}
	return &FiniteTensor{inner: wrapTensor(raw)}, nil
}

// ToFloat32 copies the finite tensor contents into a new Go float32 slice.
func (f *FiniteTensor) ToFloat32() ([]float32, error) {
	if f == nil || f.inner == nil {
		return nil, &Error{Status: StatusNullPointer, Message: "finite tensor handle is nil or closed"}
	}
	return f.inner.ToFloat32()
}

// Shape returns the dimensions of the finite tensor.
func (f *FiniteTensor) Shape() ([]int64, error) {
	if f == nil || f.inner == nil {
		return nil, &Error{Status: StatusNullPointer, Message: "finite tensor handle is nil or closed"}
	}
	return f.inner.Shape()
}

// Numel returns the element count of the finite tensor.
func (f *FiniteTensor) Numel() (int, error) {
	if f == nil || f.inner == nil {
		return 0, &Error{Status: StatusNullPointer, Message: "finite tensor handle is nil or closed"}
	}
	return f.inner.Numel()
}

// CloneTensor returns an independent untyped Tensor sharing the same storage.
func (f *FiniteTensor) CloneTensor() (*Tensor, error) {
	if f == nil || f.inner == nil {
		return nil, &Error{Status: StatusNullPointer, Message: "finite tensor handle is nil or closed"}
	}
	return f.inner.Clone()
}

// Close releases the underlying native handle idempotently.
func (f *FiniteTensor) Close() error {
	if f == nil || f.inner == nil {
		return nil
	}
	return f.inner.Close()
}

// MaskSafeTensor wraps a tensor proven to contain no NaN or +Inf while
// permitting -Inf attention mask positions, mirroring Rust `TypedTensor<MaskSafe>`.
type MaskSafeTensor struct {
	inner *Tensor
}

var _ io.Closer = (*MaskSafeTensor)(nil)

func (m *MaskSafeTensor) handle() (*C.SynopTensorHandle, error) {
	if m == nil || m.inner == nil {
		return nil, &Error{
			Status:  StatusNullPointer,
			Message: "mask-safe tensor handle is nil or closed",
		}
	}
	return m.inner.handle()
}

// NewMaskSafeTensorFromFloat32 constructs a MaskSafe F32 tensor, rejecting NaN and +Inf
// while allowing -Inf mask entries.
func NewMaskSafeTensorFromFloat32(data []float32, shape []int64) (*MaskSafeTensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_from_f32_mask_safe(
			f32Ptr(data),
			C.size_t(len(data)),
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return &MaskSafeTensor{inner: wrapTensor(raw)}, nil
}

// VerifyMaskSafe verifies that t contains no NaN or +Inf and returns an independent
// MaskSafeTensor handle owning a storage clone of t.
func VerifyMaskSafe(t *Tensor) (*MaskSafeTensor, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	if err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_assert_mask_safe(h)
	}); err != nil {
		return nil, err
	}
	cloned, err := t.Clone()
	if err != nil {
		return nil, err
	}
	return &MaskSafeTensor{inner: cloned}, nil
}

// CausalMaskF32 creates an upper-triangular [seqLen, seqLen] causal attention
// mask filled with 0.0 on/below the diagonal and -Inf above the diagonal.
func CausalMaskF32(seqLen int) (*MaskSafeTensor, error) {
	if seqLen < 0 {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("seqLen must be non-negative, got %d", seqLen),
		}
	}
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_causal_mask_f32(C.size_t(seqLen), &raw)
	})
	if err != nil {
		return nil, err
	}
	return &MaskSafeTensor{inner: wrapTensor(raw)}, nil
}

// ApplyAdditiveMask adds a MaskSafe attention mask to Finite scores, yielding
// MaskSafe masked logits (`Finite + MaskSafe -> MaskSafe`).
func ApplyAdditiveMask(fin *FiniteTensor, mask *MaskSafeTensor) (*MaskSafeTensor, error) {
	hs, err := fin.handle()
	if err != nil {
		return nil, err
	}
	hm, err := mask.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(fin)
	defer runtime.KeepAlive(mask)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_apply_additive_mask(hs, hm, &raw)
	})
	if err != nil {
		return nil, err
	}
	return &MaskSafeTensor{inner: wrapTensor(raw)}, nil
}

// SoftmaxMaskSafe performs the purifying `MaskSafe -> Finite` softmax transition
// (`exp(-Inf) == 0.0`), guaranteeing a strictly finite probability tensor.
func (m *MaskSafeTensor) SoftmaxMaskSafe() (*FiniteTensor, error) {
	h, err := m.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(m)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_softmax_mask_safe(h, &raw)
	})
	if err != nil {
		return nil, err
	}
	return &FiniteTensor{inner: wrapTensor(raw)}, nil
}

// LogSoftmaxMaskSafe performs `MaskSafe -> MaskSafe` log-softmax where masked
// `-Inf` positions remain `-Inf` while NaN and +Inf are rejected.
func (m *MaskSafeTensor) LogSoftmaxMaskSafe() (*MaskSafeTensor, error) {
	h, err := m.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(m)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_log_softmax_mask_safe(h, &raw)
	})
	if err != nil {
		return nil, err
	}
	return &MaskSafeTensor{inner: wrapTensor(raw)}, nil
}

// ToFloat32 copies the mask-safe tensor contents into a new Go float32 slice.
func (m *MaskSafeTensor) ToFloat32() ([]float32, error) {
	if m == nil || m.inner == nil {
		return nil, &Error{Status: StatusNullPointer, Message: "mask-safe tensor handle is nil or closed"}
	}
	return m.inner.ToFloat32()
}

// Shape returns the dimensions of the mask-safe tensor.
func (m *MaskSafeTensor) Shape() ([]int64, error) {
	if m == nil || m.inner == nil {
		return nil, &Error{Status: StatusNullPointer, Message: "mask-safe tensor handle is nil or closed"}
	}
	return m.inner.Shape()
}

// Numel returns the element count of the mask-safe tensor.
func (m *MaskSafeTensor) Numel() (int, error) {
	if m == nil || m.inner == nil {
		return 0, &Error{Status: StatusNullPointer, Message: "mask-safe tensor handle is nil or closed"}
	}
	return m.inner.Numel()
}

// CloneTensor returns an independent untyped Tensor sharing the same storage.
func (m *MaskSafeTensor) CloneTensor() (*Tensor, error) {
	if m == nil || m.inner == nil {
		return nil, &Error{Status: StatusNullPointer, Message: "mask-safe tensor handle is nil or closed"}
	}
	return m.inner.Clone()
}

// Close releases the underlying native handle idempotently.
func (m *MaskSafeTensor) Close() error {
	if m == nil || m.inner == nil {
		return nil
	}
	return m.inner.Close()
}

// ValidateFloat32Slice verifies that every element in data is strictly finite.
func ValidateFloat32Slice(data []float32) error {
	var badIdx C.size_t
	return checkFFI(func() C.SynopStatus {
		return C.synop_validate_f32_slice(f32Ptr(data), C.size_t(len(data)), &badIdx)
	})
}

// ValidateFloat64Slice verifies that every element in data is strictly finite.
func ValidateFloat64Slice(data []float64) error {
	var badIdx C.size_t
	return checkFFI(func() C.SynopStatus {
		return C.synop_validate_f64_slice(f64Ptr(data), C.size_t(len(data)), &badIdx)
	})
}

// ValidateFiniteF32 validates that v is strictly finite (`!NaN && !±Inf`).
func ValidateFiniteF32(v float32) (float32, error) {
	var out C.float
	err := checkFFI(func() C.SynopStatus {
		return C.synop_validate_finite_f32(C.float(v), &out)
	})
	if err != nil {
		return 0, err
	}
	return float32(out), nil
}

// ValidateFiniteF64 validates that v is strictly finite (`!NaN && !±Inf`).
func ValidateFiniteF64(v float64) (float64, error) {
	var out C.double
	err := checkFFI(func() C.SynopStatus {
		return C.synop_validate_finite_f64(C.double(v), &out)
	})
	if err != nil {
		return 0, err
	}
	return float64(out), nil
}

// ValidatePositiveF32 validates that v is strictly positive and finite (`v > 0`).
func ValidatePositiveF32(v float32) (float32, error) {
	var out C.float
	err := checkFFI(func() C.SynopStatus {
		return C.synop_validate_positive_f32(C.float(v), &out)
	})
	if err != nil {
		return 0, err
	}
	return float32(out), nil
}

// ValidateNonNegativeF32 validates that v is non-negative and finite (`v >= 0`).
func ValidateNonNegativeF32(v float32) (float32, error) {
	var out C.float
	err := checkFFI(func() C.SynopStatus {
		return C.synop_validate_non_negative_f32(C.float(v), &out)
	})
	if err != nil {
		return 0, err
	}
	return float32(out), nil
}

// ValidateUnitIntervalF32 validates that v lies within `[0.0, 1.0]`.
func ValidateUnitIntervalF32(v float32) (float32, error) {
	var out C.float
	err := checkFFI(func() C.SynopStatus {
		return C.synop_validate_unit_interval_f32(C.float(v), &out)
	})
	if err != nil {
		return 0, err
	}
	return float32(out), nil
}

// ValidateLogProbF32 validates that v is a finite log-probability (`v <= 0.0`).
func ValidateLogProbF32(v float32) (float32, error) {
	var out C.float
	err := checkFFI(func() C.SynopStatus {
		return C.synop_validate_log_prob_f32(C.float(v), &out)
	})
	if err != nil {
		return 0, err
	}
	return float32(out), nil
}

// IsValidDeviceAddr returns true iff addr is non-zero (non-NULL).
func IsValidDeviceAddr(addr uint64) bool {
	return bool(C.synop_is_valid_device_addr(C.uint64_t(addr)))
}

// NumericStatus reads the live 4-byte DeviceNumericStatus latch snapshot.
func NumericStatus() (NumericStatusInfo, error) {
	var raw C.SynopNumericStatusInfo
	err := checkFFI(func() C.SynopStatus {
		return C.synop_numeric_status_snapshot(&raw)
	})
	if err != nil {
		return NumericStatusInfo{}, err
	}
	return NumericStatusInfo{
		RawBits:    uint32(raw.raw_bits),
		FirstOpTag: uint32(raw.first_op_tag),
		IsClean:    raw.is_clean != 0,
		HasNaN:     raw.has_nan != 0,
		HasPosInf:  raw.has_pos_inf != 0,
		HasNegInf:  raw.has_neg_inf != 0,
	}, nil
}

// ResetNumericStatus clears the 4-byte DeviceNumericStatus latch.
func ResetNumericStatus() error {
	return checkFFI(func() C.SynopStatus {
		return C.synop_numeric_status_clear()
	})
}

// ClipAndVerifyGrads performs fused single-pass finite verification and global
// L2 norm clipping in place over grads, returning the post-clip effective L2 norm.
func ClipAndVerifyGrads(grads []*Tensor, maxNorm float32) (float32, error) {
	var ptrs []*C.SynopTensorHandle
	var basePtr **C.SynopTensorHandle
	if len(grads) > 0 {
		ptrs = make([]*C.SynopTensorHandle, len(grads))
		for i, g := range grads {
			h, err := g.handle()
			if err != nil {
				return 0, err
			}
			ptrs[i] = h
		}
		basePtr = (**C.SynopTensorHandle)(unsafe.Pointer(&ptrs[0]))
	}
	defer runtime.KeepAlive(grads)
	defer runtime.KeepAlive(ptrs)

	var totalNorm C.float
	err := checkFFI(func() C.SynopStatus {
		return C.synop_clip_and_verify_grads(
			basePtr,
			C.size_t(len(grads)),
			C.float(maxNorm),
			&totalNorm,
		)
	})
	if err != nil {
		return 0, err
	}
	return float32(totalNorm), nil
}
