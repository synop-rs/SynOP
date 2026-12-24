"""SynOP GPU-native & parallel CPU Fast Fourier Transform (`synop.fft`).

Complex tensors use interleaved `[..., N, 2]` `float32` layout (`re, im`) for zero-copy
GPU `float2` execution and direct PyTorch `torch.view_as_real` interoperability.
"""

from synop._core import fft as _fft

fft = _fft.fft
ifft = _fft.ifft
rfft = _fft.rfft
irfft = _fft.irfft
fft2 = _fft.fft2
ifft2 = _fft.ifft2
rfft2 = _fft.rfft2
irfft2 = _fft.irfft2
fft_bwd = _fft.fft_bwd
rfft_bwd = _fft.rfft_bwd
irfft_bwd = _fft.irfft_bwd

__all__ = [
    "fft",
    "ifft",
    "rfft",
    "irfft",
    "fft2",
    "ifft2",
    "rfft2",
    "irfft2",
    "fft_bwd",
    "rfft_bwd",
    "irfft_bwd",
]
