"""Which card a GPU number names.

A project's GPU numbers, a job's and the GPU locks count the machine's NVIDIA
cards as nvidia-smi does. CUDA counts the ones CUDA_VISIBLE_DEVICES leaves a
process, in an order of its own, and TOMOXIDE_CUDA_DEVICES counts as CUDA
does. The two meet at a card's PCI address, which the driver gives for both.
"""

from __future__ import annotations

import ctypes
import os
from functools import cache

from tomo_pal import Refused, TomoPalError

_PCI_BUS, _PCI_DEVICE, _PCI_DOMAIN = 33, 34, 50  # CU_DEVICE_ATTRIBUTE_*


class _Pci(ctypes.Structure):  # nvmlPciInfo_t
    _fields_ = [
        ("legacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("device_id", ctypes.c_uint),
        ("subsystem_id", ctypes.c_uint),
        ("bus_id", ctypes.c_char * 32),
    ]


def _address(domain: int, bus: int, device: int) -> str:
    return f"{domain:04x}:{bus:02x}:{device:02x}"


def _ok(lib: str, what: str, rc: int) -> None:
    if rc != 0:
        raise TomoPalError(f"{lib}: {what} failed ({rc}); the GPUs cannot be told apart")


@cache
def cards() -> list[str]:
    """The PCI address of every card, hidden from CUDA or not, by its number."""
    name = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"
    try:
        lib = ctypes.CDLL(name)
    except OSError as e:
        raise TomoPalError(f"{name} does not load ({e}); the GPUs cannot be told apart") from e
    _ok(name, "nvmlInit", lib.nvmlInit_v2())
    try:
        n, found = ctypes.c_uint(), []
        _ok(name, "nvmlDeviceGetCount", lib.nvmlDeviceGetCount_v2(ctypes.byref(n)))
        for i in range(n.value):
            h, pci = ctypes.c_void_p(), _Pci()
            _ok(name, "nvmlDeviceGetHandleByIndex", lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)))
            _ok(name, "nvmlDeviceGetPciInfo", lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(pci)))
            found.append(_address(pci.domain, pci.bus, pci.device))
        return found
    finally:
        lib.nvmlShutdown()


@cache
def devices() -> list[str]:
    """The PCI address of each of this process's CUDA devices, by its index;
    none without a driver."""
    name = "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
    try:
        lib = ctypes.CDLL(name)
    except OSError:
        return []
    n = ctypes.c_int()
    if lib.cuInit(0) != 0 or lib.cuDeviceGetCount(ctypes.byref(n)) != 0:
        return []
    found = []
    for i in range(n.value):
        d, at = ctypes.c_int(), []
        _ok(name, "cuDeviceGet", lib.cuDeviceGet(ctypes.byref(d), i))
        for attr in (_PCI_DOMAIN, _PCI_BUS, _PCI_DEVICE):
            v = ctypes.c_int()
            _ok(name, "cuDeviceGetAttribute", lib.cuDeviceGetAttribute(ctypes.byref(v), attr, d))
            at.append(v.value)
        found.append(_address(*at))
    return found


def card(device: int) -> int | None:
    """The number of the card CUDA device `device` of this process is; None
    where CUDA has no such device."""
    d = devices()
    return cards().index(d[device]) if 0 <= device < len(d) else None


def shown(card: int) -> bool:
    """Whether CUDA shows this process card `card`."""
    if not (d := devices()):
        return False  # nothing to tell apart: NVML is not needed
    c = cards()
    return 0 <= card < len(c) and c[card] in d


def _masked() -> str:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    return "" if mask is None else f" by CUDA_VISIBLE_DEVICES={mask}"


def device(card: int) -> int:
    """The CUDA device of this process, and of one it starts, that card
    `card` is: what TOMOXIDE_CUDA_DEVICES names it by. Refused for a card CUDA
    does not show this process."""
    if not (d := devices()):
        raise Refused("CUDA shows this process no GPU" + _masked())
    c = cards()
    if not 0 <= card < len(c):
        raise Refused(f"no GPU {card}: this machine's are {list(range(len(c)))}")
    if c[card] not in d:
        raise Refused(f"GPU {card} is hidden from this process" + _masked())
    return d.index(c[card])


def named(cards: list[int]) -> str:
    """GPUs `cards` as a message names them: GPU 1, GPUs 1, 2."""
    return f"GPU{'s' if len(cards) > 1 else ''} {', '.join(map(str, cards))}"


def one_of(cards: list[int]) -> str:
    """A GPU of `cards` as a wait names it: GPU 1, one of GPUs 1, 2."""
    return named(cards) if len(cards) == 1 else f"one of {named(cards)}"
