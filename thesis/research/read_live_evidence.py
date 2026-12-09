"""Read live Windows evidence without blocking an atomic producer's rename."""
from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path


def read_bytes(path):
    if os.name != 'nt':
        return Path(path).read_bytes()
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFileSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong)]
    kernel.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE is essential here.
    handle = kernel.CreateFileW(str(Path(path).resolve()), 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(), f'Cannot read live evidence {path}')
    try:
        size = ctypes.c_longlong()
        if not kernel.GetFileSizeEx(handle, ctypes.byref(size)):
            raise OSError(ctypes.get_last_error(), 'GetFileSizeEx failed')
        if size.value > 32 * 1024 * 1024:
            raise ValueError('Live status reader is limited to32 MiB')
        data = ctypes.create_string_buffer(size.value)
        count = wintypes.DWORD()
        if size.value and not kernel.ReadFile(handle, data, size.value, ctypes.byref(count), None):
            raise OSError(ctypes.get_last_error(), 'ReadFile failed')
        return data.raw[:count.value]
    finally:
        kernel.CloseHandle(handle)


def read_text(path):
    return read_bytes(path).decode('utf-8-sig')


def read_json(path):
    return json.loads(read_text(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', nargs='+')
    arguments = parser.parse_args()
    print(json.dumps({path: read_json(path) for path in arguments.paths}, ensure_ascii=False))
