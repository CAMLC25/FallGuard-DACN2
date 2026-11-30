"""Enumerate DXGI adapter indices, the indices accepted by DirectML device_id."""
import ctypes as c
from ctypes import wintypes as w
import uuid


def adapters():
    class Desc(c.Structure):
        _fields_ = [('Description',w.WCHAR*128),('VendorId',w.UINT),('DeviceId',w.UINT),
                    ('SubSysId',w.UINT),('Revision',w.UINT),('DedicatedVideoMemory',c.c_size_t),
                    ('DedicatedSystemMemory',c.c_size_t),('SharedSystemMemory',c.c_size_t),
                    ('LuidLow',w.DWORD),('LuidHigh',w.LONG),('Flags',w.UINT)]
    def method(ptr, slot, restype, *args):
        table=c.cast(ptr,c.POINTER(c.POINTER(c.c_void_p))).contents
        return c.WINFUNCTYPE(restype,c.c_void_p,*args)(table[slot])
    guid=(c.c_ubyte*16).from_buffer_copy(uuid.UUID('770aae78-f26f-4dba-a829-253c83d1b387').bytes_le)
    factory=c.c_void_p()
    create=c.WinDLL('dxgi').CreateDXGIFactory1
    create.argtypes=[c.c_void_p,c.POINTER(c.c_void_p)]; create.restype=w.LONG
    if create(c.byref(guid),c.byref(factory)) < 0:
        raise RuntimeError('DXGI factory unavailable')
    result=[]
    try:
        index=0
        while True:
            adapter=c.c_void_p()
            hr=method(factory,12,w.LONG,w.UINT,c.POINTER(c.c_void_p))(factory,index,c.byref(adapter))
            if hr < 0: break
            try:
                desc=Desc()
                if method(adapter,10,w.LONG,c.POINTER(Desc))(adapter,c.byref(desc)) < 0:
                    raise RuntimeError('DXGI adapter description unavailable')
                result.append({'device_id':index,'name':desc.Description,'vendor_id':desc.VendorId,
                               'dedicated_vram_bytes':desc.DedicatedVideoMemory})
            finally:
                method(adapter,2,w.ULONG)(adapter)
            index+=1
    finally:
        method(factory,2,w.ULONG)(factory)
    return result
