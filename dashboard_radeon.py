"""Optional Windows counters for the Radeon adapter used by D3D11VA."""
import ctypes as c
from ctypes import wintypes as wt


class _Value(c.Structure):
    _fields_ = [('status', wt.DWORD), ('number', c.c_double)]


class _Item(c.Structure):
    _fields_ = [('name', wt.LPWSTR), ('value', _Value)]


def _amd_luids():
    import winreg
    result = set()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Microsoft\DirectX') as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            try:
                with winreg.OpenKey(root, winreg.EnumKey(root, i)) as key:
                    if winreg.QueryValueEx(key, 'VendorId')[0] == 0x1002:
                        luid = winreg.QueryValueEx(key, 'AdapterLuid')[0]
                        result.add(f'luid_0x{luid >> 32:08x}_0x{luid & 0xffffffff:08x}_phys_0')
            except OSError:
                continue
    return result


class Radeon:
    """Match live Windows counters to PCI vendor 1002, never to a guessed GPU index."""
    def __init__(self):
        self.ids = _amd_luids()
        self.pdh = c.WinDLL('pdh')
        self.query = wt.HANDLE()
        self.counters = []
        if not self.ids or self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query)):
            raise OSError('No Radeon counters')
        for path in (r'\GPU Adapter Memory(*)\Dedicated Usage',
                     r'\GPU Adapter Memory(*)\Shared Usage',
                     r'\GPU Engine(*)\Utilization Percentage'):
            handle = wt.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, c.byref(handle)):
                self.close()
                raise OSError('GPU counter unavailable')
            self.counters.append(handle)

    def values(self, handle):
        size, count = wt.DWORD(), wt.DWORD()
        read = self.pdh.PdhGetFormattedCounterArrayW
        args = handle, 0x200, c.byref(size), c.byref(count)  # PDH_FMT_DOUBLE
        read(*args, None)
        if not size.value:
            return {}
        buf = c.create_string_buffer(size.value)
        if read(*args, buf):
            return {}
        rows = (_Item * count.value).from_buffer(buf)
        return {r.name.lower():r.value.number for r in rows if r.value.status in (0,1)}

    def sample(self):
        if self.pdh.PdhCollectQueryData(self.query):
            return None, None
        dedicated, shared, engines = map(self.values, self.counters)
        ids = self.ids.intersection(dedicated, shared)
        if len(ids) != 1:
            return None, None
        adapter = ids.pop()
        load = [v for key,v in engines.items() if adapter in key and
                ('engtype_video codec' in key or 'engtype_videodecode' in key)]
        return (min(100, sum(load)) if load else None), dedicated[adapter]+shared[adapter]

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = None
