"""Read-only Windows checks for the launcher and the verified game process."""
import ctypes as ct
from ctypes import wintypes as wt
import os


def integrity_level(pid):
    """Read the mandatory integrity RID. Always close both query handles."""
    kernel = ct.WinDLL("kernel32",use_last_error=True)
    api = ct.WinDLL("advapi32",use_last_error=True)
    kernel.OpenProcess.argtypes = [wt.DWORD,wt.BOOL,wt.DWORD]
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    api.OpenProcessToken.argtypes = [wt.HANDLE,wt.DWORD,ct.POINTER(wt.HANDLE)]
    api.GetTokenInformation.argtypes = [wt.HANDLE,ct.c_int,wt.LPVOID,wt.DWORD,ct.POINTER(wt.DWORD)]
    api.GetSidSubAuthorityCount.argtypes = [wt.LPVOID]
    api.GetSidSubAuthorityCount.restype = ct.POINTER(ct.c_ubyte)
    api.GetSidSubAuthority.argtypes = [wt.LPVOID,wt.DWORD]
    api.GetSidSubAuthority.restype = ct.POINTER(wt.DWORD)
    handle = kernel.OpenProcess(0x1000,False,pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise ct.WinError(ct.get_last_error())
    token = wt.HANDLE()
    try:
        if not api.OpenProcessToken(handle,0x0008,ct.byref(token)):  # TOKEN_QUERY
            raise ct.WinError(ct.get_last_error())
        # TOKEN_MANDATORY_LABEL starts with the SID pointer, followed by
        # attributes and a SID of at most SECURITY_MAX_SID_SIZE (68) bytes.
        data, size = ct.create_string_buffer(128), wt.DWORD()
        if not api.GetTokenInformation(token,25,data,ct.sizeof(data),ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        sid = ct.c_void_p.from_buffer(data).value
        index = api.GetSidSubAuthorityCount(sid)[0]-1
        if index<0:
            raise OSError("无效的进程完整性级别")
        return api.GetSidSubAuthority(sid,index)[0]
    finally:
        if token.value:
            kernel.CloseHandle(token)
        kernel.CloseHandle(handle)


def check_access(game_pid):
    """A failed *query* is distinct from a confirmed privilege mismatch."""
    try:
        own, game = integrity_level(os.getpid()), integrity_level(game_pid)
    except OSError as exc:
        code = getattr(exc,"winerror",None)
        extra = f"（WinError {code}）" if code else ""
        return None, "未能核对游戏与脚本权限"+extra+"，鼠标操作失败时将停止"
    if own<game:
        if own==0x2000 and game==0x3000:
            return False, ("游戏为管理员权限，脚本为普通权限，自动操作已停止。"
                           "请右键「数学打局与采集.cmd」选择「以管理员身份运行」。手动采集无需提权")
        return False, "脚本权限低于游戏，自动操作已停止，请在相同权限下运行"
    return True, "自动操作权限检查通过"
