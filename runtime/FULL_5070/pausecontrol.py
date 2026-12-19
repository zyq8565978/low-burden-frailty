"""A dedicated console listens for Ctrl+C while the worker finishes its current atomic unit."""
import ctypes as c
from ctypes import wintypes as w
from contextlib import contextmanager
import signal
import subprocess
import time

NAME=r"Local\LQR_G18_5070_FULL_V1_PAUSE"
class Paused(Exception):pass
class Running(Exception):pass

kernel=c.WinDLL("kernel32",use_last_error=True)
def win(name,ret,*args):
    f=getattr(kernel,name)
    f.restype=ret
    f.argtypes=args
    return f

create_event=win("CreateEventW",w.HANDLE,c.c_void_p,w.BOOL,w.BOOL,w.LPCWSTR)
open_event=win("OpenEventW",w.HANDLE,w.DWORD,w.BOOL,w.LPCWSTR)
set_event=win("SetEvent",w.BOOL,w.HANDLE)
wait_event=win("WaitForSingleObject",w.DWORD,w.HANDLE,w.DWORD)
end=win("CloseHandle",w.BOOL,w.HANDLE)
power=win("SetThreadExecutionState",w.DWORD,w.DWORD)

class Signal:
    def __init__(self,name=NAME,create=False):
        c.set_last_error(0)
        h=create_event(None,True,False,name) if create else open_event(0x00100002,False,name)
        err=c.get_last_error()
        if not h:
            if err==2:raise FileNotFoundError("No active process")
            raise c.WinError(err)
        if create and err==183:
            end(h)
            raise Running()
        self.h=h
    def request(self):
        if not set_event(self.h):raise c.WinError(c.get_last_error())
    def requested(self):
        status=wait_event(self.h,0)
        if status not in (0,258):raise c.WinError(c.get_last_error())
        return status==0
    def check(self):
        if self.requested():raise Paused()
    def __enter__(self):return self
    def __exit__(self,*args):
        end(self.h)
        self.h=None

@contextmanager
def compute_power():
    # Idle sleep only, within this thread. Never force the screen to stay on.
    prev=power(0x80000001)
    if not prev:print("提示：系统未接受防空闲睡眠请求。",flush=True)
    try:yield
    finally:
        if prev:power(0x80000000 | (prev & 0x43))

def supervise(command,name=NAME):
    with Signal(name,create=True) as control:
        def on_interrupt(signum,frame):
            control.request()
        prev=signal.signal(signal.SIGINT,on_interrupt)
        try:
            proc=subprocess.Popen(command,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            shown=False
            while proc.poll() is None:
                if not shown and control.requested():
                    print("\n已收到暂停请求。正在完成当前调用和保存，请等主窗口显示可以关机。",flush=True)
                    shown=True
                time.sleep(.12)
            return proc.returncode
        finally:
            signal.signal(signal.SIGINT,prev)
