"""Windows console kept open for the operator. The isolated worker owns every research prompt."""
import ctypes as c
import msvcrt
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/"FULL_5070"))
from pausecontrol import Signal,Running,supervise

def worker():
    return [str(HERE.parent/".venv5070/Scripts/python.exe"),"-I","-B","-X","utf8",str(HERE/"resume_checked.py")]

def message(rc):
    if rc==22:return "SAFE_TO_SHUT_DOWN  |  已暂停，工作进程已退出。现在可以关机。再次双击 10 续跑。"
    if rc==0:return "SAFE_TO_SHUT_DOWN  |  全量计算已完成，工作进程已退出。现在可以关机。"
    if rc==3:return "本次未确认启动，已退出。"
    if rc==4:return "已有全量任务运行。请使用原窗口，不要重复打开。"
    return "STOP  |  未取得完成或安全暂停确认。请保留上方停止码和行号，勿删除既有进度。"

def main():
    if sys.argv[1:]==["--pause"]:
        try:
            with Signal() as event:event.request()
            print("暂停请求已发出。请回到全量主窗口，等它明确提示可以关机。")
            print("若主窗口正等 Y 确认，请在主窗口按一次 N 退出该提示。")
            return 0
        except FileNotFoundError:
            print("未发现当前会话中的全量任务。请核对原窗口，稍后双击 10 可启动或续跑。")
            return 3
    if sys.argv[1:]:return 1
    try:
        import integrity10
        integrity10.check()
        c.windll.kernel32.SetConsoleTitleW("G18 5070 | 五库全量 10 | Ctrl+C 安全暂停")
        print("G18 新机独立全量 10  |  按一次 Ctrl+C 或双击 09 暂停。等主窗口提示可以关机。",flush=True)
        rc=supervise(worker())
    except Running:rc=4
    except Exception:
        print("STOP  |  无法验证或启动本机全量程序。请检查原路径和文件。",flush=True)
        rc=1
    print("\n"+message(rc),flush=True)
    return rc

if __name__=="__main__":
    try: result=main()
    except KeyboardInterrupt:result=3
    except Exception:
        print("STOP  |  控制窗口异常，无法确认后台是否已退出。")
        result=1
    if sys.stdin.isatty():
        c.windll.kernel32.FlushConsoleInputBuffer(c.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno())))
    print("按任意键关闭此窗口。",flush=True)
    try:msvcrt.getwch()
    except KeyboardInterrupt:pass
    raise SystemExit(result)
