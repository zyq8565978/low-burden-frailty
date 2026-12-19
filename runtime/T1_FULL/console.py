from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import entry
if __name__=='__main__':
    try:rc=entry.console()
    except KeyboardInterrupt:rc=3
    except Exception as e:rc=entry.failure(e)
    raise SystemExit(rc)
