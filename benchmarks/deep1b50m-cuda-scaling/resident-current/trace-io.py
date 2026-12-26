"""Sample additional workspace in one dedicated fit directory, outside the package."""
import json,os,subprocess,sys,time
from pathlib import Path
os.umask(0o077)
def space(path):
    if path.is_symlink() or not path.is_dir():return 0
    total=0
    try:
        with os.scandir(path) as items:
            for entry in items:
                try:
                    if entry.is_dir(follow_symlinks=False):total+=space(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):total+=entry.stat(follow_symlinks=False).st_blocks*512
                except FileNotFoundError:pass
    except FileNotFoundError:pass
    return total
tmp=Path('fit-temporary').absolute()
tmp.mkdir(mode=0o700)
log=Path('records/fit-ssd.jsonl')
with log.open('x') as f:
    child=subprocess.Popen(sys.argv[1:],env=dict(os.environ,TMPDIR=str(tmp)))
    try:
        while True:
            before=time.time()
            extra=space(tmp)
            work=space(Path('work'))
            stage=Path('frozen.rds')
            frozen=stage.stat().st_blocks*512 if stage.exists() else 0
            print(json.dumps([before,time.time(),extra,work,frozen]),file=f,flush=True)
            if child.poll() is not None:break
            time.sleep(1)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
sys.exit(child.returncode)
