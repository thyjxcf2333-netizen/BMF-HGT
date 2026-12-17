"""Run one local training child at a time and record host/GPU memory on Linux."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time


def available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])//1024
    raise RuntimeError("MemAvailable unavailable")


def gpu_free():
    try:
        result = subprocess.check_output(
            ["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"],
            timeout=3,stderr=subprocess.DEVNULL,text=True)
        return int(result.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("module",choices=["src.train","src.evaluate","src.rl"])
    parser.add_argument("args",nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if available()<6144:
        raise RuntimeError("less than 6 GiB host memory available before start")
    with args.output.open("x",newline="") as f:
        w = csv.writer(f)
        w.writerow(["time","available_mib","gpu_free_mib","rss_mib"])
        env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        child = subprocess.Popen([sys.executable,"-B","-u","-m",args.module,*args.args],env=env)
        try:
            while child.poll() is None:
                free = available()
                if free<3072:
                    child.terminate()
                    raise RuntimeError("stopped this run below 3 GiB host reserve")
                try:
                    rss = int(Path(f"/proc/{child.pid}/statm").read_text().split()[1])
                except (FileNotFoundError,ProcessLookupError,IndexError):
                    rss = 0
                w.writerow([time.strftime("%FT%T"),free,gpu_free(),rss*os.sysconf("SC_PAGE_SIZE")//1048576])
                f.flush()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
        sys.exit(child.returncode)


if __name__=="__main__":
    main()
