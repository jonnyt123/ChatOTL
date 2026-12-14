"""Trusted fixed process-tree probes only, never arbitrary commands.
Each of at most three processes inherits a one-second hard CPU limit.
Reserve four CPU seconds before launch; wait4 accounts reaped descendants.
Not an adversarial process sandbox or general training executor.
"""
import ctypes,os,pathlib,resource,signal,subprocess,sys,time
from ledger54 import Ledger54,require
WORKER=r"""
import subprocess,sys
mode=sys.argv[1]
code="import hashlib\nfor i in range(1000): hashlib.sha256(b'fixed test').digest()"
if mode=="limit":code="while True: pass"
if mode=="orphan":code="import time; time.sleep(20)"
children=[subprocess.Popen([sys.executable,"-I","-c",code]) for _ in range(2)]
if mode=="orphan":sys.exit(0)
codes=[p.wait() for p in children]
sys.exit(0 if all(c==0 for c in codes) else 1)
"""
def tree_probe(ledger,mode):
    require(mode in ('short','limit','orphan'),'invalid trusted mode')
    # A Linux subreaper adopts descendants if the worker exits early.
    libc=ctypes.CDLL(None,use_errno=True);old=ctypes.c_int()
    require(libc.prctl(37,ctypes.byref(old),0,0,0)==0,'get subreaper failed')
    require(libc.prctl(36,1,0,0,0)==0,'set subreaper failed')
    ticket=None;proc=None;cpu=0.;reaped=0;root_code=None;timed_out=False
    def setup():resource.setrlimit(resource.RLIMIT_CPU,(1,1))
    def kill_group():
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    try:
        ticket=ledger.reserve('small-bytes',1,1,4,kind='replay')
        proc=subprocess.Popen([sys.executable,'-I','-c',WORKER,mode],start_new_session=True,preexec_fn=setup,
                              stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        deadline=time.monotonic()+(1.0 if mode=='orphan' else 8.0)
        while True:
            try:pid,status,usage=os.wait4(-proc.pid,os.WNOHANG)
            except ChildProcessError:break
            if pid:
                reaped+=1;cpu+=usage.ru_utime+usage.ru_stime
                if pid==proc.pid:root_code=os.waitstatus_to_exitcode(status);proc.returncode=root_code
            else:
                if time.monotonic()>=deadline:
                    timed_out=True;kill_group()
                    if time.monotonic()>=deadline+5:raise RuntimeError('group reap timeout')
                time.sleep(.01)
        # Root rusage includes children it waited for. Adopted children are separately reaped.
        require(root_code is not None,'root not reaped')
        try:os.killpg(proc.pid,0)
        except ProcessLookupError:gone=True
        else:gone=False
        success=root_code==0 and not timed_out and gone and cpu<=4
        try:ledger.finish(ticket,0,0,cpu,success=success)
        except ValueError:
            if success:raise
        return dict(mode=mode,root_exit=root_code,cpu_seconds=cpu,supervisor_reaped=reaped,
                    wall_timeout=timed_out,group_gone=gone,maximum_processes=3,
                    per_process_hard_cpu_seconds=1,reserved_cpu_seconds=4,snapshot=ledger.snapshot())
    except BaseException:
        if proc is not None:
            kill_group()
            while True:
                try:pid,status,usage=os.wait4(-proc.pid,0)
                except ChildProcessError:break
                if pid==proc.pid:proc.returncode=os.waitstatus_to_exitcode(status)
        if ticket and ledger.snapshot()['pending']:ledger.abandon(ticket)
        raise
    finally:libc.prctl(36,old.value,0,0,0)
