"""CPU-only inference reservations extending the existing Ledger54 schema.
No reset/migration of counters; no real-training entrypoint.
"""
import os, pathlib, resource, signal, subprocess, sys, time, uuid
from ledger54 import Ledger54,require,MAX_CPU,MAX_POSITIONS,MAX_UPDATES
def reserve_inference(ledger,cpu):
    require(type(cpu)==int and 0<cpu<=120,'bounded CPU reservation')
    with ledger.tx() as db:
        require(db.execute('SELECT halted FROM scope54').fetchone()[0] is None,'halted')
        require(db.execute("SELECT COUNT(*) FROM work54 WHERE status='reserved'").fetchone()[0]==0,'unresolved reservation')
        t=ledger.totals(db)
        require(t['primary_updates']<MAX_UPDATES and t['reserved_positions']<MAX_POSITIONS and t['reserved_cpu_seconds']+cpu<=MAX_CPU,'budget exhausted')
        ticket=uuid.uuid4().hex
        db.execute("INSERT INTO work54(ticket,arm,kind,updates,positions,cpu,status) VALUES(?,'small-bytes','inference',0,0,?,'reserved')",(ticket,cpu))
        return ticket
def run_probe(ledger,n,precision,mode,output):
    require(n in (256,512,1024) and precision in ('fp32','stored','native') and mode in ('full','cache'),'fixed probe only')
    output=pathlib.Path(output);require(not output.exists(),'new output required')
    ticket=reserve_inference(ledger,60)
    proc=None
    def setup():resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    try:
        proc=subprocess.Popen([sys.executable,str(pathlib.Path(__file__).with_name('infer57.py')),'--probe',str(n),precision,mode,str(output)],start_new_session=True,preexec_fn=setup)
        end=time.monotonic()+100;timeout=False
        while True:
            pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
            if pid:break
            if time.monotonic()>=end:
                timeout=True;os.killpg(proc.pid,signal.SIGKILL);pid,status,usage=os.wait4(proc.pid,0);break
            time.sleep(.02)
        proc.returncode=os.waitstatus_to_exitcode(status)
        cpu=usage.ru_utime+usage.ru_stime
        ledger.finish(ticket,0,0,cpu,success=proc.returncode==0 and not timeout)
        require(output.is_file(),'missing probe result')
        return cpu
    except BaseException:
        if proc is not None and proc.returncode is None:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            try:os.waitpid(proc.pid,0)
            except ChildProcessError:pass
        if ledger.snapshot()['pending']:ledger.abandon(ticket)
        raise
def authorize_real_training(*args,**kwargs):
    raise PermissionError('F57: independent source/evaluation approval and qualified real executor absent')
