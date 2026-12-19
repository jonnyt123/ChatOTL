"""Prefetch the pinned SNLI archive before reservation or read-only scoring."""
from pathlib import Path
import subprocess
import sys
from corpus67 import SNLI_SHA,SNLI_SIZE,SNLI_URL,SNLI_ORIGINAL,filehash,require

# Read only the archive at a fixed public commit. The original Stanford
# size and SHA-256 must match before any contents are opened.
URLS = ('https://raw.githubusercontent.com/vanh17/snli-classifier/'
        'aa505025c7204fb5bdb77e9d9a86c5dd211c7d16/data/snli_1.0.zip',
        SNLI_URL,SNLI_ORIGINAL)


def fetch(folder):
    dest = Path(folder)/'snli.zip'
    tmp = dest.with_suffix('.partial')
    for attempt in range(2):
        for url in URLS:
            try:
                subprocess.run(['curl','-4','-fsSL','--proto','=https','--connect-timeout','12',
                                '--max-time','90','--max-filesize',str(SNLI_SIZE),
                                '--output',str(tmp),url],check=True)
                print('F87_ARCHIVE',tmp.stat().st_size,filehash(tmp),flush=True)
                require(tmp.stat().st_size==SNLI_SIZE and filehash(tmp)==SNLI_SHA,'archive integrity')
                tmp.replace(dest)
                print('F87_SOURCE',url,SNLI_SHA,flush=True)
                return
            except subprocess.CalledProcessError:
                print('F87_UNAVAILABLE',attempt,url,flush=True)
            finally:
                tmp.unlink(missing_ok=True)
    raise OSError('SNLI sources unavailable')


if __name__=='__main__':
    fetch(sys.argv[1])
