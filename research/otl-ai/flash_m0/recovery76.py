"""Reject recovery unless both original jobs terminated before optimization."""
import re
import sys
from pathlib import Path
def check(log):
    # Ignore echoed workflow source; demand actual timestamped traceback.
    lines=[re.sub(r'^\d{4}-\d\d-\d\dT\S+Z\s*','',s) for s in log.splitlines()]
    start=[i for i,s in enumerate(lines) if s.strip()=='Traceback (most recent call last):']
    if len(start)!=1:raise ValueError('one terminal traceback required')
    tail='\n'.join(lines[start[0]:])
    for s in ('language76.py", line 43, in main','held,probe,schedules,scope=inputs(source,pin)',
              'language76.py", line 30, in inputs','ValueError: immutable evaluation panel','Process completed with exit code 1'):
        if s not in tail:raise ValueError('missing failure evidence: '+s)
    if any(re.match(r'^F76_RESULT\s',s) for s in lines):raise ValueError('completed training detected')
    return True
if __name__=='__main__':
    for path in sys.argv[1:]:check(Path(path).read_text())
    print('F76_ORIGINAL_ZERO_UPDATE_FAILURES_AUTHENTICATED')
