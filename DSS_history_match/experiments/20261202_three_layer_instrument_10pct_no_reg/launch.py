"""Start an independent controller and the project's resource guard in this case."""
import os
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil

here=Path(__file__).resolve().parent
base=here.parent/'20261117_no_regularization'
os.chdir(here)
if __name__=='__main__' and sys.argv[1:] == ['worker']:
    while True:
        status=here/'resource_guard_status.json'
        if status.exists() and json.loads(status.read_text()).get('controller_pid')==os.getpid():
            break
        time.sleep(1)
    os.execv(sys.executable,[sys.executable,'-Bu','case.py','run'])
elif __name__=='__main__':
    if (here/'resource_guard.lock').exists() or (here/'COMPLETE').exists():
        raise RuntimeError('Existing guard or completed case')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TBB_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    job=subprocess.Popen([sys.executable,'-Bu',__file__,'worker'],env=env,start_new_session=True,
        stdin=subprocess.DEVNULL,stdout=open('run.log','ab'),stderr=subprocess.STDOUT)
    policy=json.loads((base/'resource_policy.json').read_text())
    policy['allowed_physical_cpu_representatives']=policy['allowed_physical_cpu_representatives'][:policy['max_our_physical_cores']][::-1]
    policy.update(controller_pid=job.pid,controller_create_time=psutil.Process(job.pid).create_time(),
                  boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),uid=os.getuid())
    (here/'resource_policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    guard=subprocess.Popen([sys.executable,'-Bu','case_guard.py'],
        env=env,start_new_session=True,stdin=subprocess.DEVNULL,stdout=open('guard.log','ab'),stderr=subprocess.STDOUT)
    print('controller',job.pid,'guard',guard.pid)
