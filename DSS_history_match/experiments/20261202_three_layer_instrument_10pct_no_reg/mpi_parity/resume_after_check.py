"""After the one-rank compatibility solve, switch only this case to fewer MPI ranks."""
from pathlib import Path
import json,os,psutil,signal,subprocess,sys,time,shutil
here=Path(__file__).resolve().parent.parent
os.chdir(here)
parity=here/'mpi_parity/comparison.json'
while not parity.exists():
    p=json.loads((here/'mpi_parity/resource_policy.json').read_text())
    if not psutil.pid_exists(p['controller_pid']):
        raise RuntimeError('Compatibility check exited without producing comparison.json')
    time.sleep(15)
comparison=json.loads(parity.read_text())
if not comparison['passed']:
    print('Keeping original 10-rank controller; parity check failed',comparison,flush=True)
    sys.exit(0)
policy=json.loads((here/'resource_policy.json').read_text())
root=psutil.Process(policy['controller_pid'])
assert root.create_time()==policy['controller_create_time'] and Path(root.cwd())==here and root.cmdline()[-2:]==['case.py','run']
# Retain the incomplete first trial and the completed initial stencil. Nothing
# from the 20261117 suite is modified or signaled.
processes=[root,*root.children(recursive=True)]
assert all(p.uids().real==os.getuid() and Path(p.cwd()).is_relative_to(here) for p in processes)
(here/'resource_guard.stop').touch()
while (here/'resource_guard.lock').exists(): time.sleep(.2)
for p in processes:
    try:p.terminate()
    except psutil.NoSuchProcess:pass
gone,alive=psutil.wait_procs(processes,timeout=10)
for p in alive:
    if p.status()!=psutil.STATUS_ZOMBIE: p.kill()
(here/'resource_guard.stop').unlink()
park=here/'mpi_parity/ten_rank_attempt'
park.mkdir(exist_ok=False)
for p in (here/'evaluations').iterdir():
    if not (p/'COMPLETE').exists():
        shutil.move(str(p),str(park/p.name))
for name in ['evaluations.jsonl','checkpoint.json','gradient_check.json','status.json','resource_policy.json','run.log']:
    p=here/name
    if p.exists(): p.rename(park/name)
record={'method':'Same MOOSE binary, input file, native output, finite differences and L-BFGS-B options. New solves use one MPI rank and one thread to avoid MPI oversubscription while sharing the host.',
        'full_initial_profile_comparison':comparison,'cached_initial_stencils':'Input-exact 10-rank physical predictions with local recomputation of noisy objectives.',
        'retained_partial_trial':str(park)}
(here/'execution_settings.json').write_text(json.dumps(record,indent=2)+'\n')
print('Restarting from same initial vector with fixed observations',flush=True)
subprocess.run([sys.executable,'-Bu','launch.py'],check=True)
