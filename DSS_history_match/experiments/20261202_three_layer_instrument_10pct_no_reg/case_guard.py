"""Apply one project budget to this inversion and its temporary MPI parity check."""
import json
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'20261117_no_regularization'))
import resource_guard as resource
resource.HERE=here

class CaseGuard(resource.Guard):
    def enforce_affinity(self,processes,cores):
        # Keep the single-rank parity solve off MPI spin-wait cores while it runs.
        cpus=super().enforce_affinity(processes,cores)
        parity_root=getattr(self,'parity_root',None)
        if parity_root is None or len(cpus)<2:
            return cpus
        try:
            parity_pids={parity_root.pid,*(p.pid for p in parity_root.children(recursive=True))}
        except resource.psutil.NoSuchProcess:
            return cpus
        for p in processes:
            selected=cpus[:1] if p.pid in parity_pids else cpus[1:]
            try:
                for thread in p.threads(): resource.os.sched_setaffinity(thread.id,selected)
            except (resource.psutil.NoSuchProcess,ProcessLookupError): pass
        return cpus

    def owned(self):
        policy_path=here/'mpi_parity/resource_policy.json'
        if policy_path.exists():
            p=json.loads(policy_path.read_text())
            root=resource.same_process(p['controller_pid'],p['controller_create_time'],p['uid'])
            self.parity_root=root
            if root is not None and Path(root.cwd())==policy_path.parent:
                for process in [root,*root.children(recursive=True)]:
                    try:
                        if process.uids().real==self.policy['uid']:
                            self.known[process.pid]=process.create_time()
                    except resource.psutil.NoSuchProcess:
                        pass
        return super().owned()

CaseGuard(json.loads((here/'resource_policy.json').read_text())).run()
