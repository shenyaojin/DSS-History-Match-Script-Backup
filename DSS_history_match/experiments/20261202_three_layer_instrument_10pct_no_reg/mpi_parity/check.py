from pathlib import Path
import os,sys,time,json
import psutil
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
while not (here/'resource_guard_status.json').exists(): time.sleep(1)
from case import suite,CLEAN,readj,arrays,np,rms
suite.RANKS=1
cfg=readj(CLEAN/'config.json')
initial=suite.three_layer_input(cfg['initial'])
t,y,s=suite.execute(here/'initial',initial)
cached=CLEAN/'evaluations/343ca7070bf74125d4ab'
assert (cached/'forward.i').read_text()==initial
rt,ry,rs=arrays(cached/'prediction.npz')
np.testing.assert_array_equal(t,rt)
np.testing.assert_array_equal(y,ry)
diff=s-rs
suite.save(here/'comparison.json',dict(ranks=1,baseline_ranks=10,rms_strain=rms(diff),max_abs_strain=float(abs(diff).max()),passed=bool(abs(diff).max()<1e-13)))
