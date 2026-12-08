"""Prepare fixed observations, run the original optimizer and audit native MOOSE output."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / '20261117_no_regularization'
sys.path.insert(0, str(BASE))
import suite
import numpy as np
import pandas as pd

CLEAN = BASE / 'runs/three_layer/clean_no_reg'
OLD = BASE / 'runs/three_layer/rfsdss_10pct_no_reg'
GEN = suite.OLD / 'perm5layer_100_v4strain_rfsdss/noise_adding'
sys.path.insert(0, str(GEN))
import add_noise_rfsdss as generator

def readj(p):
    return json.loads(p.read_text())

def arrays(p):
    with np.load(p) as f:
        return tuple(f[k] for k in ('time', 'y', 'strain'))

def rms(x):
    return float(np.sqrt(np.mean(x*x)))

def prepare():
    cfg = readj(CLEAN/'config.json')
    cfg.update(name=HERE.name, observation='observations.npz; signed synthetic RFS-DSS instrument-like noise on native three-layer clean data')
    suite.save(HERE/'config.json', cfg)
    t,y,d = arrays(CLEAN/'observations.npz')
    for a,b in zip((t,y,d), arrays(BASE/'shared_truth/prediction.npz')):
        np.testing.assert_array_equal(a,b)
    assert t[0]==0 and np.all(np.diff(t)>0) and np.all(np.diff(y)>0) and d.shape==(130,500)
    anchor = float(np.median(np.max(abs(d[t>0]), axis=0)))
    seed = 20260713
    frac = 0.10
    model = dict(classification='Synthetic RFS-DSS instrument-like noise; uncalibrated single realization',
        source_assessment='noise_sources.md', generator=str(GEN/'add_noise_rfsdss.py'),
        generator_sha256=suite.digest(GEN/'add_noise_rfsdss.py'), baseline=str(CLEAN/'observations.npz'),
        baseline_sha256=suite.digest(CLEAN/'observations.npz'), generator_numpy_version=np.__version__,
        seed=seed, rng='numpy default_rng PCG64; identical draw order to archived 10% case',
        floor_fraction=frac, reference_definition='median_y(max_{t>0}|clean strain|)',reference_strain=anchor,
        floor_nominal_strain=frac*anchor, floor_law='Independent per-channel multiplier exp(N(0,0.4^2)), clipped to [0.4,3]; iid standard Gaussian samples scaled by channel floor',
        drift='3 harmonics of normalized physical time, independent random normal coefficients and uniform phases per channel; each series scaled to population SD 0.75*floor_nominal',
        common='2 harmonics with same construction; single series of SD 0.50*floor_nominal shared verbatim across channels',
        spike_amplitude='random equiprobable sign * (1+Exp(mean=1)) * 7.5*floor_nominal',
        spike_probability='min(0.25,0.012*abs(d0)/mean(abs(d0))); mean over complete native grid including t=0 as in old generator; independent Bernoulli draws',
        spatial_multiplier=1, temporal_convention='Generate all native samples including t=0 as in original; fit and report only t>0',
        drift_std_strain=.75*frac*anchor,common_std_strain=.50*frac*anchor,spike_scale_strain=7.5*frac*anchor,
        optimization='Inherited suite.Experiment.run, L-BFGS-B maxls=20. Input-exact completed initial MOOSE predictions may be copied before fitting. Fresh data objective for every parameter vector.',
        template=str(suite.TEMPLATE),template_sha256=suite.digest(suite.TEMPLATE),suite_sha256=suite.digest(BASE/'suite.py'),exe=str(suite.EXE),exe_sha256=suite.digest(suite.EXE))
    suite.save(HERE/'noise_parameters.json',model)
    p = np.minimum(.25,.012*abs(d)/np.mean(abs(d)))
    noise,g = generator.build_noise(d,t,y,p,anchor,frac,seed)
    shutil.copyfile(CLEAN/'observations.npz', HERE/'clean_d0.npz')
    np.savez_compressed(HERE/'noise_components.npz',time=t,y=y,noise=noise,white=g['white'],
        drift=g['drift'],common=g['common'][:,None],spikes=g['spikes'],spike_mask=g['spike_mask'],
        spike_probability=p,floor_c=g['floor_c'])
    np.savez_compressed(HERE/'observations.npz',time=t,y=y,strain=d+noise)

def run():
    assert readj(HERE/'noise_parameters.json')['baseline_sha256']==suite.digest(HERE/'clean_d0.npz')
    parity_path=HERE/'mpi_parity/comparison.json'
    if parity_path.exists() and readj(parity_path)['passed']:
        suite.RANKS=1
    # Reuse only exact-input physical forward arrays, with objectives recomputed locally.
    execute = suite.execute
    def cached_execute(folder, input_text):
        src=CLEAN/'evaluations'/folder.name
        if not (folder/'COMPLETE').exists() and (src/'COMPLETE').exists() and (src/'forward.i').read_text()==input_text:
            assert 'Finished Executing' in (src/'forward.log').read_text()
            folder.mkdir(parents=True,exist_ok=True)
            for k in ['forward.i','check.log','forward.log','forward.csv','prediction.npz','COMPLETE']:
                shutil.copyfile(src/k,folder/k)
            suite.save(folder/'cache_source.json',dict(source=str(src),prediction_sha256=suite.digest(src/'prediction.npz')))
        return execute(folder,input_text)
    suite.execute=cached_execute
    suite.load_observation=lambda cfg: arrays(HERE/'observations.npz')
    suite.Experiment(HERE).run()

def verify():
    t,y,d=arrays(HERE/'clean_d0.npz')
    predpath=HERE/'prediction_final.npz'
    result=readj(HERE/'result.json')
    final=Path(result['final_forward'])
    assert final.parent==HERE/'evaluations' and (final/'COMPLETE').is_file()
    assert result['success'] and result['n_optimized']==3 and result['beta']==result['regularization']==0
    assert 'CONVERGENCE' in (HERE/'COMPLETE').read_text() and all(v['passed'] for v in readj(HERE/'gradient_check.json'))
    assert (final/'forward.i').read_text()==suite.three_layer_input(result['theta_log10_Kxx'],0)
    assert 'Finished Executing' in (final/'forward.log').read_text()
    np.testing.assert_array_equal(pd.read_csv(final/'forward.csv')['time'],t)
    assert suite.digest(predpath)==suite.digest(final/'prediction.npz')
    def aligned(p):
        tt,yy,s=arrays(p)
        np.testing.assert_array_equal(tt,t)
        np.testing.assert_array_equal(yy,y)
        assert s.shape==(len(t),len(y)) and np.isfinite(s).all()
        return s
    pred=aligned(predpath)
    raw=Path(readj(final/'cache_source.json')['source']) if (final/'cache_source.json').exists() else final
    files=sorted(raw.glob('forward_observation_strain_*.csv'))
    assert len(files)==len(t)
    for i,f in enumerate(files):
        frame=pd.read_csv(f)
        assert int(f.stem.split('_')[-1])==i
        np.testing.assert_array_equal(frame.y,y)
        np.testing.assert_array_equal(frame.strain_yy,pred[i])
    obs=aligned(HERE/'observations.npz')
    a=t>0
    with np.load(HERE/'noise_components.npz') as g:
        np.testing.assert_array_equal(g['time'],t)
        np.testing.assert_array_equal(g['y'],y)
        noise=g['noise']
        np.testing.assert_array_equal(noise,g['white']+g['drift']+g['common']+g['spikes'])
        np.testing.assert_array_equal(obs,d+noise)
        spike=g['spike_mask']
    np.testing.assert_allclose(result['data_objective'],.5*np.sum((pred[a]-obs[a])**2),rtol=1e-13,atol=0)
    # Replay the old generator to recover its latent binary mask. Test the entire
    # reconstructed added field against the actual archived fit observations.
    table=pd.read_csv(GEN.parent/'data/obs_strain_yy.csv').pivot(index='measurement_time',columns='measurement_ycoord',values='measurement_values').sort_index().sort_index(axis=1)
    old=table.to_numpy()
    ot,oy=table.index.to_numpy(),table.columns.to_numpy()
    np.testing.assert_allclose(ot,t,atol=1e-8,rtol=0)
    np.testing.assert_allclose(oy,y,atol=1e-8,rtol=0)
    p,spatial=generator.spike_probability(old,oy)
    m=readj(HERE/'noise_parameters.json')
    on,og=generator.build_noise(old,ot,oy,p,m['reference_strain'],.1,m['seed'])
    actual_old=aligned(OLD/'observations.npz')-d
    np.testing.assert_allclose(on,actual_old,atol=1e-13,rtol=1e-8)
    def region(mask,n,s,prob):
        observed=s[a][:,mask]
        return dict(channels=int(mask.sum()),samples=observed.size,noise_rms_microstrain=rms(n[a][:,mask])*1e6,
                    spike_count=int(observed.sum()),spike_rate=float(observed.mean()),mean_probability=float(prob[a][:,mask].mean()))
    with np.load(HERE/'noise_components.npz') as g:
        for k in ['white','drift','common']:
            np.testing.assert_allclose(og[k].squeeze(),g[k].squeeze(),atol=1e-15,rtol=1e-10)
        regions={key:dict(current=region(mask,noise,spike,g['spike_probability']),archived=region(mask,actual_old,og['spike_mask'],p))
            for key,mask in [('all',y==y),('central',abs(y)<=5),('outer',abs(y)>=15)]}
    r=m['reference_strain']
    metrics=dict(fit_samples=int(a.sum()*len(y)),time_count=int(a.sum()),weighting='equal native channel-time pairs, time>0',
        reference_microstrain=r*1e6,nominal_floor_microstrain=.10*r*1e6,
        noise_rms_microstrain=rms(noise[a])*1e6,noise_rms_over_reference=rms(noise[a])/r,
        prediction_minus_d0_rms_microstrain=rms(pred[a]-d[a])*1e6,
        prediction_minus_observation_rms_microstrain=rms(pred[a]-obs[a])*1e6,Kxx_m2=result['Kxx_m2'],
        regions=regions,old_noise_replay_max_abs_error_strain=float(np.max(abs(on-actual_old))),
        audit='Final input, full native raw MOOSE output, convergence, scalar objective, coordinates, noise sum and old noise replay verified.')
    suite.save(HERE/'metrics.json',metrics)
    return metrics

if __name__=='__main__':
    if sys.argv[1]=='prepare': prepare()
    elif sys.argv[1]=='run': run(); verify()
    elif sys.argv[1]=='verify': print(json.dumps(verify(),indent=2))
