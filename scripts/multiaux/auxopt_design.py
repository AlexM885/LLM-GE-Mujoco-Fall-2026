"""Screen design: per job 10 weight vectors (one per inner seed). Seeded, written before any screen run."""
import json,numpy as np
T=["upright","height_margin","forward_speed","leg_alternation","steady_pitch","speed_high","stride_open"]
P=dict(upright=.45,height_margin=.45,forward_speed=.45,leg_alternation=.2,steady_pitch=.3,speed_high=.45,stride_open=.45)
RANGE=dict(pbrs=(3.0,100.0),bonus=(0.1,3.0))
rng=np.random.default_rng(20261113); jobs={}
for mode in ("pbrs","bonus"):
    lo,hi=RANGE[mode]
    for outer in (10,20):
        for rep in range(4):
            W=[]
            for i in range(10):
                while True:
                    on=[t for t in T if rng.random()<P[t]]
                    if on: break
                W.append({t:(round(float(np.exp(rng.uniform(np.log(lo),np.log(hi)))),3) if t in on else 0.0) for t in T})
            jobs[f"{mode}{rep}_s{outer}"]=dict(mode=mode,outer=outer,weights=W)
json.dump(jobs,open('design.json','w'),indent=1)
with open('submit_screen.sh','w') as f:
    f.write('set -e\nexport MULTIAUX_ROOT=/storage/ice1/5/8/nsani3/multiaux\ncd $MULTIAUX_ROOT/repo && source scripts/multiaux/common.sh\nexport NUM_SEEDS=10 MAX_STEPS=300000 EVAL_INTERVAL=25000\n')
    for name,j in jobs.items():
        arm=name.split('_')[0]
        f.write(f"MODE={j['mode']} ma_submit_arm auxopt {arm} {j['outer']} sota/XQC/aux_libraries/hand_walker2d_v2.json '{json.dumps(j['weights'])}'\n")
print(len(jobs)); print({t:sum(w[t]>0 for j in jobs.values() for w in j['weights']) for t in T})
