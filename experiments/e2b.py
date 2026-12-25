"""S2/S3 with shared iid projected updates. Execute with assertions enabled."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import sqrt, log
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __debug__:
    raise RuntimeError("Assertions required")
out=Path(__file__).resolve().parent/'results'
out.mkdir(exist_ok=True)
methods=['mean','square','absolute']
budgets=[32,256,2048,262144]
K=F(3,2)
cases={}
for label,x,y in [('negative',.25,.25),('positive',.8125,.5),('zero',.75,.5),
                  ('nearzero',.751,.5),('saturated',8,4),('small',.01,.01)]:
    x,y=F(str(x)),F(str(y))
    cases[label]=(x/(x+F(1,8)),y/(y+F(1,8)))
for base,delta in product([-500,0],[-20,-1,0,1,20]):
    L=F(base+delta,1000)
    v=(max(0,-L/K)+min(1,(1-L)/K))/2
    cases[f'lambda_{float(L):+.3f}']=(L+K*v,v)

def sign(x):
    return 1 if x>1e-12 else -1 if x< -1e-12 else 0

def s2(L,a):
    # Exact rational endpoint test for point/box. Sampling radii are conservative floats.
    if L+a<=-K or L-a>=1:
        return 0
    return 1 if L-a>=0 else -1 if L+a<=-F(1,2) else 0

def recover_gaps(values):
    """Invert the observed support of exact, deterministic G=2 updates."""
    positive = max(values, default=0)
    negative = min(values, default=0)
    if not negative < 0 < positive:
        return None
    def invert(magnitude):
        amplitude = 2*magnitude
        assert 0 < amplitude < 1
        return 2*F(1,16)*amplitude/(1-amplitude)
    return invert(positive), invert(-negative)

def reports(i,u,v):
    # Probabilities of positive and negative observations are 1/5 and 3/10.
    def moments(pos,neg):
        return ((pos*u-neg*v)/2,(pos*u*u+neg*v*v)/4,(pos*u+neg*v)/2)
    truth=moments(F(1,5),F(3,10))
    yield 'exact',0,0,truth,(F(0),)*3,1,None,None
    for tau in [F(1,10**7),F(1,10000),F(1,100)]:
        for j,corner in enumerate(product([-1,1],repeat=3)):
            yield 'box',float(tau),j,tuple(x+t*tau for x,t in zip(truth,corner)),(tau,)*3,1,None,None
    for n in budgets:
        rng=np.random.Generator(np.random.PCG64([5200,i,n]))
        rad=tuple(r*sqrt(log(120)/(2*n)) for r in (1,.25,.5))
        for j,(p,m,z) in enumerate(rng.multinomial(n,[.2,.3,.5],size=200)):
            obs=moments(F(int(p),n),F(int(m),n))
            covered=int(all(abs(x-y)<=r for x,y,r in zip(truth,obs,rad)))
            yield 'sample',n,j,obs,rad,covered,p,m

def solve(method,L,M,A,a,c,d):
    valid=-K<L<1
    point=s2(L,0)
    fallback=s2(L,a)
    if method=='mean':
        return not valid,point,0,fallback,None,None
    if method=='square':
        lo,hi=max(0,-L/K),min(1,(1-L)/K)
        def f(t):
            return (L+K*t)**2+K*t*t
        valid=valid and f(lo)<M<f(hi)
        if valid:
            D=sqrt(((1+K)*M-L*L)/K)
            U,V=(float(L)+1.5*D)/2.5,(D-float(L))/2.5
        bound=1.5*float(a)+.25*float(c)
    else:
        U,V=(A+L)/2,(A-L)/3
        valid=valid and 0<U<1 and 0<V<1
        bound=1.25*float(a)+(5/12)*float(d)
    if not valid:
        return True,0,0,fallback,None,bound
    N=float(L)+.5*float(U)*float(V)
    point=sign(N)
    cert=point if abs(N)>bound+1e-12 else 0
    return False,point,cert,cert or fallback,N,bound

def write(name,rows):
    with (out/f'e2b_{name}.csv').open('w',encoding='utf-8',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

rows=[]
direct=[]
for i,(case,(u,v)) in enumerate(cases.items()):
    x,y=u/(8*(1-u)),v/(8*(1-v))
    truth=sign(float(x-K*y)/10)
    lam=u-K*v
    for mode,budget,j,obs,radii,covered,pos,neg in reports(i,u,v):
        if mode=='sample':
            # Multinomial counts are a compressed sample. Expose only observed
            # nonzero values, never the unobserved support or counts, to recovery.
            sample = {value:int(count) for value,count in ((u/2,pos),(-v/2,neg)) if count}
            assert sum(value*count for value,count in sample.items())/F(budget)==obs[0]
            gaps = recover_gaps(tuple(sample))
            assert (gaps is not None)==bool(pos and neg)
            direction = None
            if gaps is not None:
                slope = gaps[0]-K*gaps[1]
                direction = int(slope>0)-int(slope<0)
                assert gaps==(x,y) and direction==truth
            direct.append(dict(case=case,index=i,budget=budget,rep=j,
                positive_value=max(sample) if pos else None,
                negative_value=min(sample) if neg else None,
                gap1=gaps[0] if gaps else None,gap2=gaps[1] if gaps else None,
                truth=truth,direction=direction,abstain=int(gaps is None)))
        L,M,A=(o*t for o,t in zip(obs,(10,20,10)))
        a,c,d=(r*t for r,t in zip(radii,(10,20,10)))
        for method in methods:
            invalid,point,s3,cert,num,bound=solve(method,L,M,A,a,c,d)
            assert not covered or (cert in (0,truth) and s3 in (0,truth))
            if mode=='exact' and method!='mean':
                assert point==cert==truth and not invalid
            rows.append(dict(case=case,index=i,x=float(x),y=float(y),truth=truth,
                saturation_gap=float(1-max(u,v)),threshold_distance=float(min(abs(lam),abs(lam+F(1,2)))),
                lambda_true=float(lam),mode=mode,budget=budget,rep=j,pos=pos,neg=neg,
                mu=float(obs[0]),m2=float(obs[1]),absolute=float(obs[2]),
                a=float(a),c=float(c),d=float(d),covered=covered,method=method,
                numerator=num,bound=bound,invalid=int(invalid),point=point,s3=s3,cert=cert,
                point_correct=int(point!=0 and point==truth),point_wrong=int(point*truth<0),
                point_zero_error=int(truth==0 and point!=0),point_abstain=int(point==0),
                s3_called=int(s3!=0),cert_called=int(cert!=0),cert_abstain=int(cert==0),
                cert_wrong=int(cert*truth<0),cert_zero_error=int(truth==0 and cert!=0)))
write('raw',rows)
assert len(direct)==16*200*len(budgets)
write('direct',direct)
for n in budgets:
    trials = [r for r in direct if r['budget']==n]
    signed = sum(r['direction'] in (-1,1) for r in trials)
    stationary = sum(r['direction']==0 for r in trials)
    abstain = sum(r['abstain'] for r in trials)
    wrong = sum(not r['abstain'] and r['direction']!=r['truth'] for r in trials)
    assert signed+stationary+abstain==len(trials)==3200 and not wrong
    print(n,'direct: nonzero, zero, abstain, error',signed,stationary,abstain,wrong)
groups=defaultdict(list)
with (out/'e2b_raw.csv').open(encoding='utf-8') as f:
    for row in csv.DictReader(f):
        for label in (row['case'],'ALL'):
            groups[label,row['mode'],row['budget'],row['method']].append(row)
assert len(rows)==16*(25+800)*3
summary=[]
for (label,mode,budget,method),data in groups.items():
    n=len(data)
    r=dict(case=label,mode=mode,budget=budget,method=method,trials=n)
    for field in ('covered','invalid','point_correct','point_wrong','point_zero_error','point_abstain',
                  's3_called','cert_called','cert_abstain','cert_wrong','cert_zero_error'):
        r[field]=sum(int(e[field]) for e in data)
        r[field+'_rate']=r[field]/n
    assert sum(r[key] for key in ('point_correct','point_wrong','point_zero_error','point_abstain'))==n
    assert r['cert_called']+r['cert_abstain']==n
    if label=='ALL' and mode=='sample':
        print(budget,method,n,*(r[key] for key in ('covered','invalid','point_correct','point_wrong',
                    'point_zero_error','point_abstain','s3_called','cert_called','cert_wrong','cert_zero_error')))
    summary.append(r)
write('summary',summary)

fig,axes=plt.subplots(1,3,figsize=(10.8,3.7),sharey=True)
for ax,field,title in zip(axes,['point_correct','invalid','cert_called'],
                          ['Correct point direction','Infeasible point report','Certified direction']):
    for m,label,color,marker in zip(methods,['Mean alone','Mean + second moment','Mean + absolute moment'],
                                    ['#344563','#087E8B','#C25319'],['o','s','^']):
        vals=[100*r[field+'_rate'] for r in summary if r['method']==m and r['mode']=='sample' and r['case']=='ALL']
        ax.plot(range(4),vals,marker=marker,color=color,lw=2,label=label,ms=6)
    ax.set_title(title,fontsize=11,fontweight='bold',pad=10)
    ax.set_xticks(range(4),['32','256','2,048','262,144'])
    ax.set_ylim(-4,104)
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',alpha=.25)
    ax.tick_params(length=0,pad=6,labelsize=9)
axes[0].set_ylabel('Share of all trials (%)')
fig.subplots_adjust(left=.07,right=.975,wspace=.15,bottom=.32,top=.85)
fig.text(.5,.16,'Independent groups per trial  ·  16 settings × 200 trials per budget',ha='center',fontsize=10)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
for ext in ('png','pdf'):
    fig.savefig(out/f'e2b_sampling.{ext}',dpi=180)

