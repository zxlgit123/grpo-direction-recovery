"""S1. Direction recovery at nearly singular feature configurations."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'results'
out.mkdir(exist_ok=True)
eps=1/16
w=np.array([.4,.6])
cases=[(.25,.25),(.8125,.5),(.75,.5),(.751,.5),(8,4)]
rows=[]
def run(kind,param,b):
    B=b.T*w/4
    p=1/(1+np.exp(-b[:,0]))
    D=B if kind=='angle' else np.vstack((B[0],b[:,0]*w*p*(1-p)))
    U,s,V=np.linalg.svd(D,full_matrices=False)
    singular=s[-1]<1e-12
    v=U[:,-1]
    if v[np.argmax(abs(v)>1e-12)]<0:
        v=-v
    for x,y in cases:
        gap=np.array([x,y])
        g=B@gap
        field=D@(gap/(gap+2*eps))
        for tau in (0,1e-7,1e-4,1e-2):
            for sign in ((0,) if tau==0 else (-1,1)):
                row=dict(kind=kind,param=param,x=x,y=y,tau=tau,sign=sign,smin=s[-1],
                         cond=None if singular else s[0]/s[-1],zero=int(np.linalg.norm(g)<=1e-12),
                         rank_loss=int(singular),illegal=None,err=None,point_bad=None,bound=None,cert=0)
                rows.append(row)
                if singular:
                    continue
                obs=field+sign*tau*v
                raw=np.linalg.lstsq(D,obs,rcond=None)[0]
                row['illegal']=int(np.any((raw<=0)|(raw>=1)))
                u=np.clip(raw,0,1)
                h=tau/s[-1]
                assert np.linalg.norm(u-gap/(gap+2*eps))<=h+1e-9
                delta=1-u.max()-h
                if u.max()>=1:
                    continue
                est=B@(2*eps*u/(1-u))
                norm=np.linalg.norm(est)
                row['err']=np.linalg.norm(est-g)
                if not row['zero'] and norm>1e-12:
                    row['point_bad']=int(est@g<=0)
                if delta>0:
                    E=2*eps*np.linalg.norm(B,2)*h/delta**2
                    row['bound']=E
                    assert row['err']<=E+1e-8
                    # A floating-point floor prevents false certification at exact zero.
                    row['cert']=int(norm>E+1e-10)
                    if row['cert']:
                        assert est@g>0 and not row['zero']

for angle in (0,1,5,30,90,150,175,179,180):
    a=np.radians(angle)
    run('angle',angle,np.array([[1.,0.],[np.cos(a),0 if angle in (0,180) else np.sin(a)]]))
for sign in (-1,1):
    for h in (0,-.001,.001,-.01,.01,-.1,.1):
        c=sign*(1+h)
        run('ratio',c,np.array([[1.,0.],[c,0.]]))
def save(name,data):
    with (out/name).open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
save('e2a.csv',rows)
summary=[]
for kind in ('angle','ratio'):
    for tau in (0,1e-7,1e-4,1e-2):
        R=[r for r in rows if r['kind']==kind and r['tau']==tau]
        errors=[r['err'] for r in R if r['err'] is not None]
        summary.append(dict(kind=kind,tau=tau,total=len(R),singular=sum(r['rank_loss'] for r in R),
            illegal=sum(r['illegal'] or 0 for r in R),estimated=len(errors),median_err=np.median(errors),
            max_err=max(errors),nonzero=sum(1-r['zero'] for r in R),
            point_calls=sum(r['point_bad'] is not None for r in R),
            point_bad=sum(r['point_bad'] or 0 for r in R),cert=sum(r['cert'] for r in R)))
save('e2a_summary.csv',summary)
fig,axs=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
R={r['param']:r['smin'] for r in rows if r['kind']=='angle' and not r['rank_loss']}
assert len(R)==7 and 90 in R
axs[0].semilogy(sorted(R),[R[i] for i in sorted(R)],'o-',color='#166e82')
axs[0].set(xlabel='Feature angle (degrees)',xticks=[0,30,60,90,120,150,180])
R={r['param']:r['smin'] for r in rows if r['kind']=='ratio' and not r['rank_loss']}
assert len(R)==12
for sign in (-1,1):
    a=[.001,.01,.1]
    b=[R[sign*(1+i)] for i in a]
    c=[R[sign*(1-i)] for i in a]
    np.testing.assert_allclose(b,[R[-sign*(1+i)] for i in a])
    np.testing.assert_allclose(c,[R[-sign*(1-i)] for i in a])
axs[1].loglog(a,b,'o-',label='|c| > 1')
axs[1].loglog(a,c,'s--',label='|c| < 1',mfc='none')
axs[1].set(xlabel='Distance from equal length (either sign)')
axs[1].legend()
for ax in axs:
    ax.set_ylabel('Smallest singular value')
    ax.grid(alpha=.25)
for ext in ('png','pdf'):
    fig.savefig(out/('e2a.'+ext),dpi=170)
print("E2a cases",len(rows))

