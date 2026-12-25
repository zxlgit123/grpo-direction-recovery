"""E1. Deterministic alignment scan and independent sequence checks."""
import csv
from collections import Counter, defaultdict
from itertools import product
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
ZERO = 1e-12
ANGLES = np.arange(0,181,5)
WEIGHTS = np.arange(1,10)/10
THETA = np.array([[0.,0.],[1.,-.5]])
GROUPS = (2,3,4,5,6,8)
EPS = (0.,.001,.0625,.5)
N = 20000


def save(name, columns, rows):
    with (OUT / ("e1_"+name+".csv")).open("w", newline="", encoding="utf8") as file:
        w = csv.writer(file)
        w.writerow(columns.split())
        w.writerows(rows)


def geometry(angle):
    a = np.deg2rad(angle)
    return np.array([[1.,0.],[np.cos(a),0 if angle in (0,180) else np.sin(a)]])


def coeff(p, delta, size, eps):
    val = 0.
    for k in range(1,size):
        t = np.sqrt(k*(size-k))/size
        val += comb(size,k)*p**k*(1-p)**(size-k)*t*t*delta/(eps+t*delta)
    return val


def scan():
    for h,scale,j,g,e,angle in product(range(2),("fixed","bounded"),range(-4,5),GROUPS,EPS,ANGLES):
        b = geometry(angle)
        p = 1/(1+np.exp(-b@THETA[h]))
        delta = np.array([2.**j,1.])
        if scale=="bounded":
            delta /= delta.max()
        rho = np.column_stack([WEIGHTS,1-WEIGHTS])
        a = rho*p*(1-p)*delta
        w = rho*coeff(p,delta,g,e)
        grad,field = a@b,w@b
        if h==0 and e==0:
            np.testing.assert_allclose(field,(rho@b)*coeff(.5,1.,g,0.),atol=1e-10,rtol=0)
        if j==0 and g<4:
            np.testing.assert_allclose(field,grad*coeff(.5,1.,g,e)*4,atol=1e-10,rtol=0)
        if angle<180:
            assert np.all(grad@b.sum(axis=0)>0)
        alignment = (grad*field).sum(axis=1)
        np.testing.assert_allclose(alignment,(w*a).sum(axis=1)+b[1,0]*(w*a[:,::-1]).sum(axis=1),
                                   atol=1e-10,rtol=0)
        ng,nf = np.linalg.norm(grad,axis=1),np.linalg.norm(field,axis=1)
        for i,r in enumerate(WEIGHTS):
            zg,zf = ng[i]<=ZERO,nf[i]<=ZERO
            cos = ""
            if zg or zf:
                label = "both_zero" if zg and zf else "grad_zero" if zg else "update_zero"
            else:
                cos = float(np.clip(alignment[i]/(ng[i]*nf[i]),-1,1))
                label = "orthogonal" if abs(cos)<=ZERO else "ascent" if cos>0 else "descent"
            universal = ""
            if e==0:
                universal = int(not zf and np.min(b@field[i])>=-ZERO)
                assert not universal or label=="ascent"
            yield (h,scale,j,g,e,angle,r,*delta,*grad[i],*field[i],alignment[i],cos,label,
                   universal,int(angle<180))


def summary():
    counts = defaultdict(Counter)
    heat = np.full((2,37,9),np.nan)
    with (OUT/"e1_grid.csv").open(encoding="utf8") as file:
        for row in csv.DictReader(file):
            h,s,g,e = int(row["theta_id"]),row["scale"],int(row["G"]),float(row["eps"])
            label = row["label"]
            counts[h,s,g,e][label] += 1
            if h==0 and s=="fixed" and g==4 and row["j"]=="-3" and e in (0,.0625):
                heat[int(e>0),int(row["angle"])//5,round(float(row["rho1"])*10)-1] = float(row["cos"] or "nan")
    labels = "ascent descent orthogonal update_zero grad_zero both_zero"
    assert len(counts)==96 and all(c.total()==2997 for c in counts.values())
    save("summary","theta_id scale G eps n "+labels,
         ((*k,c.total(),*(c[l] for l in labels.split())) for k,c in counts.items()))
    for s in ("fixed","bounded"):
        c=sum((v for k,v in counts.items() if k[1]==s),Counter())
        print(s,c)
    return heat


def direct(x,p,b,d,e):
    r=x*d
    centered=r-r.mean(axis=-1,keepdims=True)
    sd=r.std(axis=-1,keepdims=True)
    z=np.divide(centered,sd+e,out=np.zeros_like(centered),where=sd>0)
    score=x-p
    return (score*z).mean(axis=-1,keepdims=True)*b,(score*r).mean(axis=-1,keepdims=True)*b


def ordered(b,p,d,r,e):
    f=np.zeros(2)
    grad=np.zeros(2)
    for i in range(2):
        for seq in product((0,1),repeat=4):
            x=np.array(seq)
            prob=r[i]*np.prod(np.where(x,p[i],1-p[i]))
            z,pg=direct(x,p[i],b[i],d[i],e)
            grad+=prob*pg
            f+=prob*z
    expected=(r*coeff(p,d,4,e))@b
    raw=(r*p*(1-p)*d)@b
    errors=[np.max(abs(f-expected)),np.max(abs(grad-raw))]
    assert max(errors)<1e-10
    return expected,raw,errors


def checks():
    b=np.array([[1.,0.],[-2.,0.]])
    p=1/(1+np.exp(-b[:,0]*np.log(2)))
    f,grad,errors=ordered(b,p,np.ones(2),np.array([.592,.408]),0.)
    assert f[0]<0<grad[0]
    print("Equal-gap reversal",f[0],grad[0])
    save("anchor","F g seq_error_F seq_error_g",[[f[0],grad[0],*errors]])
    rows=[]
    r=np.array([.4,.6])
    for i,(h,a,d1,e) in enumerate(product(range(2),(60,150,180),(1.,.125),(0.,.0625))):
        b=geometry(a)
        p=1/(1+np.exp(-b@THETA[h]))
        d=np.array([d1,1.])
        f,grad,errors=ordered(b,p,d,r,e)
        rng=np.random.Generator(np.random.PCG64(5100+i))
        c=(rng.random(N)>=r[0]).astype(int)
        x=(rng.random((N,4))<p[c,None]).astype(float)
        z,pg=direct(x,p[c,None],b[c],d[c,None],e)
        for method,values,truth in (("F",z,f),("g",pg,grad)):
            for k in (0,1):
                mean=values[:,k].mean()
                se=values[:,k].std(ddof=1)/np.sqrt(N)
                rows.append((5100+i,h,a,d1,e,N,method,k,truth[k],mean,se,mean-truth[k],
                             mean-1.96*se,mean+1.96*se,*errors))
    save("check","seed theta_id angle delta1 eps n method axis exact mean se error low high seq_error_F seq_error_g",rows)
    print("Largest absolute MC error",max(abs(x[11]) for x in rows))


def plot(heat):
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42})
    fig,axs=plt.subplots(1,2,figsize=(9,4.6),sharey=True)
    fig.subplots_adjust(left=.09,bottom=.22,right=.86,wspace=.12,top=.88)
    cmap=plt.get_cmap("RdBu").copy()
    cmap.set_bad("#888888")
    for idx,(ax,e) in enumerate(zip(axs,(0.,.0625))):
        im=ax.pcolormesh(WEIGHTS,ANGLES,heat[idx],vmin=-1,vmax=1,cmap=cmap,shading="nearest")
        r=np.linspace(.05,.95,901)
        a1,a2=r/8,1-r
        w1,w2=r*coeff(.5,.125,4,e),(1-r)*coeff(.5,1.,4,e)
        boundary=-(a1*w1+a2*w2)/(a1*w2+a2*w1)
        ax.plot(r,np.rad2deg(np.arccos(np.where(abs(boundary)<=1,boundary,np.nan))),
                lw=1.6,color="#181818",label="Zero inner product")
        ax.set(xticks=WEIGHTS,yticks=np.arange(0,181,30),xlabel=r"First context weight $\rho_1$",
               title=["(a)  Core-GRPO",r"(b)  Stabilized, $\varepsilon=1/16$"][idx])
        print("Heat grid",idx,"negative",int(np.sum(heat[idx]<-ZERO)),"missing",int(np.isnan(heat[idx]).sum()))
    axs[0].set_ylabel("Feature angle (degrees)")
    fig.colorbar(im,cax=fig.add_axes([.89,.22,.016,.66]),label="Cosine alignment")
    fig.text(.47,.046,"Black curve: zero inner product     |     Gray: undefined cosine     |     G = 4, gaps (1/8, 1), zero logits",ha="center",fontsize=9)
    for ext in ("pdf","png"):
        fig.savefig(OUT/("e1_alignment."+ext),dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    checks()
    save("grid","theta_id scale j G eps angle rho1 delta1 delta2 gx gy Fx Fy dot cos label core_universal common_all_gaps",scan())
    plot(summary())

