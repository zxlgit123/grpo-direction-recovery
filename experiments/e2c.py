"""Compare discrete queries, full coefficient response, and bounded S4 fits."""
import csv
from pathlib import Path
from math import comb, prod, sqrt
from itertools import product
import numpy as np
from scipy.optimize import brentq, least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'results'
out.mkdir(exist_ok=True)
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def levels(g):
    return np.array([sqrt(i*(g-i))/g for i in range(1,g//2+1)])

def matrix(g):
    ps=[.25,.5] if g<6 else [.1,.25,.5]
    def mass(p,i):
        return comb(g,i)*p**i*(1-p)**(g-i)
    return np.array([[mass(p,j)+(mass(p,g-j) if j*2<g else 0)
                      for j in range(1,g//2+1)] for p in ps])*levels(g)**2

def H(g,x,y,r=.6,e=1/16):
    t=levels(g)
    return r*x/(e+t*x)-(1-r)*y/(e+t*y)

def collision(g):
    a,b=levels(g)
    d=b/a-1
    r=1.5
    delta=min((r-1)/(8*r),1/(2*r))
    u,v=1-delta,1-delta**2
    U,V=1+d*u,1+d*v
    w=(v-u)*(U+V)/(r*V-U)
    return np.array([z/(1-z)/(16*a) for z in (u,v,u-w,v-r*w)])
def compare(label,g,pair,r):
    x,y,X,Y=pair
    diff=H(g,x,y,r)-H(g,X,Y,r)
    q=matrix(g)@diff
    c1,c2=r*x-(1-r)*y,r*X-(1-r)*Y
    assert c1*c2<0 and min(pair)>0
    return dict(origin=label,G=g,rho1=r,x=x,y=y,X=X,Y=Y,slope1=c1,slope2=c2,
                single=abs(q[-1]),multi=max(abs(q)),layers=max(abs(diff)))

pairs=[]
for source in (4,5):
    for g in (4,5,6):
        row=compare(source,g,collision(source),.6)
        if source==g:
            assert row['layers']<1e-12
        else:
            assert row['multi']>1e-12
        pairs.append(row)
def single(x,y):
    return matrix(6)[-1]@H(6,x,y,.4)
pair=[]
for y in (.98,1.02):
    x=brentq(lambda x:single(x,y)-single(1.5,1),.001,100,xtol=1e-14)
    pair.extend((x,y))
row=compare('single',6,pair,.4)
assert row['single']<1e-12 and row['multi']>1e-12
pairs.append(row)
save('e2c_pairs',pairs)

M=matrix(6)
t=levels(6)
C=sum(abs(prod(z/(z-s) for z in t if z!=s))*(1+s)**4*sum(abs(row))
      for s,row in zip(t,np.linalg.inv(M)))
assert np.isclose(C,93679.16636766496)
def P(x,y):
    return M@H(6,x,y,.4,1)
def fit(obs):
    sol=least_squares(lambda xy:1e4*(P(*xy)-obs),[.5,.5],
                      bounds=(1e-12,1.),ftol=1e-13,xtol=1e-13,gtol=1e-13)
    assert sol.success
    x,y=sol.x
    return x,y,max(abs(P(x,y)-obs))
fits=[]
for tau in (0,1e-7,1e-5):
    for signs in (product((-1,1),repeat=3) if tau else [(0,)*3]):
        obs=P(.9,.2)+tau*np.array(signs)
        x,y,eta=fit(obs)
        D=.4*x-.6*y
        bound=C*(tau+eta)
        assert abs(D-.24)<=bound+1e-10
        fits.append(dict(tau=tau,signs=str(signs),x=x,y=y,eta=eta,D=D,error=abs(D-.24),
                         C=C,bound=bound,cert=int(abs(D)>bound+1e-10)))
save('e2c_fit',fits)
attack=[]
for T in (1,10,100,1000,10000):
    # A Bernstein weighted average is bounded by its largest coefficient.
    upper=max(abs(t*t*(H(6,3*T,T,.4,1)-H(6,.75*T,T,.4,1))))
    lower=max(abs(P(3*T,T)-P(.75*T,T)))
    assert 0<lower<=upper<=.4/T
    attack.append(dict(T=T,slope1=.6*T,slope2=-.3*T,observed=lower,coeff=upper,bound=.4/T))
save('e2c_attack',attack)
fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
for i,tau in enumerate((1e-7,1e-5)):
    subset=[r for r in fits if r['tau']==tau]
    for key,offset,color in [('error',-.08,'#147d75'),('bound',.08,'#ad5121')]:
        axes[0].scatter([i+offset]*8,[r[key] for r in subset],label=key if not i else None,
                        color=color,alpha=.7,s=22)
axes[0].set(yscale='log',xticks=[0,1],xticklabels=['1e-7','1e-5'],xlabel='Noise radius',
            ylabel='Absolute slope error',title='Bounded gaps, eight perturbations')
axes[0].legend()
for k,label in [('observed','Three-query lower bound'),('bound','Uniform upper bound')]:
    axes[1].loglog([r['T'] for r in attack],[r[k] for r in attack],'o-',label=label)
axes[1].set(xlabel='Reward scale T',ylabel='Field separation',title='Opposite gradients, unbounded gaps')
axes[1].legend(fontsize=8)
for a in axes:
    a.grid(alpha=.22)
for ext in ('png','pdf'):
    fig.savefig(out/('e2c.'+ext),dpi=170)
print('E2c:',len(pairs),'pair comparisons;',len(fits),'fits;',len(attack),'scales')

