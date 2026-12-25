"""Analytical illustration. No experimental measurements."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent/'results'
out.mkdir(exist_ok=True)
fig,axes=plt.subplots(1,3,figsize=(11,3.55),layout='constrained')
blue='#246497'
red='#af3f37'
green='#007969'
gray='#505c6a'
a,b,c=axes
k=1.5
# lambda = -1/4. Solve u1*u2=1/2.
lo=1/6
hi=5/6
v0=(.25+np.sqrt(.25**2+3))/3
u0=k*v0-.25
assert abs(u0/(1-u0)-k*v0/(1-v0))<1e-12
for left,right,color in [(lo,v0,red),(v0,hi,blue)]:
    v=np.linspace(left,right,120)
    a.plot(k*v-.25,v,lw=3,color=color)
a.scatter([0,1],[lo,hi],facecolors='white',edgecolors=gray,zorder=3)
a.scatter([u0],[v0],color='black',zorder=4,s=24)
a.annotate('Zero gradient',(u0,v0),(.28,.92),arrowprops=dict(arrowstyle='->'),fontsize=9)
a.text(.05,.46,'Negative',color=red)
a.text(.68,.49,'Positive',color=blue)
a.set(xlim=(-.04,1.04),ylim=(-.04,1.04),xlabel=r'$u_1$',ylabel=r'$u_2$',aspect='equal')
a.set_title(r'(a) One fiber, $\lambda=-1/4$',fontsize=11)
t=np.linspace(0,np.pi,300)
b.fill(np.cos(t),np.sin(t),color='#dff3eb')
b.plot(np.cos(t),np.sin(t),color=green)
b.plot(np.cos(t),-np.sin(t),color='#a7b0bc')
b.plot([-1,1],[0,0],ls='--',lw=1,color=gray)
for angle in [25,125,160,90]:
    x,y=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    b.annotate('',(x,y),(0,0),arrowprops=dict(arrowstyle='->',color=green if angle==90 else blue,lw=2))
b.text(.07,.75,r'$v$',color=green)
b.text(0,-.44,r'$v^\top g_i > 0$ for all $i$',ha='center',fontsize=10)
b.set(aspect='equal',xlim=(-1.1,1.1),ylim=(-1.1,1.1))
b.axis('off')
b.set_title('(b) Common strict ascent',fontsize=11)
for x,y,col,label in [(-1.5,-.5,red,'Negative'),(-.5,0,gray,'Ambiguous'),(0,1,blue,'Positive')]:
    c.plot([x,y],[0,0],lw=5,color=col,solid_capstyle='butt')
    c.text((x+y)/2,.16 if col!=gray else -.2,label,color=col,ha='center',fontsize=9)
for x,col,face in [(-1.5,red,'white'),(-.5,red,red),(0,blue,blue),(1,blue,'white')]:
    c.scatter([x],[0],facecolors=face,edgecolors=col,zorder=3,s=56)
c.set(xlim=(-1.65,1.15),ylim=(-.6,.6),xticks=[-1.5,-.5,0,1],yticks=[],xlabel=r'$\lambda$')
c.spines[['top','left','right']].set_visible(False)
c.set_title(r'(c) Sign at $\kappa=3/2$',fontsize=11)
for ext in ['png','pdf']:
    fig.savefig(out/('fig_geometry.'+ext),dpi=145)

