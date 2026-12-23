"""Infer the common cloud proxy from two NWP fields. NumPy only.

Let c[j] be the temperature forecast after removing its diurnal harmonic and
daily mean. Fit F[j] = sin(pi*u[j])**e * (a+b*c[j]) in the daylight interval.
The left and right sub-intervals, a and b are estimated for EACH NWP day.
The diagnostic version also estimates e. No measured fields enter this fit.
"""
import numpy as np

HOUR=np.arange(96)
TEMP_CYCLE=5*np.cos(2*np.pi*(HOUR-56)/96)
EXP=1.18

def recover(f,ft,free=False):
    f,ft=np.atleast_2d(f),np.atleast_2d(ft)
    m=f>0
    n=m.sum(1)
    j=HOUR-m.argmax(1)[:,None]
    r=ft-ft.mean(1,keepdims=True)-TEMP_CYCLE
    left=np.full(len(f),.5)
    right=left.copy()
    e=np.full(len(f),1.2 if free else EXP)
    a=f.sum(1)/np.maximum(n*.60,1.)
    b=225*(n/48.)**1.2
    def components():
        length=np.maximum(n-1+left+right,.01)
        u=np.where(m,(j+left[:,None])/length[:,None],.5)
        w=np.sin(np.pi*u)
        E=m*w**e[:,None]
        y=E*(a[:,None]+b[:,None]*r)
        return length,u,w,E,y
    for _ in range(11):
        length,u,w,E,y=components()
        d=(np.pi*e/length)[:,None]*y*np.cos(np.pi*u)/np.maximum(w,1.e-7)
        J=[d*(1-u),-d*u,E,E*r]
        if free:J.append(y*np.log(np.maximum(w,1.e-10)))
        J=np.stack(J,axis=2)
        normal=J.transpose(0,2,1)@J
        normal+=1e-11*np.eye(normal.shape[1])
        step=np.linalg.solve(normal,(J.transpose(0,2,1)@(f-y)[:,:,None]))[:,:,0]
        left=np.clip(left+step[:,0],1.e-5,1.)
        right=np.clip(right+step[:,1],1.e-5,1.)
        a=np.clip(a+step[:,2],1.,1800.)
        b=np.clip(b+step[:,3],5.,900.)
        if free:e=np.clip(e+step[:,4],.8,1.6)
        if np.max(abs(step))<1.e-7:break
    length,u,w,E,y=components()
    rmse=np.sqrt(((y-f)**2).sum(1)/np.maximum(n,1))
    proxy=r+(a/b)[:,None]
    noon=m.argmax(1)-left+.5*length
    return dict(f=f,temp=ft,n=n,left=left,right=right,e=e,a=a,b=b,proxy=proxy,env=E,phase=u,
                length=length,noon=noon,rmse=rmse)

def logit(x,low=.57,high=3.57):
    p=np.clip((x-low)/(high-low),.0005,.9995)
    return np.log(p)-np.log1p(-p)

def weather_features(sky,bounds=(.57,3.57)):
    z=logit(sky['proxy'],*bounds)
    return np.column_stack((z.mean(1),np.log(np.maximum(np.diff(z,axis=1).std(1),1e-6))))

def estimate_bounds(sky,probs):
    """Use only the training portion. Seek stable within-regime increment scales.

    Restrict the search to bounds outside the training path, with a small
    tolerance for rounding. A common scale accounts for the sigmoid saturation
    across high and low intensities.
    """
    raw=sky['proxy']
    p=probs/np.maximum(probs.sum(axis=0),1e-10)
    lo,hi=raw.min(),raw.max()
    span=hi-lo
    def criterion(a,b):
        z=logit(raw,a,b)
        sd=np.log(np.maximum(np.diff(z,axis=1).std(1),1e-8))
        mean=sd@p
        return (p*np.minimum((sd[:,None]-mean)**2,.08)).sum()
    # Coordinate search in gaps from empirical endpoints, in temperature units.
    a,b=lo-.01*span,hi+.01*span
    gaps=span*np.geomspace(.0002,.04,25)
    for _ in range(2):
        a=min(lo-gaps,key=lambda v:criterion(v,b))
        b=min(hi+gaps,key=lambda v:criterion(a,v))
    return float(a),float(b)
