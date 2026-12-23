"""Test a structural seven-day filter. No candidate change or test-time update."""
from base import *
from types import SimpleNamespace
from observed import classify
from day_memory import projections,parameters_for
from conditional import observations,forward_input,climate,fit_nuisance
from numpy.polynomial.hermite import hermgauss
import gaussian as gj

IDENTITY=np.eye(2)
TYPES=['pooled_general','shared_general','pooled_additive','smooth_general']


def state_inputs(f,ft,g):
    w=sky.recover(f,ft)
    field=transformed(w,g)
    a,h,ta=field['actual']
    z=field['nwp'][0]
    k=classify(a,h,ta)[0]
    return SimpleNamespace(a=a,z=z,k=k,mask=h)


def training_days():
    d=load_data(START)
    f,ft,g,t,y=arrays(d)
    return state_inputs(f,ft,g)


def coefficients(train,models):
    # Two-parameter, first-order score estimator. Both components are fitted
    # simultaneously. The previous day can have any weather; never cross sites.
    s,M,_,_=projections(train,models)
    assert len(train.k)%3==0
    days=len(train.k)//3
    ix=np.arange(len(train.k))
    result={}
    for key,keep in [('pooled',ix%days>0),('cloud_only',(ix%days>0)&(train.k==1))]:
        i=ix[keep]
        assert np.all(i//days==(i-1)//days)
        information=(M[i]*M[i-1]).sum(0)
        numerator=(s[i]*s[i-1]).sum(0)
        phi=np.linalg.solve(information,numerator)
        assert max(abs(phi))<.95
        result[key]=phi
    return result


def prior(history,models,params,length):
    """Predict the two day effects before reading today's NWP.

    p(h | u) / p(h) is a Gaussian likelihood factor. Use the independent-day
    posterior divided by its N(0,I) prior. No future smoothing.
    """
    scores,M,_,_=projections(history,models)
    s=scores.reshape(-1,7,2)
    M=M.reshape(-1,7,2,2)
    tags=history.k.reshape(-1,7)
    distribution={}
    for key,phi in params.items():
        n=len(s)
        m=np.zeros((n,2))
        V=np.tile(IDENTITY,(n,1,1))
        for j in range(7-length,7):
            J=np.linalg.inv(IDENTITY-M[:,j])
            V0=np.linalg.inv(V)
            V=np.linalg.inv(V0+J-IDENTITY)
            h=(V0@m[:,:,None]+J@s[:,j,:,None])
            m=(V@h)[:,:,0]
            mask=np.ones(n,bool) if j==6 or key=='pooled' else tags[:,j+1]==1
            rho=mask[:,None]*phi
            m=rho*m
            V=IDENTITY+(V-IDENTITY)*rho[:,:,None]*rho[:,None,:]
        assert np.linalg.eigvalsh(V).min()>0
        distribution[key+'_'+str(length)]=(m,V)
    return distribution


def conditional_distribution(theta,z,prior0):
    t,c,o=theta
    p=gj.decode(t,c,o)
    mu,K=gj.kernel(t,c,o)
    B=np.linalg.cholesky([[p['dy'],p['cd']],[p['cd'],p['dz']]])
    m,V=prior0
    diff=B@(V-IDENTITY)@B.T
    shift=m@B.T
    # A change of prior only changes the covariance through constant vectors.
    C=K[:N,N:]
    H=np.linalg.inv(K[N:,N:])
    a=H.sum(1)
    rowsum=C@a
    W=C@H
    prior_var=np.diag(K[:N,:N]-W@C.T)
    dy,dc,dz=diff[:,0,0],diff[:,0,1],diff[:,1,1]
    r=z-mu[N:]-shift[:,1,None]
    gain=(dc[:,None]-dz[:,None]*rowsum)/(1+dz[:,None]*a.sum())
    mean_y=mu[:N]+shift[:,0,None]+r@W.T+gain*(r@a)[:,None]
    # W_new = W + gain a'. Subtract W_new C_new' along the diagonal.
    var_y=prior_var+dy[:,None]-gain*rowsum-dc[:,None]*(rowsum+gain*a.sum())
    # Direct dense check on the first and last case for every prior.
    for j in [0,len(z)-1]:
        new=C+dc[j]
        op=np.linalg.solve(K[N:,N:]+dz[j],new.T)
        np.testing.assert_allclose(mean_y[j],mu[:N]+shift[j,0]+r[j]@op,atol=1.e-9,rtol=0)
        np.testing.assert_allclose(var_y[j],np.diag(K[:N,:N]+dy[j]-new@op),atol=1.e-9,rtol=0)
    return mean_y,var_y


def physical(x,w,nuisance,mu,var,par=None):
    """Conditional GHI and power means by Gaussian quadrature."""
    nodes,weight=hermgauss(32)
    weight=weight/np.sqrt(np.pi)
    low,high,amp=parameters('actual')[0] if par is None else par
    tr=.001*(low+(high-low)*expit(mu[:,:,None]+np.sqrt(2*var[:,:,None])*nodes))
    m=tr@weight
    m2=(tr**2)@weight
    env=w['env']*(1+amp*(w['length'][:,None]-48)/8.4)
    cold=climate(np.ones(len(x.s),int),x.s,w['length'],(x.ft-w['proxy']).mean(1))@nuisance['climate']
    temp=cold[:,None]+sky.TEMP_CYCLE
    a,b,c=np.stack([nuisance['power'][s] for s in x.s]).T[:,:,None]
    pred=env*((a+b*temp)*m+(b*nuisance['thermal']+c*env)*m2)
    return 1000*env*m,pred


def predict(x,train,name,nuisance):
    models=parameters_for(name,'fit')
    coeff=coefficients(train,models)
    w,z=forward_input(x)
    n=len(x.s)
    flat=lambda a:a.reshape(-1,N)
    history=state_inputs(flat(x.hf),flat(x.hft),flat(x.hg))
    dist={'none':(np.zeros((n,2)),np.tile(IDENTITY,(n,1,1)))}
    for length in (1,7):
        dist.update(prior(history,models,coeff,length))
    predicted={}
    for key,state in dist.items():
        mu,var=conditional_distribution(models[1],z,state)
        g,y=physical(x,w,nuisance,mu,var)
        predicted[key]=(mu,g,y)
    return predicted,coeff


def main():
    train=training_days()
    t,x,base,base_g,truth=observations()
    nuisance=fit_nuisance()
    w,z=forward_input(x)
    h=w['env']>.04
    den=1000*(w['env']*(w['length'][:,None]/48)**1.2).sum(1)
    actual=transformed(w,truth.g)['actual'][0]
    summaries=[];details=[];coefs=[]
    rng=np.random.default_rng(RNG_SEED)
    draws=circular_weights(5,1,10000,rng)[:,np.searchsorted(CHECK,t.cut)]
    for name in TYPES:
        predicted,coeff=predict(x,train,name,nuisance)
        for tag,r in coeff.items():
            coefs.append(dict(model=name,training=tag,rho_actual=r[0],rho_extra=r[1]))
        ref=predicted['none']
        for key,(mu,g,y) in predicted.items():
            changes=y-ref[2]
            correction=np.clip(base+changes,0,1)
            u=t.assign(model=name,history=key,latent_err=mean(actual-mu,h),
                energy_err=(truth.g-g).sum(1)/den,power_err=100*(truth.y-y).mean(1),
                power_adjustment=100*changes.mean(1),v2_err=100*(truth.y-correction).mean(1),
                nmae=loss(correction,truth.y),point_gain=loss(base,truth.y)-loss(correction,truth.y))
            if key=='none':baseline=u
            row=dict(model=name,history=key,n=len(u),nmae=u.nmae.mean(),point_gain=u.point_gain.mean(),
                       adjustment_mae=u.power_adjustment.abs().mean())
            for col in ['latent_err','energy_err','power_err','v2_err']:
                a=baseline[col].to_numpy()**2
                reduction=a-u[col].to_numpy()**2
                row[col+'_gain']=reduction.sum()/a.sum()
                row[col+'_lo'],row[col+'_hi']=interval((draws@reduction)/(draws@a))
            summaries.append(row)
            details.append(u)
    print(save(coefs,'filter_fit').round(4).to_string(index=False))
    out=save(summaries,'filter_scores')
    save(pd.concat(details,ignore_index=True),'filter_days')
    print(out[out.model==TYPES[0]].round(6).to_string(index=False))


if __name__=='__main__':main()
