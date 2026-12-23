"""Small neural calibration, one sample per day. Each seed has a fixed budget."""
from common import *
from design import solar,variability,train_pairs
from experiment import Experiment
import torch
from torch import nn
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
SEEDS=(31,67,109)

def tensors(x,bounds=None):
    scale,env,phase,mu=solar(x.f)
    v=variability(x.f)
    h=solar(x.hg)[-1]
    r=variability(x.hg)
    day=np.column_stack([(mu-.5)*4,np.log(.02+v)+2.3,
                     (h[:,-1]-.5)*4,np.log(.025+r[:,-1])+1.5,
                     (h.mean(1)-.5)*4,np.log(.025+r.mean(1))+1.5])
    signal=(x.f/1000/scale[:,None]-mu[:,None]*env)
    if bounds is not None:
        import sky
        summary=sky.weather_features(sky.recover(x.f,x.ft),bounds)
        day=np.column_stack([day,summary[:,0]/2,(summary[:,1]+1.75)*4])
    return [torch.as_tensor(a,dtype=torch.float32) for a in
            (day,signal,env,scale[:,None],mu[:,None])]

class Calibrator(nn.Module):
    def __init__(self,use_conv,day_size=6):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(day_size,20),nn.SiLU(),nn.Linear(20,12),nn.SiLU(),nn.Linear(12,2))
        self.local=None
        if use_conv:
            self.local=nn.Sequential(nn.Conv1d(3,8,5,padding=2),nn.SiLU(),
                                     nn.Conv1d(8,6,3,padding=1),nn.SiLU(),nn.Conv1d(6,1,1))
    def forward(self,day,signal,env,scale,mu):
        par=self.mlp(day)
        base=(mu+.12*par[:,:1])*env
        adjusted=(.45+.24*par[:,1:])*signal
        if self.local is not None:
            local=torch.stack([10*signal,env,day[:,1:2].expand_as(env)],1)
            y=.08*self.local(local)[:,0]
            adjusted=adjusted+(y-((y*env).sum(1)/env.sum(1))[:,None])*env
        return (base+adjusted)*scale

def train_once(tr,target,query,seed,conv):
    torch.manual_seed(seed)
    m=Calibrator(conv,tr[0].shape[1])
    opt=torch.optim.AdamW(m.parameters(),lr=.007,weight_decay=.02)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=56,eta_min=.0005)
    for _ in range(56):
        for idx in torch.randperm(len(target)).split(48):
            pred=m(*(v[idx] for v in tr))
            # Smooth MAE in kW/m², 0.01 kW/m² near-zero transition.
            loss=nn.functional.smooth_l1_loss(pred,target[idx],beta=.01)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        lr.step()
    with torch.no_grad():
        return np.clip(m(*query).numpy().astype(float)*1000,0,1400)

def run(train,x,pairs,with_cloud=False):
    tr,z=train_pairs(train)
    co=physics_fit(train)
    target=torch.tensor(z.g/1000,dtype=torch.float32)
    bounds=None
    if with_cloud:
        import mixture
        bounds=mixture.fit(train)['bounds']
    t,q=tensors(tr,bounds),tensors(x,bounds)
    for conv in (False,True):
        tag='TinyConv' if conv else 'DailyMLP'
        if with_cloud: tag+='_cloud'
        ss=[]
        for seed in SEEDS:
            g=train_once(t,target,q,seed,conv)
            ss.append(g)
            yield f'{tag}_{seed}',convert(co,x.s,g,x.ft)
        yield tag+'_mean',convert(co,x.s,np.mean(ss,axis=0),x.ft)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--cloud',action='store_true')
    cloud=parser.parse_args().cloud
    print('torch',torch.__version__,'parameters',sum(a.numel() for a in Calibrator(True,8 if cloud else 6).parameters()))
    Experiment('neural_cloud' if cloud else 'neural').run(lambda *b:run(*b,with_cloud=cloud))
