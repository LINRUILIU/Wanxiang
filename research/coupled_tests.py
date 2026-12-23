"""Same-size joint synthetic augmentations versus the unaugmented learner."""
from common import *
from experiment import Experiment
from structured import Coupled,SIM_SEEDS
from traditional import tree_predict
from design import train_pairs
import sky,analog

def extra(x,limits):
    return sky.weather_features(sky.recover(x.f,x.ft),limits)[:,1:]

def run(train,x,pairs):
    sim=Coupled(train)
    limits=sky.estimate_bounds(sim.w,analog.fit(train)['state']['prob'])
    features=(extra(train_pairs(train)[0],limits),extra(x,limits))
    for mode in ('markov','iid'):
        mix=[]
        for seed in SIM_SEEDS:
            synthetic,_=sim.generate(seed,mode)
            # No simulator labels: recover the features from the same two NWP columns.
            tr=train_pairs(synthetic)[0]
            aux=extra(tr,limits)
            single=[(.5,synthetic,aux)]
            mix.append((1/6,synthetic,aux))
            yield f'CloudTree_{mode}_{seed}',tree_predict('LightGBM',train,x,1,extra=features,augment=single)
        yield f'CloudTree_{mode}_mix',tree_predict('LightGBM',train,x,1,extra=features,augment=mix)

if __name__=='__main__':
    Experiment('coupled').run(run)
