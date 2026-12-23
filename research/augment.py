"""Falsification test: equal counts/weight, same seeds, only daily transition differs."""
from common import *
from simulate import Simulator,SIM_SEEDS
from traditional import tree_predict
from experiment import Experiment

def run(train,x,pairs):
    sim=Simulator(train)
    for mode in ('markov','iid'):
        mix=[]
        for seed in SIM_SEEDS:
            synthetic,_=sim.generate(seed,mode=mode)
            mix.append((1/6,synthetic))
            yield f'LGB1_{mode}_{seed}',tree_predict('LightGBM',train,x,1,augment=[(.5,synthetic)])
        yield f'LGB1_{mode}_mix',tree_predict('LightGBM',train,x,1,augment=mix)
        yield f'XGB7_{mode}_mix',tree_predict('XGBoost',train,x,7,augment=mix)

if __name__=='__main__':
    Experiment('augment').run(run)
