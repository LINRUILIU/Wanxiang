"""Focused decisions: conditioning variables, loss, and treatment of ambiguous regimes."""
from common import *
from experiment import Experiment
from mixture_tests import forecast
import mixture

def run(train,x,pairs):
    for obs,loss in [('measured',False),('measured',True),('both',False),('both',True)]:
        tag=('G' if obs=='measured' else 'GT')+('_lad' if loss else '_ls')
        model=mixture.fit_variant(train,labels=obs,robust=loss)
        for point in ('hard','soft','median'):
            yield tag+'_'+point,forecast(model,x,point=point)[0]
        if loss and obs=='both':
            for key,change in [('no_z_vol',dict(use_sd=False)),('no_memory',dict(memory='iid')),
                               ('one_day',dict(memory='one')),('no_shape',dict(intraday=False)),
                               ('no_level',dict(daily=False))]:
                yield 'GT_lad_'+key,forecast(model,x,point='soft',**change)[0]

if __name__=='__main__':
    Experiment('refine').run(run)
