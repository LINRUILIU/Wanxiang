from common import *
import analog
from experiment import Experiment

VARIANTS={
  'H3_curve':{},
  'H3_iid':dict(memory='iid'),
  'H3_one':dict(memory='one'),
  'H3_local':dict(memory='site'),
  'H3_hard':dict(route='hard'),
  'H3_mean':dict(route='mean'),
  'H3_level':dict(route='scalar'),
  'H3_no_shape':dict(shape_share=0.),
  'H3_no_center':dict(center_share=0.),
  'H3_unadjusted':dict(center_share=0.,shape_share=0.),
  'H3_level_only':dict(bw=(.072,1.e6)),
  'H3_broad':dict(bw=(.115,.72)),
}

def forecast(m,x,**kwargs):
    g=np.stack([analog.forecast_ghi(m,s,hg,f,**kwargs)
                for s,hg,f in zip(x.s,x.hg,x.f)])
    return convert(m['co'],x.s,g,x.ft)

def run(train,x,pairs):
    m=analog.fit(train)
    print('learned day gains',m['slopes'].round(2),'shape',m['gains'].round(2),
          'state shares',m['state']['mass'].round(2),flush=True)
    for name,config in VARIANTS.items():
        yield name,forecast(m,x,**config)
    for k in (2,4):
        yield f'H{k}_curve',forecast(analog.fit_variant(train,k=k),x)

if __name__=='__main__':
    Experiment('analog').run(run)
