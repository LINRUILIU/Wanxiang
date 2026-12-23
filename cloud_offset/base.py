"""Read-only inputs from the previous PV experiments. All new outputs stay here."""
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from zipfile import ZipFile
import sys, os, json, hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V3=ROOT/'v3'
sys.path.insert(0,str(V3))
import protocol as pv
from protocol import np,pd,N,DEV,CHECK,KEYS,SEED,load_data,prefix,arrays,sites,v2,loss,rows,panel,lock,KNOWN
from protocol import NAMES, Truth, circular_weights, digest, targets, prepare, frozen
from observed import transformed,parameters
from design import train_pairs, make_input
from scipy.special import expit
import sky
FIX=ROOT/'mechanism'
OUT=Path(os.environ.get('PV_BIAS_DEST',HERE/'results'))
STUDENT=ROOT/'Wanxiang_PV_Student'
RNG_SEED=20261223
START=205
SLOT=np.arange(N)
LAG=np.abs(SLOT[:,None]-SLOT)
ASSESSED=V3/'results/assessment'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(info,name):
    OUT.mkdir(exist_ok=True, parents=True)
    pv.dump(info,OUT/(name+'.json'))


def save(data,name):
    return pv.save(data,name,OUT)


def load(name):
    return pv.load(name,OUT)


def check():
    assert __debug__
    a=lock.verify()
    b=read_json(ROOT/'output/experiment_v3.json')
    package=ROOT/'output/experiment_v3.zip'
    assert digest(package)==b['archive_sha256']
    assert a['snapshot_sha256']==b['v2_snapshot']
    with ZipFile(package) as z:
        assert len(z.namelist())==b['entries'] and z.testzip() is None
        for name in z.namelist():
            assert name.startswith('v3/') and '..' not in Path(name).parts
            assert z.read(name)==(ROOT/name).read_bytes(), name
    for path,h in read_json(V3/'freeze.json')['sha256'].items():
        assert digest(ROOT/path)==h,path
    ref={name:digest(FIX/'results'/(name+'.csv')) for name in ['support','process_parameters','observed_states']}
    return dict(v2=a['snapshot_sha256'],v3=b['archive_sha256'],v2_files=a['entries'],v3_files=b['entries'],
                train=digest(STUDENT/'train.csv'),source=ref)


def mean(x,h):
    return np.sum(x*h,axis=-1)/np.maximum(np.sum(h,axis=-1),1.e-15)


def corr(x,y):
    return panel.corr(x,y)


def ar_level(x,h,phi):
    a=np.arange(len(x))
    first=x[a,h.argmax(1)]
    last=x[a,N-1-h[:,::-1].argmax(1)]
    return ((1-phi)*(x*h).sum(1)+phi*(first+last))/((1-phi)*h.sum(1)+2*phi)


def group_masks(day):
    return [('fit',day<=START),('later',day>START),('all',day>0)]


def interval(x,axis=0):
    return np.nanquantile(x,[.025,.975],axis=axis)


@dataclass
class Data:
    meta:pd.DataFrame
    site:np.ndarray
    day:np.ndarray
    k:np.ndarray
    a:np.ndarray
    z:np.ndarray
    mask:np.ndarray
    f:np.ndarray
    ft:np.ndarray
    g:np.ndarray
    t:np.ndarray
    y:np.ndarray
    w:dict
    ta:np.ndarray
    tz:np.ndarray


@lru_cache(maxsize=1)
def descriptive():
    """Retrospective process assessment only. No observed reference enters prediction."""
    d=load_data(365)
    f,ft,g,t,y=arrays(d)
    w=sky.recover(f,ft)
    fields=transformed(w,g)
    a,h,ta=fields['actual']
    z,_,tz=fields['nwp']
    day=np.tile(np.arange(1,366),3)
    tag=pd.read_csv(FIX/'results/observed_states.csv')
    s=sites(d)
    assert np.all(tag.site.values==s) and np.all(tag.date==d.time.dt.strftime('%Y-%m-%d').to_numpy()[::N])
    assert np.all((tag.period=='fit')==(day<=START))
    k=tag.process_ref.to_numpy(dtype=int)
    assert h.sum(1).min()>30
    return Data(tag,s,day,k,a,z,h,f,ft,g,t,y,w,ta,tz)


if __name__=='__main__':
    print(check())
    d=descriptive()
    for group,i in group_masks(d.day):
        print(group,np.bincount(d.k[i]))
