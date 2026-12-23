"""Traditional and weather-correction controls. All fits and labels are local to a fold."""
from common import *
from design import design,train_pairs
from experiment import Experiment,offline
from time_models import lag96,daily_predict
import original_ridge
import solution as v1

def learner(kind,seed=SEED):
    if kind=='HistGBDT':
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.065,
            max_iter=100,max_leaf_nodes=9,min_samples_leaf=110,early_stopping=False,
            l2_regularization=2,random_state=seed)
    if kind=='XGBoost':
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=110,learning_rate=.06,max_depth=3,min_child_weight=45,
                objective='reg:absoluteerror',tree_method='hist',max_bin=96,n_jobs=2,
                colsample_bytree=.90,subsample=.9,reg_lambda=3,random_state=seed)
    if kind=='LightGBM':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=95,learning_rate=.065,num_leaves=9,min_child_samples=120,
                objective='regression_l1',max_bin=96,n_jobs=2,reg_lambda=2,
                colsample_bytree=.9,verbosity=-1,random_state=seed,deterministic=True,force_col_wise=True)
    if kind=='ExtraTrees':
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=100,min_samples_leaf=65,max_features=.75,
                                   random_state=seed,n_jobs=2)
    raise ValueError('Unsupported regressor '+kind)

def design_pair(train,x,history=7,extra=(None,None),calibration='irr'):
    tr,z=train_pairs(train)
    X,mask=design(tr,history,extra[0])
    Xq,sm=design(x,history,extra[1])
    use=mask>0
    co=physics_fit(train)
    if calibration=='direct':
        target=z.y
    elif calibration=='irr':
        target=z.g/1000
    elif calibration=='delta':
        target=(z.g-tr.f)/1000
    elif calibration=='power_delta':
        target=z.y-convert(co,tr.s,tr.f,tr.ft)
    else: raise ValueError(calibration)
    return X,target[use]/mask[use],mask[use],Xq,sm,co

def tree_predict(kind,train,x,history=7,calibration='irr',extra=(None,None),augment=(),seed=SEED):
    X,y,w,Q,sm,co=design_pair(train,x,history,extra,calibration)
    if augment:
        blocks=[(X,y,w)]
        for weight,d,*features in augment:
            aug_features=features[0] if features else None
            if (extra[0] is None)!=(aug_features is None):
                raise ValueError("All augmented examples must expose the same NWP features")
            A,b,v,*_=design_pair(d,x,history,extra=(aug_features,extra[1]),calibration=calibration)
            blocks.append((A,b,v*weight))
        X,y,w=[np.concatenate(z) for z in zip(*blocks)]
    m=learner(kind,seed)
    m.fit(X,y,sample_weight=w/w.mean())
    pred=np.zeros_like(x.f)
    raw=m.booster_.predict(Q,num_threads=2) if kind=='LightGBM' else m.predict(Q)
    pred[sm>0]=raw*sm[sm>0]
    if calibration in ('irr','delta'):
        g=pred*1000+(x.f if calibration=='delta' else 0)
        return convert(co,x.s,np.clip(g,0,1400),x.ft)
    if calibration=='power_delta':
        pred+=convert(co,x.s,x.f,x.ft)
    return np.clip(pred,0,1)

def baseline_runner(train,x,pairs):
    yield 'Yesterday',x.hy[:,-1]
    yield 'OriginalRidge',offline(original_ridge,train,pairs)
    yield 'v1',offline(v1,train,pairs)
    yield 'RawPhysics',convert(physics_fit(train),x.s,x.f,x.ft)
    yield 'LinearWeather',lag96(train,x,False)
    yield 'SARIMAX96',lag96(train,x)
    yield 'DailyLinear',daily_predict(train,x,'regression')
    yield 'Kalman',daily_predict(train,x,'kalman')
    yield 'SARIMAX7',daily_predict(train,x,'sarimax')
    for kind in ('ExtraTrees','HistGBDT','XGBoost','LightGBM'):
        for target in ('direct','irr'):
            yield kind+'_'+target,tree_predict(kind,train,x,calibration=target)
    for hist in (0,1):
        yield 'LightGBM_h'+str(hist),tree_predict('LightGBM',train,x,hist)
    for target in ('delta','power_delta'):
        yield 'LightGBM_'+target,tree_predict('LightGBM',train,x,calibration=target)

if __name__=='__main__':
    Experiment('traditional').run(baseline_runner)
