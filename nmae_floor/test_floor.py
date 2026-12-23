"""Unit checks and independent recomputation of the archived actual errors."""
from fit import np, pd, N, FOLDER, ROOT0, ASSESSED, STUDENT, KEYS, digest, read_json, frozen_inputs
from conditional_risk import stats
import unittest


class Tests(unittest.TestCase):
    def test_constant(self):
        y=np.full((64,48),.4)
        r,_=stats(y,np.full(48,.6),np.zeros(64,int),np.zeros((3,48)))
        self.assertAlmostEqual(r['sim_v2'],10.)
        for name in ['train_opt','independent','oracle_train','oracle_independent']:
            self.assertEqual(r[name],0.)

    def test_unknown_state(self):
        # Two equiprobable outcomes over four hours, zero at every other time.
        labels=np.tile([0,1],2048)
        y=np.repeat((.3+.4*labels[:,None]),16,axis=1)
        r,m=stats(y,np.full(16,.5),labels,np.zeros((3,16)))
        np.testing.assert_allclose(m,.5)
        for name in ['train_opt','independent','sim_v2']:
            self.assertAlmostEqual(r[name],10/3)
        for name in ['oracle_train','oracle_independent']:
            self.assertEqual(r[name],0.)

    def test_median_not_mean(self):
        labels=np.tile([0,0,0,1],32)
        y=np.repeat(labels[:,None],24,axis=1)
        r,m=stats(y,np.full(24,.25),labels,np.zeros((3,24)))
        np.testing.assert_array_equal(m,0.)
        self.assertAlmostEqual(r['sim_v2'],9.375)
        self.assertAlmostEqual(r['independent'],6.25)

    def test_archive(self):
        check=read_json(FOLDER/'checks.json')
        for file,h in check['outputs'].items():
            self.assertEqual(digest(FOLDER/file),h)
        self.assertEqual(frozen_inputs(),read_json(FOLDER/'sources.json'))
        d=pd.read_csv(FOLDER/'simulations.csv')
        ref=pd.read_csv(FOLDER/'paired_days.csv').set_index(KEYS+['source','model']).sort_index()
        med=np.load(FOLDER/'medians.npy',allow_pickle=False)
        self.assertEqual(med.shape,(len(d),N))
        table=pd.read_csv(STUDENT/'train.csv',parse_dates=['time'])
        table['date']=table.time.dt.strftime('%Y-%m-%d')
        table['frac']=table.power_mw/table.capacity_mw
        table['slot']=4*table.time.dt.hour+table.time.dt.minute//15
        truth=table.pivot(index=['site','date'],columns='slot',values='frac')
        idx=pd.MultiIndex.from_frame(d[['site','date']])
        measured=(100*np.abs(med-truth.loc[idx].values)).mean(1)
        scored=d.assign(actual_median=measured).set_index(KEYS+['source','model']).sort_index()
        self.assertTrue(scored.index.is_unique and scored.index.equals(ref.index))
        np.testing.assert_allclose(scored.actual_median,ref.actual_median,atol=1e-8,rtol=0)
        self.assertTrue((ref.train_opt<=ref.sim_v2+1.e-9).all())
        self.assertTrue((ref.train_opt<=ref.independent+1.e-9).all())
        self.assertTrue((ref.oracle_train<=ref.train_opt+1.e-9).all())
        self.assertTrue((ref.oracle_train<=ref.oracle_independent+1.e-9).all())


if __name__=='__main__':unittest.main()
