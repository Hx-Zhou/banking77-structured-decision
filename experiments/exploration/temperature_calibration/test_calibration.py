"""No GPU needed. Run using python -m unittest experiments.exploration.temperature_calibration.test_calibration."""
import ast
from pathlib import Path
import json
import unittest
import numpy as np
from .calibration import fit, scaled, logsoftmax, temperature, folds
from .analyze_epochs import crossfit
from .evaluate import metrics
from .run import load, BASE, TRAIN, STRATEGY, bootstrap, METHODS


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.names=json.loads((BASE/'metrics.json').read_text())['label_names']
        self.z,self.y,_=load(Path('outputs/training/sft')/TRAIN['sft']/'eval/validation/epoch-002'/STRATEGY,1001,self.names)

    def test_reconstruct_and_argmax(self):
        logits=self.z+np.arange(len(self.y))[:,None]
        for theta in [(0.,0.),(0.,1.2),(-.9,.12)]:
            lp=scaled(self.z,theta)
            self.assertTrue((lp.argmax(1)==self.z.argmax(1)).all())
            np.testing.assert_allclose(logsoftmax(logits/temperature(self.z,theta)[:,None]),lp,atol=1e-11)
            np.testing.assert_allclose(np.exp(lp).sum(1),1,atol=1e-12)

    def test_nll_and_stationary_point(self):
        scores=[]
        for adaptive in [False,True]:
            theta=np.array(fit(self.z,self.y,adaptive))
            def nll(t):
                return -scaled(self.z,t)[np.arange(len(self.y)),self.y].mean()
            scores.append(nll(theta))
            for d in np.eye(2)[int(not adaptive):]:
                grad=(nll(theta+1e-5*d)-nll(theta-1e-5*d))/2e-5
                self.assertLess(abs(grad),1e-6)
        self.assertLessEqual(scores[1],scores[0]+1e-10)
        self.assertLess(scores[0],metrics(self.z,self.y)['nll'])

    def test_folds(self):
        group=folds(self.y)
        self.assertEqual(set(np.bincount(group)),{200,201})
        for c in range(77):
            counts=np.bincount(group[self.y==c],minlength=5)
            self.assertLessEqual(counts.max()-counts.min(),1)
        np.testing.assert_array_equal(folds(self.y),group)
        summary,preds,g=crossfit(self.z,self.y)
        for f in summary['folds']:
            ix=g==f['fold']
            theta=fit(self.z[~ix],self.y[~ix])
            np.testing.assert_allclose(preds['calibrated'][ix],scaled(self.z[ix],theta))

    def test_reference_functions(self):
        # Extract only the two pure functions. Avoid importing Arrow and Torch for CPU-only tests.
        tree=ast.parse(Path('src/evaluation.py').read_text())
        tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in
                   ('classification_metrics','expected_calibration_error')]
        ref={}
        exec(compile(tree,'src/evaluation.py','exec'),ref)
        for z in [self.z,scaled(self.z,(0.,0.7)),scaled(self.z,(0.33,.2))]:
            pred=z.argmax(1).tolist()
            y=self.y.tolist()
            m=metrics(z,self.y)
            self.assertAlmostEqual(ref['expected_calibration_error'](pred,y,np.exp(z.max(1)).tolist()),m['ece'])
            np.testing.assert_allclose(ref['classification_metrics'](pred,y,77),[m['accuracy'],m['macro_f1']])

    def test_bootstrap(self):
        # Identical methods must have exactly zero paired differences, regardless of dict order.
        same={k:self.z for k in reversed(METHODS)}
        for stats in bootstrap(same,self.y,42,20).values():
            np.testing.assert_equal(stats,dict(nll=[0.,0.],ece=[0.,0.]))
        two={k:self.z for k in reversed(METHODS)}
        two['adaptive']=scaled(self.z,(0.,2.))
        result=bootstrap(two,self.y,42,50)
        self.assertGreater(result['adaptive_minus_calibrated']['nll'][0],0.)
        self.assertEqual(result,bootstrap(two,self.y,42,50))

    def test_bin_edges(self):
        lp=np.log([[.5,.5],[.6,.4],[1.,1e-30]])
        m=metrics(lp,np.array([0,1,0]),bins=10)
        self.assertEqual([d['bin'] for d in m['bins']],[5,6,9])
        self.assertAlmostEqual(m['ece'],1.1/3)

    def test_manual(self):
        lp=np.log([[.8,.2],[.8,.2]])
        m=metrics(lp,np.array([0,1]))
        self.assertAlmostEqual(m['ece'],.3)
        self.assertAlmostEqual(m['brier'],.68)
        self.assertAlmostEqual(m['nll'],-np.log(.4))
        self.assertAlmostEqual(m['macro_f1'],1/3)
        self.assertAlmostEqual(np.exp(fit(np.tile(np.log([.9,.1]),(4,1)),np.array([0,0,0,1]))[1]),2.)

if __name__=='__main__':
    unittest.main()
