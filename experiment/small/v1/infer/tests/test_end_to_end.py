"""Real tiny VQ/MoE checkpoint + verified fitted heads -> independent inference.

Uses generated software data, never claims scientific A800 benchmark results.
"""
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import os
import csv
import unittest
import uuid
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
V1 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V1/'downstream/vendor'))
sys.path.insert(0, str(V1/'downstream'))


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        spec = importlib.util.spec_from_file_location('_source_pipeline_fixture', V1/'downstream/tests/test_pipeline.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.fixture = module.ActualPipelineTests
        cls.fixture.setUpClass()
        cls.addClassCleanup(cls.fixture.doClassCleanups)
        cls.cache_path, cls.checkpoint = cls.fixture.cache_path, cls.fixture.checkpoint
        cls.source = cls.fixture.pretrain_run/'downstream-infer-fixture'
        from run_downstream import main
        main(['plan','--cache',str(cls.cache_path),'--checkpoint',str(cls.checkpoint),
              '--small-config',str(cls.fixture.config),'--output-name',cls.source.name,'--device','cpu'])
        from moment_base.data.cache import open_cache
        from moment_base.downstream import forecast, classification, reconstruction
        context = json.loads((cls.source/'context.json').read_text(encoding='utf-8'))
        plan = json.loads((cls.source/'plan.json').read_text(encoding='utf-8'))
        cls.jobs = [next(j for j in plan['jobs'] if j['kind']=='long_forecast' and j['horizon']==96),
                    next(j for j in plan['jobs'] if j['kind']=='classification' and j['dataset_id']=='ArrowHead'),
                    next(j for j in plan['jobs'] if j['kind']=='imputation' and j['mode']=='zero-shot' and j['mask_rate']==.125)]
        with open_cache(cls.cache_path) as cache:
            for job, adapter in zip(cls.jobs, [forecast,classification,reconstruction]):
                result = adapter.run_job(job, dict(context, cache=cache))
                if result['status'] != 'complete':
                    raise AssertionError(result)

    def test_real_tasks_static_reference_and_exact_resumed_adaptation(self):
        from moment_base.data.cache import open_cache
        from task_adapter import source_context, prepare_task
        from run import run_method
        from recorder import Recorder, digest
        config = json.loads((HERE/'configs/jitrl_v1.json').read_text(encoding='utf-8'))
        output = self.fixture.root/('infer-tests-'+uuid.uuid4().hex)
        before = {str(p): digest(p) for p in self.source.rglob('*') if p.is_file()}
        with open_cache(self.cache_path) as cache:
            context,payload,plan = source_context(V1,self.checkpoint,cache,self.source,'cpu',self.fixture.config)
            for job in self.jobs:
                task = prepare_task(job,context,payload,self.source)
                binding = dict(job=job, test_cases=len(task.dataset), checkpoint_sha256=context['vq_checkpoint_sha256'])
                base_root = output/job['job_id']/'static'
                baseline = run_method(task,job,base_root,binding,config,'static','cpu',3,0)
                source_test = json.loads((self.source/'jobs'/job['job_id']/'test.json').read_text(encoding='utf-8'))
                desc = source_test['files']['predictions']
                pred_path = self.source/'jobs'/job['job_id']/desc['path']
                if job['kind']=='long_forecast':
                    expected = np.memmap(pred_path,mode='r',dtype='float32',shape=tuple(source_test['metadata']['prediction_shape']))
                    expected = np.array(expected[:6])
                else:
                    expected = np.load(pred_path,allow_pickle=False)
                    if job['kind']=='imputation':
                        expected = expected[:6]
                actual=[]
                for path,_ in Recorder(base_root,dict(binding,method='static')).chunks():
                    with np.load(path,allow_pickle=False) as data:
                        actual.append(data['prediction'])
                actual=np.concatenate(actual)
                np.testing.assert_allclose(actual,expected[:len(actual)],rtol=2e-5,atol=2e-5,equal_nan=True)
                whole_root=output/job['job_id']/'whole'
                run_method(task,job,whole_root,binding,config,'jitrl','cpu',3,0)
                resume_root=output/job['job_id']/'resumed'
                run_method(task,job,resume_root,binding,config,'jitrl','cpu',3,1)
                resumed=run_method(task,job,resume_root,binding,config,'jitrl','cpu',3,0)
                whole=Recorder(whole_root,dict(binding,method='jitrl'))
                resumed_rec=Recorder(resume_root,dict(binding,method='jitrl'))
                self.assertEqual(whole.state['totals'],resumed_rec.state['totals'])
                self.assertEqual(resumed['cursor'],min(3,len(task.dataset)))
                for (a,_),(b,_) in zip(whole.chunks(),resumed_rec.chunks()):
                    with np.load(a,allow_pickle=False) as aa,np.load(b,allow_pickle=False) as bb:
                        for key in aa.files:
                            np.testing.assert_array_equal(aa[key],bb[key])
                self.assertTrue(baseline['frozen_tensors_equal'])
        after = {str(p): digest(p) for p in self.source.rglob('*') if p.is_file()}
        self.assertEqual(before,after)

    def test_truth_changes_and_future_origin_do_not_change_prior_policy(self):
        from moment_base.data.cache import open_cache
        from task_adapter import source_context,prepare_task
        from run import run_method
        from recorder import Recorder
        import copy
        config=json.loads((HERE/'configs/jitrl_v1.json').read_text(encoding='utf-8'))
        job=self.jobs[0]
        output=self.fixture.root/('causality-'+uuid.uuid4().hex)
        with open_cache(self.cache_path) as cache:
            context,payload,_=source_context(V1,self.checkpoint,cache,self.source,'cpu',self.fixture.config)
            task=prepare_task(job,context,payload,self.source)
            original=[copy.deepcopy(task.dataset[i]) for i in range(3)]
            changed=copy.deepcopy(original)
            for row in changed:
                row['y'][:]=1e6
                row['label']=999
            # A later actually observed origin may influence its own prediction,
            # but cannot affect earlier predictions or memories.
            changed[2]['x'][:]=np.cos(changed[2]['x'])
            binding={'job':job,'test_cases':3,'checkpoint_sha256':context['vq_checkpoint_sha256']}
            for name,rows in [('original',original),('changed',changed)]:
                task.dataset=rows
                run_method(task,job,output/name,binding,config,'jitrl','cpu',0,0)
            first=Recorder(output/'original',dict(binding,method='jitrl'))
            second=Recorder(output/'changed',dict(binding,method='jitrl'))
            for (a,ma),(b,mb) in list(zip(first.chunks(),second.chunks()))[:2]:
                with np.load(a,allow_pickle=False) as aa,np.load(b,allow_pickle=False) as bb:
                    for key in aa.files:
                        np.testing.assert_array_equal(aa[key],bb[key])
                self.assertEqual(ma['proxy'],mb['proxy'])

    def test_cli_run_full_logits_and_collect_csv(self):
        config=json.loads((HERE/'configs/jitrl_v1.json').read_text(encoding='utf-8'))
        config['logits']='full'
        path=self.fixture.root/'full-logging.json'
        path.write_text(json.dumps(config),encoding='utf-8')
        name='infer-cli-'+uuid.uuid4().hex
        command=[sys.executable,'-B',str(HERE/'run.py'),'run',
                 '--source-downstream',str(self.source),'--cache',str(self.cache_path),
                 '--small-config',str(self.fixture.config),'--device','cpu',
                 '--job-id',self.jobs[0]['job_id'],'--method','both',
                 '--limit-cases','1','--output-name',name,'--config',str(path)]
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        result=subprocess.run(command,capture_output=True,text=True,env=env,timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        output=self.source.parent/name
        with (output/'metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),2)
        self.assertEqual({r['inference_method'] for r in rows},{'static','jitrl'})
        self.assertTrue(all(r['status']=='smoke_complete' for r in rows))
        with np.load(next((output/'jobs').glob('*/*/chunks/*.npz')),allow_pickle=False) as arrays:
            self.assertEqual(arrays['base_logits'].shape[-1],256)
            self.assertEqual(arrays['base_logits'].dtype,np.float32)
            self.assertEqual(arrays['adapt_logits'].shape,arrays['base_logits'].shape)
        result=subprocess.run([sys.executable,'-B',str(HERE/'run.py'),'collect',
             '--source-downstream',str(self.source),'--output-name',name],
             capture_output=True,text=True,env=env,timeout=60)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':
    unittest.main()
