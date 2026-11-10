import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
import uuid

HERE = Path(__file__).resolve().parents[1]
V1 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'vendor'))

import numpy as np
import torch
import transformers

import checkpoint_adapter as adapter
from run_downstream import exclude_user_datasets, is_excluded, worker_pythonpath


class View:
    def __init__(self, identity, size): self.identity, self.size = identity, size
    def __len__(self): return self.size


class FakeCache:
    identity = 'cache-fixture'
    def __init__(self, root): self.root = root
    def dataset(self, view, split):
        if view != 'pretrain': raise AssertionError(view)
        return View(split + '-view', 2 if split == 'train' else 1)


class CheckpointAdapterTests(unittest.TestCase):
    def setUp(self):
        self.root = V1 / 'runs' / ('test-downstream-' + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.cache = FakeCache(self.root / 'fake-cache')
        self.checkpoint = self.root / 'checkpoint_final.pt'
        cfg = json.loads((V1 / 'configs/model_small.json').read_text(encoding='utf-8'))
        fields = ('d_model','d_ff','d_kv','num_layers','num_heads','feed_forward_proj')
        self.payload = dict(format='shared-vq-small-one-epoch-v1',
            binding=dict(cache=self.cache.identity, train_view='train-view', val_view='val-view',
                         train_samples=2, val_samples=1, code_sha256=adapter.source_identity(V1),
                         small_config_sha256=adapter.sha256_file(V1 / 'configs/model_small.json'),
                         runtime=dict(torch=str(torch.__version__),numpy=np.__version__,transformers=transformers.__version__)),
            settings=dict(model=dict(transformer_config={key:cfg[key] for key in fields},
                                     d_model=cfg['d_model'],seq_len=512,patch_len=8,patch_stride_len=8,
                                     use_vq=True,use_moe=True,vq_latent_dim=64,vq_codebook_size=256)),
            state=dict(phase='finished',completed_epochs=1,consumed_samples=2),
            model={'encoder.test.weight':torch.arange(4), 'vq_vae.codebook.weight':torch.arange(3)},
            optimizer={'sentinel':'must not become a model tensor'})
        self.write()

    def tearDown(self):
        adapter._LOADED.clear()
        gc.collect()
        if not self.root.resolve().is_relative_to((V1 / 'runs').resolve()):
            raise AssertionError('Unsafe test cleanup')
        shutil.rmtree(self.root)

    def write(self):
        adapter._LOADED.clear()
        gc.collect()
        torch.save(self.payload, self.checkpoint)

    def context(self):
        return adapter.prepare_context(V1,self.checkpoint,self.cache,self.root/'downstream-01','cpu')

    def test_completed_vq_checkpoint_is_adapted_with_actual_weight_identity(self):
        context=self.context()
        value=adapter.load_final(dict(context,cache=self.cache))
        self.assertEqual(value['cache_identity'],self.cache.identity)
        self.assertEqual(value['_recovery']['checkpoint_sha256'],adapter.sha256_file(self.checkpoint))
        self.assertEqual(set(value['model_state_dict']),set(self.payload['model']))
        self.assertTrue(torch.equal(value['model_state_dict']['vq_vae.codebook.weight'],torch.arange(3)))
        self.assertNotIn('optimizer',value)
        self.assertEqual(value['settings']['model']['source_sha256'],context['checkpoint_expected']['settings']['model']['source_sha256'])
        self.assertEqual(context['repo'],str(V1/'source'))
        self.assertTrue(context['model_config']['vq_pretrain_settings']['use_vq'])

    def test_unfinished_or_unconsumed_epoch_is_rejected(self):
        for phase,epochs,consumed in [('trained',1,2),('finished',0,2),('finished',1,1)]:
            with self.subTest(phase=phase,epochs=epochs,consumed=consumed):
                self.payload['state'].update(phase=phase,completed_epochs=epochs,consumed_samples=consumed)
                self.write()
                with self.assertRaises(ValueError):self.context()

    def test_cache_view_source_config_and_runtime_mismatch_are_rejected(self):
        original=copy.deepcopy(self.payload['binding'])
        for key,bad in [('cache','another-cache'),('train_view','another-view'),
                        ('train_samples',3),('code_sha256','0'*64),('small_config_sha256','0'*64),
                        ('runtime',dict(torch='0',numpy='0',transformers='0'))]:
            with self.subTest(key=key):
                self.payload['binding']=copy.deepcopy(original)
                self.payload['binding'][key]=bad;self.write()
                with self.assertRaises(ValueError):self.context()

    def test_changed_file_or_context_is_rejected_after_preparation(self):
        context=self.context()
        wrong=dict(context,checkpoint_expected=dict(context['checkpoint_expected'],run_identity='wrong'))
        with self.assertRaises(ValueError):adapter.load_final(dict(wrong,cache=self.cache))
        with self.checkpoint.open('ab') as stream:stream.write(b'changed')
        with self.assertRaises(ValueError):adapter.load_final(dict(context,cache=self.cache))


class ExclusionTests(unittest.TestCase):
    def test_worker_imports_adapters_from_vendor_working_directory(self):
        env=os.environ.copy()
        env['PYTHONPATH']=worker_pythonpath('')
        env['PYTHONDONTWRITEBYTECODE']='1'
        code=('import checkpoint_adapter, model_adapter; '
              'from moment_base.model import build_native; '
              'from moment_base.downstream.artifacts import load_final; '
              'assert build_native is model_adapter.build_native; '
              'print("WORKER_IMPORT_OK")')
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=HERE/'vendor',env=env,
                              capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('WORKER_IMPORT_OK',result.stdout)

    def test_user_exclusions_are_case_and_prefix_independent(self):
        for name in ('FaceDetection','UEA/FaceDetection','uea/insectwingbeat','InsectWingBeat'):
            self.assertTrue(is_excluded(name))
        self.assertFalse(is_excluded('BasicMotions'))
        jobs=[dict(job_id=str(i),group_id=str(i),dataset_id=name) for i,name in enumerate(
              ('FaceDetection','UEA/InsectWingBeat','BasicMotions'))]
        plan=dict(groups=[dict(group_id=j['group_id'],dataset_id=j['dataset_id'],jobs=[j]) for j in jobs],
                  jobs=list(jobs),excluded=[],extension=[],missing=[])
        result=exclude_user_datasets(plan,[])
        self.assertEqual([j['dataset_id'] for j in result['jobs']],['BasicMotions'])
        self.assertEqual(len(result['excluded']),2)
        self.assertEqual([g['dataset_id'] for g in result['groups']],['BasicMotions'])


if __name__=='__main__':unittest.main()
