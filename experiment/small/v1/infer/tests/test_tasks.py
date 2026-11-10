"""Frozen task execution, verified source reuse and independent metric truth."""
from contextlib import contextmanager
from pathlib import Path
import sys
import shutil
from types import SimpleNamespace
import unittest
import uuid

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
V1 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V1 / 'downstream/vendor'))
sys.path.insert(0, str(V1 / 'downstream'))


@contextmanager
def fixture_root():
    allowed = (HERE / 'tests/_scratch').resolve()
    root = allowed / ('tasks-' + uuid.uuid4().hex)
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        if root.resolve() == allowed or not root.resolve().is_relative_to(allowed):
            raise AssertionError('Unsafe fixture cleanup')
        shutil.rmtree(root)


class Reconstruction(torch.nn.Module):
    """Small deterministic normalizing model exposes the RevIN input boundary."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))

    def reconstruct(self, x_enc, input_mask, mask):
        mean = (x_enc[:, 0] * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        return SimpleNamespace(reconstruction=x_enc * self.weight + mean[:, None, None])


class Embedding(Reconstruction):
    def embed(self, x_enc, input_mask, reduction):
        assert reduction == 'none'
        values = torch.arange(64, dtype=torch.float32).reshape(1, 1, 64, 1)
        return SimpleNamespace(embeddings=values.repeat(len(x_enc), 1, 1, 2))


class MetadataDataset:
    def __init__(self, split, row):
        self.identity = 'view-' + split
        self.split, self.row = split, row
    def __len__(self):
        return 1
    def __getitem__(self, i):
        if self.split != 'test':
            raise AssertionError('Inference read a TRAIN or VAL row')
        if i != 0:
            raise IndexError(i)
        return self.row


class MetadataCache:
    identity = 'cache-fixture'
    def __init__(self, row):
        self.row = row
    def group(self, group_id):
        return dict(group_id=group_id, dataset_id='weather',
                    scalers={'forecast': {'identity': 'scaler-fixture'}})
    def dataset(self, view, split, dataset_id=None, horizon=0):
        return MetadataDataset(split, self.row)


class TaskTests(unittest.TestCase):
    def task(self, kind='imputation', model=None, classifier=None, **job):
        from task_adapter import Task
        return Task(dict(kind=kind, **job), [], model or Reconstruction(), Reconstruction(),
                    {}, {}, classifier=classifier)

    def test_hidden_values_are_removed_before_normalization(self):
        task = self.task()
        valid = torch.ones((2, 512), dtype=torch.bool)
        observed = valid.clone(); observed[:, :64] = False
        x = torch.arange(1024, dtype=torch.float32).reshape(2, 1, 512)
        first = task.predict_chunk(x, valid, observed)
        x[:, :, :64] = float('nan')
        second = task.predict_chunk(x, valid, observed)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(task.model.training)
        self.assertTrue(all(not p.requires_grad for p in task.model.parameters()))
        self.assertTrue(all(not p.requires_grad for p in task.proxy_model.parameters()))

    def test_invalid_observation_mask_is_rejected(self):
        task = self.task()
        valid = torch.ones((1,512), dtype=torch.bool); valid[:, :8] = False
        with self.assertRaises(ValueError):
            task.predict_chunk(torch.zeros((1,1,512)), valid, torch.ones_like(valid))

    def test_inactive_reconstruction_channels_remain_explicit_nonpredictions(self):
        task = self.task()
        valid = torch.ones((2,512), dtype=torch.bool); valid[0] = False
        result = task.predict_chunk(torch.ones((2,1,512)), valid, valid)
        self.assertTrue(np.isnan(result[0]).all())
        self.assertTrue(np.isfinite(result[1]).all())
        np.testing.assert_array_equal(task.last_active,[False,True])

    def test_actual_native_reconstruction_removes_hidden_values_before_vq(self):
        from model_adapter import build_native
        from task_adapter import Task
        torch.set_num_threads(1)
        t5 = dict(d_model=16,d_ff=32,d_kv=8,num_layers=1,num_heads=2,
                  feed_forward_proj='gated-gelu',dropout_rate=0.,vocab_size=32)
        trained = dict(task_name='pre-training',seq_len=512,patch_len=8,patch_stride_len=8,
                       transformer_backbone='google/flan-t5-small',transformer_type='encoder_only',
                       randomly_initialize_backbone=True,transformer_config=t5,d_model=16,
                       dropout=0.,head_dropout=0.,add_positional_embedding=True,value_embedding_bias=False,
                       revin_affine=False,orth_gain=None,mask_ratio=.3,enable_gradient_checkpointing=False,
                       debug=False,use_moe=False,use_vq=True,vq_latent_dim=4,vq_codebook_size=8,
                       vq_commitment_cost=.25,vq_loss_coef=1.)
        config = dict(t5,seq_len=512,patch_len=8,patch_stride_len=8,vq_pretrain_settings=trained)
        model=build_native(V1/'source',config,'reconstruction')
        proxy=build_native(V1/'source',config,'reconstruction')
        task=Task({'kind':'imputation'},[],model,proxy,{}, {})
        snapshot={name:value.detach().clone() for name,value in model.state_dict().items()}
        valid=torch.ones((1,512),dtype=torch.bool)
        observed=valid.clone(); observed[:,:64]=False
        values=torch.sin(torch.arange(512,dtype=torch.float32))[None,None]
        expected=task.predict_chunk(values,valid,observed)
        values[:,:,:64]=float('nan')
        actual=task.predict_chunk(values,valid,observed)
        np.testing.assert_array_equal(actual,expected)
        for name,value in model.state_dict().items():
            self.assertTrue(torch.equal(value,snapshot[name]),name)
        self.assertNotEqual(next(model.parameters()).data_ptr(),next(proxy.parameters()).data_ptr())

    def test_classification_pooling_and_svc_predict_keep_class_order(self):
        from sklearn.svm import SVC
        classifier = SVC().fit(np.array([[0,0,0,0],[50,50,50,50]],np.float32), [4,9])
        task = self.task('classification', Embedding(), classifier)
        valid = torch.zeros((2,512), dtype=torch.bool)
        valid[0,16:24] = True; valid[0,32:40] = True
        valid[1,8] = True; valid[1,40] = True
        features = task.predict_chunk(torch.ones((2,1,512)), valid, valid)
        np.testing.assert_array_equal(features, [[3,3],[3,3]])
        result = task.finish_prediction([features[:1], features[1:]])
        np.testing.assert_array_equal(result['prediction'], classifier.predict([[3,3,3,3]]))
        np.testing.assert_array_equal(result['classes'], [4,9])
        np.testing.assert_array_equal(result['features'], [[3,3,3,3]])
        np.testing.assert_allclose(result['margins'], classifier.decision_function([[3,3,3,3]]))

    def test_forecast_metrics_score_only_observed_targets(self):
        from task_adapter import evaluate_case
        row = dict(y=np.array([[0.,2.,999.]]), y_valid=np.array([[True,True,False]]))
        totals, extras = evaluate_case({'kind':'short_forecast'}, row,
                                      {'prediction':np.array([[0.,4.,-999.]])})
        self.assertEqual(totals['count'],2)
        self.assertEqual(totals['squared_sum'],4.)
        self.assertEqual(totals['absolute_sum'],2.)
        self.assertAlmostEqual(totals['smape_sum'],200/3)
        self.assertEqual(extras,{})

    def test_imputation_metrics_have_no_visible_element_contribution(self):
        from task_adapter import evaluate_case
        row = dict(x=np.array([[100.,2.,4.]]), x_valid=np.ones((1,3),bool),
                   score_mask=np.array([[False,True,True]]))
        totals, _ = evaluate_case({'kind':'imputation'},row,{'prediction':np.array([[-100.,3.,2.]])})
        self.assertEqual(totals['count'],2)
        self.assertEqual(totals['squared_sum'],5.)
        self.assertEqual(totals['absolute_sum'],3.)

    def test_anomaly_returns_chronological_scores_labels_and_raw_intervals(self):
        from task_adapter import evaluate_case
        row = dict(x=np.array([[1.,2.,3.]]),x_valid=np.ones((1,3),bool),
                   score_mask=np.array([[False,True,True]]),channel_ids=['OT'],
                   anomaly_labels=np.array([0,1,0]), raw_index_ranges=np.array([[-1,-1],[30,31],[31,33]]))
        totals, extras = evaluate_case({'kind':'anomaly'},row,{'prediction':np.array([[0.,4.,2.]])})
        self.assertEqual(totals['squared_sum'],5.)
        np.testing.assert_array_equal(extras['anomaly_scores'],[4.,1.])
        np.testing.assert_array_equal(extras['anomaly_labels'],[1,0])
        np.testing.assert_array_equal(extras['index_map'],[[30,31],[31,33]])


class SourceFitTests(unittest.TestCase):
    def fixture(self, root):
        from moment_base.common import fingerprint
        from moment_base.downstream.artifacts import commit_fit
        from moment_base.downstream.forecast import coverage, settings
        row = dict(x=np.ones((1,512),np.float32),x_valid=np.ones((1,512),bool),
                   y=np.ones((1,96),np.float32),y_valid=np.ones((1,96),bool),
                   sample_id='sample',source_id='source',case_id='case',channel_ids=['OT'],
                   target_start=100,scaler_identity='scaler-fixture')
        cache=MetadataCache(row)
        context=dict(cache=cache,device='cpu',model_config={'d_model':2},jobs_root=str(root/'jobs'))
        payload=dict(run_identity='run-fixture',_recovery={'checkpoint_sha256':'checkpoint-fixture'})
        job=dict(job_id='forecast-fixture',kind='long_forecast',dataset_id='weather',group_id='group',horizon=96)
        summary=coverage(cache.dataset('forecast','test'), 'scaler-fixture')
        binding=dict(run_identity=payload['run_identity'],checkpoint_sha256=payload['_recovery']['checkpoint_sha256'],
                     model_config_sha256=fingerprint(context['model_config']),cache_identity=cache.identity,
                     scaler_identity='scaler-fixture',view_identity={s:'view-'+s for s in ('train','val','test')},
                     case_order_identity={s:summary for s in ('train','val','test')},logical_batch=16,
                     execution_profile=dict(device='cpu',precision='float32',channel_chunk=64,nested_workers=0,
                                            torch_version=str(torch.__version__),numpy_version=np.__version__),
                     head_shape=[96,128],metric_protocol={'name':'all-element-MSE-MAE'},
                     config=settings('long_forecast','weather',96),**job)
        directory=root/'jobs'/job['job_id'];directory.mkdir(parents=True)
        (directory/'head.pt').write_bytes(b'checksum fixture; never deserialized in these tests')
        fit=commit_fit(directory,binding,dict(files={'head':'head.pt'}))
        return job,context,payload,fit,directory

    def test_source_fit_is_reused_without_any_training_rows_or_source_writes(self):
        from task_adapter import read_source_fit
        with fixture_root() as tmp:
            root=Path(tmp);job,context,payload,expected,directory=self.fixture(root)
            before={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            fit,binding,fit_root=read_source_fit(job,context,payload,root)
            self.assertEqual(fit['commit_sha256'],expected['commit_sha256'])
            self.assertEqual(fit_root,directory)
            self.assertEqual(binding,expected['binding'])
            self.assertEqual(before,{str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_same_file_self_binding_cannot_override_requested_device_or_checkpoint(self):
        from task_adapter import read_source_fit
        with fixture_root() as tmp:
            root=Path(tmp);job,context,payload,_,_=self.fixture(root)
            for changed in (dict(context,device='cuda:0'),dict(context,model_config={'d_model':3})):
                with self.assertRaises(ValueError):
                    read_source_fit(job,changed,payload,root)
            with self.assertRaises(ValueError):
                read_source_fit(job,context,dict(payload,_recovery={'checkpoint_sha256':'wrong'}),root)

    def test_corrupt_or_missing_fits_never_start_fitting(self):
        from task_adapter import MissingFitError,read_source_fit
        with fixture_root() as tmp:
            root=Path(tmp);job,context,payload,_,directory=self.fixture(root)
            (directory/'head.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                read_source_fit(job,context,payload,root)
            (directory/'fit.json').unlink()
            with self.assertRaises(MissingFitError):
                read_source_fit(job,context,payload,root)

    def test_m3_frequency_mismatch_is_rejected_before_source_lookup(self):
        from task_adapter import read_source_fit
        job=dict(job_id='m3',kind='short_forecast',dataset_id='m3_monthly_dataset',group_id='target',
                 horizon=18,source_job_id='m4',source_group_id='source',source_dataset_id='m4_yearly_dataset')
        with self.assertRaisesRegex(ValueError,'frequency'):
            read_source_fit(job,{}, {},Path('unused'))


if __name__=='__main__':
    unittest.main()
