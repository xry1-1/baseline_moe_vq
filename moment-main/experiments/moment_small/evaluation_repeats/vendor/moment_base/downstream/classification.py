"""Frozen native per-channel patch pooling and full official TRAIN RBF SVM."""
import json
import hashlib
import os
from pathlib import Path
import uuid
import re
import numpy as np
import torch
from moment_base.common import fingerprint, safe_relative, sha256_file, write_new_json
from moment_base.recovery.checkpoints import run_lock, fsync_directory, load_checkpoint
from moment_base.downstream.artifacts import load_final, verified_fit, verified_test, commit_fit, commit_test
from moment_base.model import build_native, transfer_backbone

EXCLUDED=frozenset({'FaceDetection','InsectWingbeat'})
C_GRID=[.0001,.001,.01,.1,1.,10.,100.,1000.,10000.]
LIMITATION=('Implementation fallback for no fully valid patch: native partial patches use a learned mask token; '
            'observed partial-patch values are not claimed to influence the embeddings. Missing masks unchanged.')


def excluded(dataset_id):
    name = str(dataset_id).replace('\\', '/').rsplit('/', 1)[-1].casefold()
    return name in {value.casefold() for value in EXCLUDED}


def embed_cases(model,dataset,d_model,*,chunk_size=64,output=None):
    if not len(dataset) or not 1<=chunk_size<=64:raise ValueError('Empty representation or invalid chunk')
    channels=list(dataset[0]['channel_ids']);c=len(channels)
    if output is None:output=np.empty((len(dataset),c*d_model),np.float32)
    if output.shape!=(len(dataset),c*d_model):raise ValueError('Representation geometry')
    model.eval();device=next(model.parameters()).device;fallbacks=[]
    for i in range(len(dataset)):
        row=dataset[i];x=row['x'];valid=row['x_valid']
        if row['channel_ids']!=channels or x.shape!=(c,512) or valid.shape!=x.shape:
            raise ValueError('Case/channel geometry or order changed')
        if not np.isfinite(x).all():raise ValueError('Nonfinite cached input')
        for start in range(0,c,chunk_size):
            mask=valid[start:start+chunk_size];values=x[start:start+chunk_size]
            patch=mask.reshape(-1,64,8);full=patch.all(-1);any_valid=patch.any(-1)
            if not any_valid.any(-1).all():raise ValueError('Unscorable channel has no observed point')
            fallback=~full.any(-1);pool=np.where(fallback[:,None],any_valid,full)
            with torch.no_grad():
                result=model.embed(x_enc=torch.from_numpy(values[:,None]).to(device),
                                   input_mask=torch.from_numpy(mask).to(device),reduction='none').embeddings
                if tuple(result.shape)!=(len(mask),1,64,d_model):raise ValueError('Native embedding geometry')
                weights=torch.from_numpy(pool).to(device)
                features=(result[:,0].float()*weights[:,:,None]).sum(1)/weights.sum(1)[:,None]
                if not torch.isfinite(features).all():raise ValueError('Nonfinite native representation')
                output[i,start*d_model:(start+len(mask))*d_model]=features.cpu().numpy().reshape(-1)
            for local in np.flatnonzero(fallback):
                fallbacks.append(dict(sample_id=row['sample_id'],case_id=row['case_id'],
                                      channel_id=channels[start+int(local)],observed_points=int(mask[local].sum())))
        if i==0 or (i+1)%1000==0 or i+1==len(dataset):
            print(json.dumps(dict(event='classification_embeddings',cases=i+1,total_cases=len(dataset),channels=c)),flush=True)
    return output,dict(fallback_count=len(fallbacks),fallbacks=fallbacks,limitation=LIMITATION,
                       shape=list(output.shape),pooling='mean full-valid native patches; any-valid fallback only if none full')


def cached_embeddings(root,binding,split,model,dataset,d_model):
    """Only complete bound pooled arrays can survive an interrupted SVC fit."""
    if split not in {'train','test'}:raise ValueError('Classification split')
    root=Path(root);root.mkdir(parents=True,exist_ok=True);manifest=safe_relative(root,f'embeddings-{split}.json')
    with run_lock(root):
        if manifest.exists():
            info=json.loads(manifest.read_text(encoding='utf-8'))
            if info['binding']!=binding:raise ValueError('Embedding binding mismatch')
            file=safe_relative(root,info['path'])
            if sha256_file(file)!=info['sha256']:raise ValueError('Embedding checksum mismatch')
            a=np.load(file,mmap_mode='r',allow_pickle=False)
            if list(a.shape)!=info['metadata']['shape'] or a.dtype!=np.float32:raise ValueError('Embedding shape/dtype')
            return a,info['metadata']
        name=f'embeddings-{split}-{uuid.uuid4().hex}.npy';file=safe_relative(root,name)
        shape=(len(dataset),len(dataset[0]['channel_ids'])*d_model)
        a=np.lib.format.open_memmap(file,mode='w+',dtype=np.float32,shape=shape)
        try:_,metadata=embed_cases(model,dataset,d_model,output=a);a.flush()
        finally:a._mmap.close()
        with file.open('r+b') as stream:os.fsync(stream.fileno())
        write_new_json(manifest,dict(binding=binding,path=name,sha256=sha256_file(file),metadata=metadata))
        fsync_directory(root)
        return np.load(file,mmap_mode='r',allow_pickle=False),metadata


def fit_classifier(features,labels):
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    labels=np.asarray(labels)
    if features.ndim!=2 or labels.shape!=(len(features),) or not np.isfinite(features).all():
        raise ValueError('Classifier TRAIN geometry/nonfinite')
    classes,counts=np.unique(labels,return_counts=True)
    if len(classes)<2:raise ValueError('Unscorable TRAIN with fewer than two classes')
    folds=min(5,int(counts.min()));meta=dict(c_grid=C_GRID,n_jobs=1,fit_samples=len(labels),
                                           folds=folds if folds>=2 else 0,kernel='rbf',gamma='scale',sample_cap=None)
    svc=SVC(C=1.,kernel='rbf',gamma='scale',max_iter=10000000)
    if folds<2:
        meta.update(rule='supplement: fixed C=1 when stratified >=2-fold CV infeasible',cv_results=[])
        return svc.fit(features,labels),meta
    search=GridSearchCV(svc,{'C':C_GRID},cv=StratifiedKFold(folds,shuffle=False),n_jobs=1,
                        refit=True,error_score='raise',return_train_score=False)
    search.fit(features,labels)
    meta.update(rule='TRAIN-only stratified accuracy CV, maximum feasible <=5 folds; refit full TRAIN',
                best_c=float(search.best_params_['C']),cv_results=[dict(C=float(c),mean_accuracy=float(mean),
                std_accuracy=float(std)) for c,mean,std in zip(C_GRID,search.cv_results_['mean_test_score'],
                                                               search.cv_results_['std_test_score'])])
    return search.best_estimator_,meta


def _order(dataset,scaler):
    digest=hashlib.sha256();channels=None
    for i in range(len(dataset)):
        row=dataset[i]
        if row['scaler_identity']!=scaler:raise ValueError('Classification scaler identity mismatch')
        if channels is None:channels=row['channel_ids']
        if channels!=row['channel_ids']:raise ValueError('Classification channel order changed')
        record=[row['sample_id'],row['source_id'],row['case_id'],row['channel_ids'],int(row['label'])]
        digest.update(json.dumps(record,separators=(',',':'),ensure_ascii=True).encode()+b'\n')
    return dict(samples=len(dataset),elements=len(dataset),channels=channels,order_sha256=digest.hexdigest())


def _npy(root,prefix,array):
    name=f'{prefix}-{uuid.uuid4().hex}.npy'
    with safe_relative(root,name).open('xb') as file:np.save(file,array,allow_pickle=False);file.flush();os.fsync(file.fileno())
    return name


def run_job(job,context,stage='all'):
    if excluded(job['dataset_id']):return dict(status='excluded',dataset_id=job['dataset_id'],reason='explicit UEA user exclusion')
    if stage not in {'all','test-only'} or job['kind']!='classification' or job.get('mode','svm')!='svm':
        raise ValueError('Classification stage/kind/mode')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',job['job_id']):raise ValueError('Unsafe job ID')
    payload=load_final(context,loader=load_checkpoint);cache=context['cache'];group=cache.group(job['group_id'])
    if group['dataset_id']!=job['dataset_id']:raise ValueError('Canonical dataset/group mismatch')
    data={s:cache.dataset('classification',s,job['group_id']) for s in ('train','test')}
    if any(not len(ds) for ds in data.values()):raise ValueError('Empty official classification split')
    scaler=group['scalers']['classification']['identity'];order={s:_order(ds,scaler) for s,ds in data.items()}
    if order['train']['channels']!=order['test']['channels']:raise ValueError('TRAIN/TEST channel order differs')
    import sklearn
    binding=dict(run_identity=payload['run_identity'],checkpoint_sha256=payload['_recovery']['checkpoint_sha256'],
        job_id=job['job_id'],kind='classification',mode='svm',dataset_id=job['dataset_id'],group_id=job['group_id'],
        model_config_sha256=fingerprint(context['model_config']),cache_identity=cache.identity,
        view_identity={s:ds.identity for s,ds in data.items()},case_order_identity=order,scaler_identity=scaler,
        logical_batch=1,execution_profile=dict(device=str(context['device']),precision='float32',channel_chunk=64,
        nested_workers=0,n_jobs=1,torch_version=str(torch.__version__),numpy_version=np.__version__,sklearn_version=sklearn.__version__,
        evaluation_seed=context.get('evaluation_seed',13)),
        head_shape=[len(order['train']['channels'])*context['model_config']['d_model']],
        metric_protocol=dict(name='official TEST accuracy',kernel='rbf',c_grid=C_GRID,gamma='scale',max_folds=5,
        cv_scope='official TRAIN only; refit all TRAIN; no sample cap',scaler='prepared official TRAIN only',
        pooling='native full-valid patch mean per channel then concatenate',fallback=LIMITATION))
    root=safe_relative(Path(context['jobs_root']),job['job_id'])
    with run_lock(root):
        fit=verified_fit(root,binding)
        if fit is None and (root/'fit.json').exists():raise ValueError('Existing classifier fit binding/checksum mismatch')
        if fit is None and stage=='test-only':return dict(status='missing-fit',job_id=job['job_id'])
        test=verified_test(root,binding)
        if test is not None:return dict(status='complete',job_id=job['job_id'],fit=fit,test=test,reused=True)
        if (root/'test.json').exists():raise ValueError('Existing TEST commit corrupt or mismatched')
        model=build_native(Path(context['repo']),context['model_config'],'embedding')
        provenance=model.moment_base_provenance;trained=payload['settings']['model']
        if any(provenance[k]!=trained[k] for k in ('source_sha256','model_config_sha256')):
            raise ValueError('Native/config differs from final pretraining binding')
        transfer_backbone(model,payload['model_state_dict']);model.to(context['device']);model.eval()
        for p in model.parameters():p.requires_grad_(False)
        features={};embedding_meta={}
        for split,ds in data.items():features[split],embedding_meta[split]=cached_embeddings(root,binding,split,model,ds,context['model_config']['d_model'])
        import joblib
        if fit is None:
            labels=np.asarray([int(data['train'][i]['label']) for i in range(len(data['train']))],np.int64)
            classifier,cv=fit_classifier(features['train'],labels)
            name=f'classifier-{uuid.uuid4().hex}.joblib'
            with safe_relative(root,name).open('xb') as file:joblib.dump(classifier,file);file.flush();os.fsync(file.fileno())
            files={'head':name}
            for split in data:
                info=json.loads((root/f'embeddings-{split}.json').read_text(encoding='utf-8'))
                files[f'embeddings_{split}']=info['path'];files[f'embedding_manifest_{split}']=f'embeddings-{split}.json'
                order_name=f'order-{split}-{uuid.uuid4().hex}.jsonl'
                with safe_relative(root,order_name).open('x',encoding='utf-8',newline='\n') as file:
                    for row in data[split]:file.write(json.dumps(dict(sample_id=row['sample_id'],case_id=row['case_id'],
                        source_id=row['source_id'],channel_ids=row['channel_ids'],label=int(row['label'])),ensure_ascii=True)+'\n')
                    file.flush();os.fsync(file.fileno())
                files[f'order_{split}']=order_name
            fit=commit_fit(root,binding,dict(files=files,cv=cv,embeddings=embedding_meta,fit_performed=True,
                                            classifier_serialization='joblib; deserialize only own checksum-verified fit'))
        else:
            # Verification has already checked every payload before executable sklearn deserialization.
            classifier=joblib.load(safe_relative(root,fit['files']['head']['path']))
        predictions=np.asarray(classifier.predict(features['test']),np.int64)
        labels=np.asarray([int(data['test'][i]['label']) for i in range(len(data['test']))],np.int64)
        if predictions.shape!=labels.shape:raise ValueError('Classifier TEST coverage mismatch')
        actual=_order(data['test'],scaler)
        name=_npy(root,'predictions',predictions)
        test=commit_test(root,binding,dict(files={'predictions':name},fit_commit_sha256=fit['commit_sha256'],
            expected_coverage=order['test'],actual_coverage=actual,expected_elements=len(labels),actual_elements=len(predictions),
            metrics=dict(count=len(labels),accuracy=float(np.mean(predictions==labels)),correct=int(np.sum(predictions==labels))),
            embeddings=embedding_meta,truth='bound official TEST label and order file in verified fit',prediction_dtype='int64-npy'))
        return dict(status='complete',job_id=job['job_id'],fit=fit,test=test,reused=False)
