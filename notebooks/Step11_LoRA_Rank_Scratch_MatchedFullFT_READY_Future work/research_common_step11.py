"""Dedicated helper for Step 11: LoRA-rank, scratch, and matched full fine-tuning."""
import os, sys, json, re, subprocess, hashlib, time
from pathlib import Path
import pandas as pd
import numpy as np
ROOT = Path(os.environ.get('BUSI_PROJECT_ROOT', '/workspace/busi_project' if Path('/workspace/busi_project').exists() else r'C:\Users\pro\Breast cancer aldubayani models')).resolve()
BENCH = ROOT/'busi_clean_benchmark'
HOME = ROOT/'Advanced models'/'Ultrasam'
REPO = next((p.resolve() for p in (HOME/'UltraSam-main', HOME, HOME/'UltraSam', ROOT/'UltraSam', ROOT/'UltraSam-main', Path.cwd()) if (p/'configs'/'UltraSAM').exists() and (p/'endosam').exists()), None)
if REPO is None: raise FileNotFoundError(f'UltraSam repo not found under {ROOT}; set BUSI_PROJECT_ROOT before import')
sys.path.insert(0,str(REPO))
os.environ['PYTHONPATH']=str(REPO)+os.pathsep+os.environ.get('PYTHONPATH','')
BASE=REPO/'configs/UltraSAM/UltraSAM_full/UltraSAM_box_refine.py'
ASSET=HOME/'_assets'/'UltraSam.pth'
INTERNAL=BENCH/'ultrasam_box_prompt_transfer'/'coco'
EXTERNAL=BENCH/'external_BUSI_WHU'/'coco'
OUT=BENCH/'research_extension'; OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[1893710234,1336012186,20261124]
from mmengine.config import Config
from copy import deepcopy

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,default=str),encoding='utf-8'); t.replace(p)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def validate_data(root, split, expected=None):
    p=root/split/f'{split}.json'; d=readj(p); ids=[int(x['id']) for x in d['images']]; assert len(ids)==len(set(ids)); assert len(d['categories'])==1 and d['categories'][0]['name']=='object'
    if expected is not None: assert len(ids)==expected,(p,len(ids),expected)
    assert set(ids)=={int(a['image_id']) for a in d['annotations']},'Expected lesion-only COCO'
    for x in d['images']: assert (root/split/'images'/x['file_name']).is_file(),x['file_name']
    return p,d

def best_exact(work, iteration=None):
    work=Path(work)
    if iteration is not None:
        p=work/f'best_busi_Dice_iter_{int(iteration)}.pth'
        if not p.is_file(): raise FileNotFoundError(f'Missing exact validation checkpoint: {p}; no fallback to last iteration')
        return p.resolve()
    choices=list(work.glob('best_busi_Dice_iter_*.pth'))
    if len(choices)!=1: raise RuntimeError(f'Expected exactly one validation-best file in {work}: {choices}')
    return choices[0].resolve()

def model_inventory(overrides=None):
    # Explicit overrides keyed by (method,seed); user must establish checkpoint provenance.
    overrides=overrides or {}; rows=[]; missing=[]
    def add(method,seed,work,it=None,kind='base'):
        try:
            if (method,seed) in overrides:
                p=Path(overrides[method,seed]).resolve(); assert p.is_file()
                if it is not None and p.name!=f'best_busi_Dice_iter_{it}.pth': raise ValueError('Override iteration mismatch')
            elif method=='UltraSam_zero':
                p=ASSET; assert p.is_file(),p
            else: p=best_exact(work,it)
            rows.append(dict(method=method,seed=seed,checkpoint=str(p),kind=kind))
        except Exception as e: missing.append(dict(method=method,seed=seed,reason=str(e)))
    add('UltraSam_zero',0,None)
    add('full_ft',535457133,BENCH/'ultrasam_box_prompt_full_finetune'/'seed42'/'official_work_fullft',5500)
    for s in SEEDS:
        for method,tag,kind in [('frozen_ultrasam','ultrasam_frozen','base'),('sam_encoder','sam_sa1b_frozen','base'),('lora_r4','', 'lora')]:
            rd=(BENCH/'step4_ultrasam_lora_qv_rank4'/f'runtime_seed_{s}' if method=='lora_r4' else BENCH/'step3_matched_seed_repeats'/tag/f'runtime_seed_{s}')
            j=rd/('step4_result.json' if method=='lora_r4' else 'step3_result.json')
            if method=='frozen_ultrasam' and s==1893710234 and not j.exists():
                add(method,s,BENCH/'ultrasam_box_prompt_transfer'/'seed42'/'official_work',6500); continue
            if method=='sam_encoder' and s==1336012186 and not j.exists():
                add(method,s,BENCH/'sam_vitb_frozen_encoder_control'/'seed42'/'official_work_sam_encoder',6000); continue
            if not j.exists(): missing.append(dict(method=method,seed=s,reason=f'Missing {j}')); continue
            r=readj(j); assert int(r['seed'])==s
            add(method,s,rd/'work',int(r['best_iter']),kind)
    return rows,missing

METRIC_CODE='''import csv
from pathlib import Path
from mmdet.registry import METRICS
from busi_ultrasam_metric import BUSISegMetric
@METRICS.register_module(force=True)
class ResearchPerImageMetric(BUSISegMetric):
    def __init__(self, output_csv, **kwargs):
        super().__init__(**kwargs); self.output_csv=output_csv
    def compute_metrics(self, results):
        ids=[int(r['img_id']) for r in results]
        if len(ids)!=len(set(ids)) or set(ids)!=set(self.coco.getImgIds()) or any(r['missing_gt'] for r in results):
            raise RuntimeError('Missing/duplicate case or empty reference mask')
        p=Path(self.output_csv); p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
        return super().compute_metrics(results)
'''
AUDIT_CODE='''import json,time,torch
from pathlib import Path
from mmengine.hooks import Hook
from mmdet.registry import HOOKS

@HOOKS.register_module(force=True)
class ResearchAuditHook(Hook):
    def __init__(
        self,
        output,
        checkpoint=None,
        mode='generic',
        expected_lora_params=None,
    ):
        self.output=str(output)
        self.checkpoint=checkpoint
        self.mode=str(mode)
        self.expected_lora_params=expected_lora_params

    @staticmethod
    def _model(runner):
        return runner.model.module if hasattr(runner.model,'module') else runner.model

    def before_test(self,runner):
        # Timing/memory only. Checkpoint provenance is handled outside the runner.
        self.times=[]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    def before_test_iter(self,runner,batch_idx,data_batch=None):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t=time.perf_counter()

    def after_test_iter(self,runner,batch_idx,data_batch=None,outputs=None):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.times.append(time.perf_counter()-self.t)

    def after_test(self,runner):
        import numpy as np
        d=dict(
            n=len(self.times),
            mean_batch_seconds=float(np.mean(self.times[5:] or self.times)),
            warmup_excluded=5 if len(self.times)>5 else 0,
            peak_allocated_bytes=(
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available() else None
            ),
            gpu=(
                torch.cuda.get_device_name()
                if torch.cuda.is_available() else 'CPU'
            ),
            torch=torch.__version__,
            checkpoint=str(self.checkpoint) if self.checkpoint else None,
        )
        Path(self.output).write_text(json.dumps(d,indent=2))

    def before_train(self,runner):
        self.start=time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        m=self._model(runner)
        total=sum(p.numel() for p in m.parameters())
        trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)
        encoder_total=sum(p.numel() for p in m.backbone.parameters())
        encoder_trainable=sum(
            p.numel() for p in m.backbone.parameters() if p.requires_grad
        )
        lora_trainable=sum(
            p.numel()
            for n,p in m.backbone.named_parameters()
            if 'lora_' in n and p.requires_grad
        )

        if self.mode=='lora':
            bad=[
                n for n,p in m.backbone.named_parameters()
                if 'lora_' not in n and p.requires_grad
            ]
            frozen_lora=[
                n for n,p in m.backbone.named_parameters()
                if 'lora_' in n and not p.requires_grad
            ]
            if bad:
                raise RuntimeError(
                    'Non-LoRA encoder params are trainable: '+str(bad[:20])
                )
            if frozen_lora:
                raise RuntimeError(
                    'LoRA params are frozen: '+str(frozen_lora[:20])
                )
            if (
                self.expected_lora_params is not None
                and int(lora_trainable)!=int(self.expected_lora_params)
            ):
                raise RuntimeError(
                    f'Expected {self.expected_lora_params} LoRA params, '
                    f'got {lora_trainable}'
                )

        elif self.mode in ('full_ft','scratch'):
            frozen=[n for n,p in m.named_parameters() if not p.requires_grad]
            if frozen:
                raise RuntimeError(
                    f'{self.mode} expects every model parameter trainable; '
                    f'first frozen names: {frozen[:20]}'
                )

        self.counts=dict(
            total=int(total),
            trainable=int(trainable),
            encoder_total=int(encoder_total),
            encoder_trainable=int(encoder_trainable),
            lora_trainable=int(lora_trainable),
            mode=self.mode,
        )

        runner.logger.info(
            '[STEP11 AUDIT] '
            f'mode={self.mode}; trainable={trainable:,}/{total:,}; '
            f'encoder_trainable={encoder_trainable:,}/{encoder_total:,}; '
            f'lora={lora_trainable:,}'
        )

    def after_train(self,runner):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        d=dict(
            **self.counts,
            elapsed_seconds=float(time.perf_counter()-self.start),
            peak_allocated_bytes=(
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available() else None
            ),
            gpu=(
                torch.cuda.get_device_name()
                if torch.cuda.is_available() else 'CPU'
            ),
            torch=torch.__version__,
        )

        p=Path(self.output)
        p.parent.mkdir(parents=True,exist_ok=True)

        # Preserve timing across interrupted/resumed segments.
        previous=[]
        if p.exists():
            try:
                old=json.loads(p.read_text(encoding='utf-8'))
                previous=old if isinstance(old,list) else [old]
            except Exception:
                previous=[]

        previous.append(d)
        p.write_text(json.dumps(previous,indent=2),encoding='utf-8')
'''
def install_modules():
    for name,src in [('research_per_image_metric',METRIC_CODE),('research_audit_hook',AUDIT_CODE)]:
        p=REPO/(name+'.py'); p.write_text(src,encoding='utf-8')

def base_config():
    c=Config.fromfile(str(BASE)); imports=list(c.custom_imports['imports'])
    for x in ['busi_ultrasam_metric','research_per_image_metric','research_audit_hook']:
        if x not in imports: imports.append(x)
    c.custom_imports=dict(imports=imports,allow_failed_imports=False); c.default_scope='mmdet'; return c

def pipeline():
    return [dict(file_client_args=dict(backend='disk'),type='LoadImageFromFile'),dict(keep_ratio=True,scale=(1024,1024),type='FixScaleResize'),dict(type='LoadAnnotations',with_bbox=True,with_mask=True),dict(get_center_point=True,normalize=False,number_of_points=[1],test=True,type='GetPointFromBox'),dict(max_jitter=0.,normalize=False,test=True,type='GetPointBox'),dict(prompt_probabilities=[0.,1.],type='GetPromptType'),dict(meta_keys=('img_id','img_path','ori_shape','img_shape','scale_factor'),type='PackPointDetInputs')]
def eval_config(root, spec, rd, prompt_ann=None, true_ann=None):
    c=base_config(); ck=Path(spec['checkpoint']).resolve(); assert ck.is_file(); rd.mkdir(parents=True,exist_ok=True)
    if spec['kind']=='lora':
        c.custom_imports.imports.append('busi_lora_vitsam'); c.model.backbone.update(type='mmpretrain.LoRAViTSAM',lora_rank=spec.get('rank',4),lora_alpha=float(spec.get('rank',4)),lora_dropout=0.)
    elif spec['kind']=='lora_extended':
        c.custom_imports.imports.append('research_lora_extended'); c.model.backbone.update(type='mmpretrain.ResearchLoRAViTSAM',lora_rank=spec['rank'],lora_alpha=float(spec['rank']),lora_targets=spec['targets'])
    ann=root/'test'/'test.json'; prompt_ann=Path(prompt_ann or ann).resolve(); true_ann=Path(true_ann or ann).resolve()
    c.test_dataloader=dict(batch_size=1,num_workers=0,persistent_workers=False,drop_last=False,sampler=dict(type='DefaultSampler',shuffle=False),dataset=dict(type='CocoDataset',data_root=str(root.resolve()),ann_file=str(prompt_ann),data_prefix=dict(img='test/images/'),metainfo=dict(classes=('object',)),pipeline=pipeline(),test_mode=True))
    c.test_evaluator=[dict(type='CocoMetric',ann_file=str(true_ann),metric=['bbox','segm'],classwise=True),dict(type='ResearchPerImageMetric',ann_file=str(true_ann),output_csv=str(rd/'per_image.csv'),prefix='busi')]
    c.custom_hooks=[dict(type='MonkeyPatchHook'),dict(type='ResearchAuditHook',output=str(rd/'inference_efficiency.json'),checkpoint=str(ck))]
    c.test_cfg=dict(type='TestLoop'); c.load_from=None; c.resume=False; c.work_dir=str(rd); c.randomness=dict(seed=int(spec['seed']),diff_rank_seed=False,deterministic=False)
    p=rd/'config.py'; c.dump(str(p)); return p

def stream(args,log,append=False):
    log=Path(log)
    log.parent.mkdir(parents=True,exist_ok=True)

    env=os.environ.copy()
    env['PYTHONPATH']=str(REPO)+os.pathsep+env.get('PYTHONPATH','')

    cmd=[sys.executable,'-m','mim',*args]
    print('COMMAND:')
    print(' '.join(f'"{str(x)}"' if ' ' in str(x) else str(x) for x in cmd))

    lines=[]
    with log.open(
        'a' if append else 'w',
        encoding='utf-8',
        errors='replace'
    ) as f:
        proc=subprocess.Popen(
            cmd,
            cwd=str(REPO),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors='replace',
            bufsize=1,
        )
        for line in proc.stdout:
            print(line,end='')
            f.write(line)
            f.flush()
            lines.append(line)

    rc=proc.wait()
    if rc!=0:
        tail=''.join(lines[-180:])
        print('\\n'+'#'*100)
        print('PROCESS FAILED — LAST 180 LINES')
        print('#'*100)
        print(tail)
        print('#'*100)
        print('Full log:',log)
        raise RuntimeError(f'Command failed with return code {rc}: {log}')

    return ''.join(lines)

def evaluate(root,spec,rd,prompt_ann=None,true_ann=None):
    install_modules(); rd=Path(rd); rd.mkdir(parents=True,exist_ok=True)
    cfg=eval_config(root,spec,rd,prompt_ann,true_ann)
    ck=Path(spec['checkpoint']); a=Path(prompt_ann or root/'test/test.json'); b=Path(true_ann or root/'test/test.json')
    signature=dict(checkpoint_sha256=digest(ck),prompt_sha256=digest(a),gt_sha256=digest(b),config_sha256=digest(cfg),metric_sha256=digest(REPO/'busi_ultrasam_metric.py'),helper_sha256=digest(Path(__file__)))
    result=rd/'result.json'; csv=rd/'per_image.csv'
    if result.exists() and csv.exists() and readj(result).get('signature')==signature: return readj(result)
    if result.exists(): result.unlink()
    stream(['test','mmdet',str(cfg),'--checkpoint',str(ck),'--work-dir',str(rd)],rd/'test.log')
    d=pd.read_csv(csv); expected={x['id'] for x in readj(b)['images']}; assert set(d.img_id)==expected and len(d)==len(expected)
    txt=re.sub(r'\x1b\[[0-9;]*m','',(rd/'test.log').read_text(encoding='utf-8'))
    lines=[x for x in txt.splitlines() if 'Iter(test)' in x and 'coco/segm_mAP:' in x]; assert lines,'Missing AP output'
    ap={k:float(re.search(re.escape(k)+r':\s*([0-9.\-]+)',lines[-1]).group(1)) for k in ['coco/segm_mAP','coco/segm_mAP_50','coco/segm_mAP_75']}
    r=dict(**spec,n=len(d),**{k:float(d[k].mean()) for k in ['Dice','IoU','Precision','Recall','Specificity','Accuracy']},**ap,signature=signature,checkpoint_bytes=ck.stat().st_size,per_image_csv=str(csv)); writej(result,r); return r

LORA_CODE='''import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmpretrain.models.backbones import ViTSAM
from mmpretrain.registry import MODELS
class ResearchQKV(nn.Module):
    def __init__(self,linear,rank,alpha,targets):
        super().__init__(); self.d=linear.in_features; assert linear.out_features==3*self.d
        self.weight=nn.Parameter(linear.weight.detach().clone(),requires_grad=False)
        self.register_parameter('bias',None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),requires_grad=False))
        self.scale=alpha/rank; self.targets=targets
        for k in targets:
            a=nn.Linear(self.d,rank,bias=False); b=nn.Linear(rank,self.d,bias=False)
            nn.init.kaiming_uniform_(a.weight,a=math.sqrt(5)); nn.init.zeros_(b.weight)
            setattr(self,'lora_A_'+k,a); setattr(self,'lora_B_'+k,b)
    def forward(self,x):
        parts=list(F.linear(x,self.weight,self.bias).split(self.d,dim=-1))
        for k in self.targets:
            i='qkv'.index(k); parts[i]=parts[i]+getattr(self,'lora_B_'+k)(getattr(self,'lora_A_'+k)(x))*self.scale
        return torch.cat(parts,dim=-1)
@MODELS.register_module(force=True)
class ResearchLoRAViTSAM(ViTSAM):
    def __init__(self,lora_rank=4,lora_alpha=4.,lora_targets='qv',**kwargs):
        super().__init__(**kwargs); assert len(self.layers)==12 and lora_rank>0 and lora_targets in ('q','v','qv','qkv')
        for layer in self.layers: layer.attn.qkv=ResearchQKV(layer.attn.qkv,lora_rank,lora_alpha,lora_targets)
        for n,p in self.named_parameters(): p.requires_grad=('lora_' in n)
        assert sum(p.numel() for p in self.parameters() if p.requires_grad)==12*2*768*lora_rank*len(lora_targets)
'''
def install_lora():
    (REPO/'research_lora_extended.py').write_text(LORA_CODE,encoding='utf-8')

def remove_pretraining(obj):
    if isinstance(obj,dict):
        if 'pretrained' in obj:
            obj['pretrained']=None

        if 'init_cfg' in obj:
            init_cfg=obj.get('init_cfg')

            def is_pretrained(x):
                return (
                    isinstance(x,dict)
                    and str(x.get('type','')).lower()=='pretrained'
                )

            if is_pretrained(init_cfg):
                obj['init_cfg']=None
            elif isinstance(init_cfg,(list,tuple)):
                cleaned=[x for x in init_cfg if not is_pretrained(x)]
                obj['init_cfg']=cleaned if cleaned else None

        for value in obj.values():
            remove_pretraining(value)

    elif isinstance(obj,(list,tuple)):
        for value in obj:
            remove_pretraining(value)

def find_pretraining(obj,path='model'):
    refs=[]
    if isinstance(obj,dict):
        if obj.get('pretrained') not in (None,False,''):
            refs.append((path+'.pretrained',obj.get('pretrained')))

        init_cfg=obj.get('init_cfg')
        items=init_cfg if isinstance(init_cfg,(list,tuple)) else [init_cfg]
        for i,item in enumerate(items):
            if (
                isinstance(item,dict)
                and str(item.get('type','')).lower()=='pretrained'
            ):
                refs.append((f'{path}.init_cfg[{i}]',item))

        for k,v in obj.items():
            refs.extend(find_pretraining(v,f'{path}.{k}'))

    elif isinstance(obj,(list,tuple)):
        for i,v in enumerate(obj):
            refs.extend(find_pretraining(v,f'{path}[{i}]'))

    return refs

def train_config(root,spec,rd,max_iters=10000):
    install_modules()
    install_lora()

    rd=Path(rd)
    rd.mkdir(parents=True,exist_ok=True)
    wd=rd/'work'
    wd.mkdir(exist_ok=True)

    c=base_config()
    c.custom_hooks=[dict(type='MonkeyPatchHook')]

    mode='generic'
    expected_lora=None

    if spec['kind']=='lora_extended':
        c.custom_imports.imports.append('research_lora_extended')
        c.model.backbone.update(
            type='mmpretrain.ResearchLoRAViTSAM',
            lora_rank=int(spec['rank']),
            lora_alpha=float(spec['rank']),
            lora_targets=spec['targets'],
        )
        mode='lora'
        # ViT-B: 12 blocks × 2 matrices per target × 768 × rank × n_targets.
        expected_lora=12*2*768*int(spec['rank'])*len(spec['targets'])

    elif spec['kind']=='lora':
        c.custom_imports.imports.append('busi_lora_vitsam')
        c.model.backbone.update(
            type='mmpretrain.LoRAViTSAM',
            lora_rank=4,
            lora_alpha=4.,
            lora_dropout=0.,
        )
        mode='lora'
        expected_lora=147456

    elif spec.get('freeze'):
        c.custom_imports.imports.append('busi_transfer_hook')
        c.custom_hooks.append(dict(type='FreezeUltraSamBackboneHook'))
        mode='frozen'

    elif spec.get('scratch'):
        mode='scratch'

    else:
        mode='full_ft'

    audit_path=rd/'training_efficiency.json'
    c.custom_hooks.append(
        dict(
            type='ResearchAuditHook',
            output=str(audit_path),
            mode=mode,
            expected_lora_params=expected_lora,
        )
    )

    c.load_from=None if spec.get('scratch') else str(ASSET.resolve())
    c.resume=False

    if spec.get('scratch'):
        remove_pretraining(c.model)
        refs=find_pretraining(c.model)
        if refs:
            raise RuntimeError(
                'Scratch config still has pretrained initialization: '
                +str(refs[:20])
            )
    else:
        assert ASSET.is_file(),ASSET

    c.randomness=dict(
        seed=int(spec['seed']),
        diff_rank_seed=False,
        deterministic=False,
    )

    c.env_cfg=dict(
        cudnn_benchmark=False,
        mp_cfg=dict(
            mp_start_method='spawn',
            opencv_num_threads=0,
        ),
    )

    for split in ('train','val','test'):
        ann,_=validate_data(root,split)
        dl=c[f'{split}_dataloader']
        dl.update(
            batch_size=1,
            num_workers=0,
            persistent_workers=False,
        )
        dl.dataset.update(
            data_root=str(root.resolve()),
            ann_file=str(ann.resolve()),
            data_prefix=dict(img=f'{split}/images/'),
            metainfo=dict(classes=('object',)),
        )
        if split!='train':
            dl.dataset.pipeline=pipeline()

    c.optim_wrapper.accumulative_counts=8

    c.train_cfg=dict(
        type='IterBasedTrainLoop',
        max_iters=max_iters,
        val_interval=500,
    )

    c.param_scheduler=[
        dict(
            type='LinearLR',
            start_factor=.1,
            by_epoch=False,
            begin=0,
            end=250,
        ),
        dict(
            type='MultiStepLR',
            begin=0,
            end=max_iters,
            by_epoch=False,
            milestones=[int(.7*max_iters),int(.9*max_iters)],
            gamma=.1,
        ),
    ]

    for split in ('val','test'):
        ann=str((root/split/f'{split}.json').resolve())
        c[f'{split}_evaluator']=[
            dict(
                type='CocoMetric',
                ann_file=ann,
                metric=['bbox','segm'],
                classwise=True,
            ),
            dict(
                type='BUSISegMetric',
                ann_file=ann,
                prefix='busi',
            ),
        ]

    c.default_hooks.checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=500,
        max_keep_ckpts=2,
        save_best='busi/Dice',
        rule='greater',
        save_optimizer=True,
    )

    c.default_hooks.logger=dict(
        type='LoggerHook',
        interval=50,
        log_metric_by_epoch=False,
    )

    c.work_dir=str(wd)
    p=rd/'train_config.py'
    c.dump(str(p))

    # Parse-back audit.
    parsed=Config.fromfile(str(p))
    assert parsed.train_cfg.max_iters==max_iters
    assert parsed.train_cfg.val_interval==500
    assert parsed.default_hooks.checkpoint.save_best=='busi/Dice'

    if spec.get('scratch'):
        assert parsed.load_from is None
        refs=find_pretraining(parsed.model)
        if refs:
            raise RuntimeError(
                'Dumped scratch config still has pretrained refs: '
                +str(refs[:20])
            )

    return p,wd

def train(root,spec,rd,max_iters=10000):
    rd=Path(rd)
    cfg,wd=train_config(root,spec,rd,max_iters)

    sig=dict(
        spec=spec,
        config=digest(cfg),
        data={
            s:digest(root/s/f'{s}.json')
            for s in ('train','val','test')
        },
        init=(
            None
            if spec.get('scratch')
            else digest(ASSET)
        ),
        code=digest(Path(__file__)),
    )

    lock=rd/'training_signature.json'

    if lock.exists() and readj(lock)!=sig:
        raise RuntimeError(
            f'Run signature changed: {rd}; use a fresh directory'
        )

    if not lock.exists() and list(wd.glob('*.pth')):
        raise RuntimeError(
            'Untracked checkpoints exist; use a fresh directory'
        )

    writej(lock,sig)

    iters=[
        (int(m.group(1)),p)
        for p in wd.glob('iter_*.pth')
        if (m:=re.fullmatch(r'iter_(\\d+)\\.pth',p.name))
    ]

    last=max(
        iters,
        default=(0,None),
        key=lambda x:x[0],
    )

    args=[
        'train',
        'mmdet',
        str(cfg),
        '--work-dir',
        str(wd),
    ]

    if last[0]<max_iters:
        if last[1]:
            args += ['--resume',str(last[1])]
            print('RESUME',spec['method'],spec['seed'],last[1].name)
        else:
            print('START',spec['method'],spec['seed'])

        stream(
            args,
            rd/'train.log',
            append=bool(last[1]),
        )

    if not (rd/'train.log').is_file():
        raise FileNotFoundError(rd/'train.log')

    log=re.sub(
        r'\\x1b\\[[0-9;]*m',
        '',
        (rd/'train.log').read_text(
            encoding='utf-8',
            errors='replace'
        ),
    )

    matches=re.findall(
        r'best checkpoint with\\s+([0-9.]+)\\s+'
        r'busi/Dice at\\s+(\\d+)\\s+iter',
        log,
        re.I,
    )

    if not matches:
        raise RuntimeError(
            f'Cannot verify validation-best checkpoint from {rd/"train.log"}'
        )

    best_val,best_iter=max(
        [(float(v),int(i)) for v,i in matches],
        key=lambda x:x[0],
    )

    ck=best_exact(wd,best_iter)

    eval_spec=dict(
        **spec,
        checkpoint=str(ck),
    )

    r=evaluate(
        root,
        eval_spec,
        rd/'test',
    )

    r.update(
        best_iter=int(best_iter),
        val_Dice=float(best_val),
    )

    # Aggregate training timing over resume segments.
    eff_path=rd/'training_efficiency.json'
    if eff_path.is_file():
        eff=readj(eff_path)
        segments=eff if isinstance(eff,list) else [eff]
        r['training_segments']=len(segments)
        r['training_elapsed_seconds']=float(
            sum(float(x.get('elapsed_seconds',0.0)) for x in segments)
        )
        peaks=[
            int(x['peak_allocated_bytes'])
            for x in segments
            if x.get('peak_allocated_bytes') is not None
        ]
        r['peak_training_gpu_bytes']=max(peaks) if peaks else None
        last_eff=segments[-1]
        for src_key,dst_key in [
            ('total','total_params'),
            ('trainable','trainable_params'),
            ('encoder_total','encoder_total_params'),
            ('encoder_trainable','encoder_trainable_params'),
            ('lora_trainable','lora_trainable_params'),
        ]:
            if src_key in last_eff:
                r[dst_key]=last_eff[src_key]

    writej(
        rd/'test'/'result.json',
        r,
    )

    return r

