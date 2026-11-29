
from mmengine.hooks import Hook
from mmdet.registry import HOOKS
@HOOKS.register_module(force=True)
class LoRATrainabilityAuditHook(Hook):
    priority='VERY_HIGH'
    def before_train(self,runner):
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        total=sum(p.numel() for p in model.parameters()); train=sum(p.numel() for p in model.parameters() if p.requires_grad)
        lora=sum(p.numel() for n,p in model.backbone.named_parameters() if 'lora_' in n and p.requires_grad)
        bad=[n for n,p in model.backbone.named_parameters() if 'lora_' not in n and p.requires_grad]
        frozen=[n for n,p in model.backbone.named_parameters() if 'lora_' in n and not p.requires_grad]
        runner.logger.info(f'[LORA AUDIT] trainable={train:,}/{total:,} ({100*train/max(total,1):.2f}%); LoRA trainable={lora:,}; qkv_layers={getattr(model.backbone,"lora_replaced_qkv_layers","NA")}.')
        if lora!=147456: raise RuntimeError(f'Expected 147456 LoRA params, got {lora}')
        if bad: raise RuntimeError('Non-LoRA encoder params trainable: '+str(bad[:20]))
        if frozen: raise RuntimeError('LoRA params frozen: '+str(frozen[:20]))
        if getattr(model.backbone,'lora_replaced_qkv_layers',None)!=12: raise RuntimeError('Expected 12 LoRA layers')
