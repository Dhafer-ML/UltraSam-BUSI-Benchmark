
from mmengine.hooks import Hook
from mmdet.registry import HOOKS


@HOOKS.register_module(force=True)
class PartialFineTuneUltraSamBackboneHook(Hook):
    '''Freeze early ViTSAM blocks and fine-tune the final blocks + output neck.'''
    priority = "VERY_HIGH"

    def __init__(self, unfreeze_last_n=4):
        self.unfreeze_last_n = int(unfreeze_last_n)

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, "module") else model

    def _configure_backbone(self, runner):
        model = self._unwrap(runner.model)
        if not hasattr(model, "backbone"):
            raise AttributeError("UltraSam model has no backbone.")
        backbone = model.backbone
        if not hasattr(backbone, "layers"):
            raise AttributeError("ViTSAM backbone has no 'layers' ModuleList.")

        # Freeze the complete image encoder first.
        for p in backbone.parameters():
            p.requires_grad_(False)

        n_layers = len(backbone.layers)
        n = max(0, min(self.unfreeze_last_n, n_layers))
        first_trainable = n_layers - n
        for idx in range(first_trainable, n_layers):
            for p in backbone.layers[idx].parameters():
                p.requires_grad_(True)

        # The SAM feature projection/output neck should adapt with the last blocks.
        if n > 0 and hasattr(backbone, "channel_reduction"):
            for p in backbone.channel_reduction.parameters():
                p.requires_grad_(True)

        # Keep frozen modules in eval mode, while trainable late blocks can train.
        if hasattr(backbone, "patch_embed"):
            backbone.patch_embed.eval()
        if hasattr(backbone, "drop_after_pos"):
            backbone.drop_after_pos.eval()
        for idx in range(first_trainable):
            backbone.layers[idx].eval()

        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        bb_trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
        runner.logger.info(
            "[PARTIAL TRANSFER] ViTSAM layers "
            f"{first_trainable}..{n_layers-1} + channel_reduction trainable; "
            f"backbone trainable params={bb_trainable:,}; "
            f"all trainable params={trainable:,}/{total:,} "
            f"({100.0 * trainable / max(total,1):.2f}%)."
        )

    def before_train(self, runner):
        self._configure_backbone(runner)

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        model = self._unwrap(runner.model)
        backbone = model.backbone
        n_layers = len(backbone.layers)
        first_trainable = n_layers - max(0, min(self.unfreeze_last_n, n_layers))
        if hasattr(backbone, "patch_embed"):
            backbone.patch_embed.eval()
        if hasattr(backbone, "drop_after_pos"):
            backbone.drop_after_pos.eval()
        for idx in range(first_trainable):
            backbone.layers[idx].eval()
