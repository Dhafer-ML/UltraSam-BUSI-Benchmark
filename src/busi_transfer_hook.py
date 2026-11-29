
from mmengine.hooks import Hook
from mmdet.registry import HOOKS


@HOOKS.register_module(force=True)
class FreezeUltraSamBackboneHook(Hook):
    priority = "VERY_HIGH"

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, "module") else model

    def _freeze_backbone(self, runner):
        model = self._unwrap(runner.model)
        if not hasattr(model, "backbone"):
            raise AttributeError(
                "UltraSam model has no backbone; cannot freeze image encoder."
            )

        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)

        model.backbone.eval()

    def before_train(self, runner):
        self._freeze_backbone(runner)

        model = self._unwrap(runner.model)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in model.backbone.parameters())

        runner.logger.info(
            "[TRANSFER LEARNING] ViTSAM image backbone frozen. "
            f"Frozen backbone params={frozen:,}; "
            f"trainable params={trainable:,}/{total:,}; "
            f"trainable percent={100.0 * trainable / max(total, 1):.2f}%."
        )

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        model = self._unwrap(runner.model)
        model.backbone.eval()
