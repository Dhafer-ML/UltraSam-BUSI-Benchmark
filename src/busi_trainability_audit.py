
from mmengine.hooks import Hook
from mmdet.registry import HOOKS

@HOOKS.register_module(force=True)
class FullFineTuneAuditHook(Hook):
    priority = "VERY_HIGH"

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, "module") else model

    def before_train(self, runner):
        model = self._unwrap(runner.model)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = total - trainable
        runner.logger.info(
            "[FULL FINE-TUNING AUDIT] "
            f"trainable={trainable:,}/{total:,} "
            f"({100.0 * trainable / max(total, 1):.2f}%); frozen={frozen:,}."
        )
        if frozen != 0:
            frozen_names = [n for n, p in model.named_parameters() if not p.requires_grad]
            raise RuntimeError(
                "Full fine-tuning baseline expected every model parameter to be trainable, "
                f"but {frozen:,} parameters are frozen. First frozen names: {frozen_names[:20]}"
            )
