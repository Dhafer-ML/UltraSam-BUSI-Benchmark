
import torch
from mmengine.hooks import Hook
from mmdet.registry import HOOKS


def _extract_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            value = checkpoint_obj.get(key, None)
            if isinstance(value, dict):
                return value
        # A raw state_dict is itself a dict of tensor values.
        if checkpoint_obj and all(hasattr(v, "shape") for v in checkpoint_obj.values()):
            return checkpoint_obj
    raise TypeError("Could not identify a tensor state_dict in the SAM backbone checkpoint.")


def _map_checkpoint_to_backbone(source_state, target_state):
    '''Map common OpenMMLab checkpoint prefixes onto model.backbone keys.'''
    mapped = {}
    source_for_target = {}
    prefixes = (
        "module.model.backbone.",
        "module.backbone.",
        "model.backbone.",
        "backbone.",
        "module.model.",
        "module.",
        "model.",
    )

    for source_key, tensor in source_state.items():
        variants = [source_key]
        for prefix in prefixes:
            if source_key.startswith(prefix):
                variants.append(source_key[len(prefix):])
        # Last-resort extraction if 'backbone.' occurs after another namespace.
        if "backbone." in source_key:
            variants.append(source_key.split("backbone.", 1)[1])

        seen = set()
        for candidate in variants:
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate in target_state and tuple(target_state[candidate].shape) == tuple(tensor.shape):
                if candidate not in mapped:
                    mapped[candidate] = tensor
                    source_for_target[candidate] = source_key
                break

    return mapped, source_for_target


@HOOKS.register_module(force=True)
class ReplaceAndFreezeSAMBackboneHook(Hook):
    '''Replace only UltraSam's image encoder by SA-1B SAM ViT-B, then freeze it.'''
    priority = "VERY_HIGH"

    def __init__(self, checkpoint, min_numel_coverage=0.98):
        self.checkpoint = checkpoint
        self.min_numel_coverage = float(min_numel_coverage)
        self._replacement_done = False

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, "module") else model

    def _replace_backbone_once(self, runner):
        if self._replacement_done:
            return

        model = self._unwrap(runner.model)
        if not hasattr(model, "backbone"):
            raise AttributeError("Model has no backbone; cannot run SAM-encoder control.")

        target_state = model.backbone.state_dict()
        # Keep a small fingerprint of UltraSam encoder weights before replacement.
        before = {}
        for k, v in target_state.items():
            if torch.is_floating_point(v):
                before[k] = v.detach().cpu().clone()
                if len(before) >= 3:
                    break

        checkpoint_obj = torch.load(self.checkpoint, map_location="cpu")
        source_state = _extract_state_dict(checkpoint_obj)
        mapped, source_for_target = _map_checkpoint_to_backbone(source_state, target_state)

        matched_numel = sum(target_state[k].numel() for k in mapped)
        total_numel = sum(v.numel() for v in target_state.values())
        coverage = matched_numel / max(total_numel, 1)
        missing = [k for k in target_state if k not in mapped]

        runner.logger.info(
            "[SAM ENCODER CONTROL] checkpoint=%s; matched tensors=%d/%d; "
            "parameter/buffer numel coverage=%.4f; missing tensors=%d",
            self.checkpoint, len(mapped), len(target_state), coverage, len(missing)
        )

        if coverage < self.min_numel_coverage:
            raise RuntimeError(
                "SAM backbone checkpoint mapping coverage is too low: "
                f"{coverage:.4f} < {self.min_numel_coverage:.4f}. "
                f"First missing keys: {missing[:20]}"
            )

        incompatible = model.backbone.load_state_dict(mapped, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                "Unexpected SAM-backbone keys after mapping: "
                + str(incompatible.unexpected_keys[:20])
            )

        # Verify that replacement actually changed the frozen encoder.
        after_state = model.backbone.state_dict()
        diffs = []
        for k, before_tensor in before.items():
            if k in mapped and torch.is_floating_point(after_state[k]):
                diffs.append(float((after_state[k].detach().cpu() - before_tensor).abs().mean()))
        mean_change = sum(diffs) / max(len(diffs), 1)
        runner.logger.info(
            "[SAM ENCODER CONTROL] encoder replacement fingerprint mean_abs_change=%.8f",
            mean_change
        )
        if diffs and mean_change == 0.0:
            raise RuntimeError(
                "SAM encoder replacement produced zero change in sampled backbone tensors; "
                "stop because the controlled initialization may not have been applied."
            )

        self._replacement_done = True

    def _freeze_backbone(self, runner):
        model = self._unwrap(runner.model)
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        model.backbone.eval()

    def before_train(self, runner):
        # `load_from=UltraSam.pth` has already initialized the model at this stage.
        # Replace ONLY the image encoder, then freeze it.
        self._replace_backbone_once(runner)
        self._freeze_backbone(runner)

        model = self._unwrap(runner.model)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_backbone = sum(p.numel() for p in model.backbone.parameters())

        runner.logger.info(
            "[SAM ENCODER CONTROL] SAM SA-1B ViTSAM backbone frozen. "
            f"frozen backbone params={frozen_backbone:,}; "
            f"trainable params={trainable:,}/{total:,}; "
            f"trainable percent={100.0 * trainable / max(total, 1):.2f}%."
        )

        # Match the reference frozen-backbone experiment structurally.
        if trainable <= 0 or trainable >= total:
            raise RuntimeError(
                f"Unexpected trainability: trainable={trainable:,}, total={total:,}."
            )

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        model = self._unwrap(runner.model)
        # Reassert both no-grad status and eval mode, matching the original frozen run.
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        model.backbone.eval()
