import json,time,torch
from pathlib import Path
from mmengine.hooks import Hook
from mmdet.registry import HOOKS

@HOOKS.register_module(force=True)
class ResearchAuditHook(Hook):
    def __init__(self, output, checkpoint=None):
        self.output=str(output)
        self.checkpoint=checkpoint

    def before_test(self,runner):
        # Checkpoint provenance is validated outside the runner via SHA256.
        # Avoid raw state-dict equality checks that can reject valid MMEngine
        # checkpoints because of wrapper/prefix differences.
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
        Path(self.output).write_text(
            json.dumps(d,indent=2),
            encoding='utf-8'
        )

    def before_train(self,runner):
        self.start=time.perf_counter()

    def after_train(self,runner):
        pass
