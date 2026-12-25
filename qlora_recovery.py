import hashlib

import torch



def order_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(f"{row.task}/{row.index}\n".encode())
    return digest.hexdigest()


def check_optimizer(run, state):
    step = state["step"]
    opt = state["optimizer"]
    live = run.optim.state_dict()["param_groups"]
    groups = opt["param_groups"]
    if (len(groups) != 1 or len(live) != 1 or
            {k:v for k,v in groups[0].items() if k != "lr"} !=
            {k:v for k,v in live[0].items() if k != "lr"}):
        raise ValueError("Changed optimizer or parameter order")
    ids = groups[0]["params"]
    if set(opt["state"]) != (set(ids) if step else set()):
        raise ValueError("Missing or unexpected optimizer state")
    if step:
        for i, param in zip(ids, run.params, strict=True):
            slot = opt["state"][i]
            if (set(slot) != {"step","exp_avg","exp_avg_sq"} or slot["step"].item() != step
                    or any(slot[k].shape != param.shape or slot[k].dtype != param.dtype
                           or not torch.isfinite(slot[k]).all()
                           for k in ("exp_avg","exp_avg_sq"))):
                raise ValueError("Adam slot, shape or step mismatch")
    sched = state["scheduler"]
    if (sched["last_epoch"] != step or sched["_step_count"] != step+1
            or sched["base_lrs"] != [run.cfg.lr] or sched["_last_lr"] != [groups[0]["lr"]]):
        raise ValueError("Scheduler cursor mismatch")


class Recovery:
    def _training_state(self):
        return dict(super()._training_state(), draw_order=self.draw_order,
                    io_stats=self.io_stats, retained=dict(self.residency.counts),
                    estimate16=self.residency.estimate16, mismatches=getattr(self,"mismatch_rows",[]),
                    audit_complete=getattr(self, "audit_complete", False))
