"""Distributed-correct FP32-master AdamW for the FSDP draft shards."""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist

from specforge.lr_scheduler import CosineAnnealingWarmupLR


class DistributedBF16Optimizer:
    """AdamW over FP32 master copies of local FSDP parameter shards.

    The local SpecForge optimizer clips every rank independently and omits its
    FP32 masters from checkpoints. This implementation preserves the same
    optimizer/scheduler choice while computing one global L2 gradient norm
    across the draft data-parallel group and checkpointing every master shard.
    """

    def __init__(
        self,
        model,
        lr: float,
        weight_decay: float,
        max_grad_norm: float,
        total_steps: int,
        warmup_ratio: float,
        process_group: Optional[dist.ProcessGroup],
    ) -> None:
        self.model_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if not self.model_parameters:
            raise ValueError("Optimizer received no trainable draft parameters")
        self.master_parameters = [
            parameter.detach().clone().float()
            for parameter in self.model_parameters
        ]
        for parameter in self.master_parameters:
            parameter.requires_grad_(True)

        self.max_grad_norm = float(max_grad_norm)
        self.process_group = process_group
        self.optimizer = torch.optim.AdamW(
            self.master_parameters,
            lr=lr,
            weight_decay=weight_decay,
        )
        self.scheduler = CosineAnnealingWarmupLR(
            self.optimizer,
            total_steps=total_steps,
            warmup_steps=int(warmup_ratio * total_steps),
        )
        self.last_grad_norm = torch.tensor(0.0)

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        for parameter in self.model_parameters:
            parameter.grad = None

    def _copy_grads_to_master(self) -> None:
        with torch.no_grad():
            for parameter, master in zip(
                self.model_parameters,
                self.master_parameters,
            ):
                master.grad = (
                    None
                    if parameter.grad is None
                    else parameter.grad.detach().float()
                )

    def _global_grad_norm_and_clip(self) -> torch.Tensor:
        device = self.master_parameters[0].device
        local_squared_norm = torch.zeros((), device=device, dtype=torch.float32)
        for master in self.master_parameters:
            if master.grad is not None:
                local_squared_norm += master.grad.square().sum()
        if dist.is_initialized():
            dist.all_reduce(
                local_squared_norm,
                op=dist.ReduceOp.SUM,
                group=self.process_group,
            )
        global_norm = local_squared_norm.sqrt()
        if not torch.isfinite(global_norm):
            raise FloatingPointError(
                f"Non-finite global draft gradient norm: {global_norm.item()}"
            )
        if self.max_grad_norm > 0:
            coefficient = (
                self.max_grad_norm / (global_norm + 1e-6)
            ).clamp(max=1.0)
            for master in self.master_parameters:
                if master.grad is not None:
                    master.grad.mul_(coefficient)
        return global_norm

    def step(self) -> torch.Tensor:
        self._copy_grads_to_master()
        global_norm = self._global_grad_norm_and_clip()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        with torch.no_grad():
            for parameter, master in zip(
                self.model_parameters,
                self.master_parameters,
            ):
                parameter.copy_(master.to(dtype=parameter.dtype))
                parameter.grad = None
        self.last_grad_norm = global_norm.detach()
        return self.last_grad_norm

    def state_dict(self) -> dict:
        return {
            "format_version": 1,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "fp32_master_parameters": [
                parameter.detach().cpu()
                for parameter in self.master_parameters
            ],
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if state_dict.get("format_version") != 1:
            raise ValueError(
                "Unsupported optimizer checkpoint format: "
                f"{state_dict.get('format_version')}"
            )
        saved_masters = state_dict.get("fp32_master_parameters")
        if saved_masters is None:
            raise ValueError("Checkpoint omits FP32 master parameters")
        if len(saved_masters) != len(self.master_parameters):
            raise ValueError(
                "FP32 master parameter count mismatch: "
                f"{len(saved_masters)} != {len(self.master_parameters)}"
            )
        with torch.no_grad():
            for index, (saved, current) in enumerate(
                zip(saved_masters, self.master_parameters)
            ):
                if tuple(saved.shape) != tuple(current.shape):
                    raise ValueError(
                        f"FP32 master shape mismatch at {index}: "
                        f"{tuple(saved.shape)} != {tuple(current.shape)}"
                    )
                current.copy_(saved.to(device=current.device, dtype=torch.float32))
            for parameter, master in zip(
                self.model_parameters,
                self.master_parameters,
            ):
                parameter.copy_(master.to(dtype=parameter.dtype))
        optimizer_state = state_dict["optimizer_state_dict"]
        saved_groups = optimizer_state.get("param_groups", [])
        current_groups = self.optimizer.param_groups
        if len(saved_groups) != len(current_groups):
            raise ValueError("Optimizer parameter-group count mismatch")
        for group_index, (saved_group, current_group) in enumerate(
            zip(saved_groups, current_groups)
        ):
            saved_ids = saved_group.get("params", [])
            current_parameters = current_group["params"]
            if len(saved_ids) != len(current_parameters):
                raise ValueError(
                    "Optimizer parameter count mismatch in group "
                    f"{group_index}"
                )
            for parameter_index, (saved_id, current) in enumerate(
                zip(saved_ids, current_parameters)
            ):
                for state_name, state_value in optimizer_state.get(
                    "state", {}
                ).get(saved_id, {}).items():
                    if (
                        isinstance(state_value, torch.Tensor)
                        and state_value.ndim > 0
                        and tuple(state_value.shape) != tuple(current.shape)
                    ):
                        raise ValueError(
                            "Optimizer state shape mismatch at group "
                            f"{group_index}, parameter {parameter_index}, "
                            f"{state_name}: {tuple(state_value.shape)} != "
                            f"{tuple(current.shape)}"
                        )
        self.optimizer.load_state_dict(optimizer_state)
        self.scheduler.load_state_dict(state_dict["scheduler_state_dict"])

    def get_learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])
