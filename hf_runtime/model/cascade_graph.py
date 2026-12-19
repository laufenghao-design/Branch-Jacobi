# Modified for Branch-Jacobi; see NOTICE.md and licenses/D2SD-APACHE-2.0.txt.
"""Exact batched FlashInfer local attention and flattened state merge."""
from __future__ import annotations

import flashinfer
import torch


class CascadeGraphRunner:
    """Drop-in fixed-shape runner for packed refinement attention."""

    def __init__(
        self,
        block_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        sm_scale: float,
        causal: bool,
    ) -> None:
        self.block_size = int(block_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = device
        self.sm_scale = float(sm_scale)
        self.causal = bool(causal)
        self._runners: dict[int, flashinfer.BatchPrefillWithRaggedKVCacheWrapper] = {}
        self._buffers: dict[int, dict[str, torch.Tensor]] = {}

    def _capture(self, bsz: int) -> None:
        """Plan the fixed ragged batch once; retained name preserves call sites."""
        bsz = int(bsz)
        total = bsz * self.block_size
        workspace = torch.empty(
            128 * 1024 * 1024,
            dtype=torch.uint8,
            device=self.device,
        )
        indptr = torch.arange(
            0,
            total + 1,
            self.block_size,
            dtype=torch.int32,
            device=self.device,
        )
        runner = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            workspace,
            "NHD",
        )
        runner.plan(
            indptr,
            indptr,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            causal=self.causal,
            sm_scale=self.sm_scale,
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
            o_data_type=self.dtype,
            disable_split_kv=True,
        )
        self._runners[bsz] = runner
        self._buffers[bsz] = {
            "workspace": workspace,
            "indptr": indptr,
            "out_local": torch.empty(
                total,
                self.num_heads,
                self.head_dim,
                dtype=self.dtype,
                device=self.device,
            ),
            "lse_local": torch.empty(
                total,
                self.num_heads,
                dtype=torch.float32,
                device=self.device,
            ),
        }

    def run(
        self,
        q_local: torch.Tensor,
        k_local: torch.Tensor,
        v_local: torch.Tensor,
        out_shared: torch.Tensor,
        lse_shared: torch.Tensor,
    ) -> None:
        bsz = int(q_local.shape[0])
        if bsz not in self._runners:
            self._capture(bsz)
        total = bsz * self.block_size
        runner = self._runners[bsz]
        buffers = self._buffers[bsz]
        runner.run(
            q_local.reshape(total, self.num_heads, self.head_dim),
            k_local.reshape(total, self.num_kv_heads, self.head_dim),
            v_local.reshape(total, self.num_kv_heads, self.head_dim),
            out=buffers["out_local"],
            lse=buffers["lse_local"],
            return_lse=True,
        )
        flashinfer.merge_state_in_place(
            out_shared.view(total, self.num_heads, self.head_dim),
            lse_shared.view(total, self.num_heads),
            buffers["out_local"],
            buffers["lse_local"],
        )

