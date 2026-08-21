import csv
from pathlib import Path

import torch
import torch.nn.functional as F


class RepresentationDriftCollector:

    def __init__(
        self,
        diffusion_model,
        num_steps,
        output_csv,
        eps=1e-5,
    ):
        self.model = diffusion_model
        self.num_steps = num_steps
        self.output_csv = Path(output_csv)
        self.eps = eps

        self.mask_index = diffusion_model.mask_index

        # Diffusion
        # └── HF MDLM
        #     └── DITBackbone
        #         └── blocks
        self.hf_model = diffusion_model.backbone
        self.dit = self.hf_model.backbone
        self.blocks = self.dit.blocks

        self.forward_idx = -1

        self.previous_x = None
        self.current_x = None

        self.previous_k = {}
        self.previous_v = {}
        self.previous_h = {}

        self.current_k_drift = {}
        self.current_v_drift = {}

        self.rows = []
        self.handles = []

    # =====================================================
    # Cosine drift
    # =====================================================

    @staticmethod
    def cosine_drift(current, previous):
        """
        Input:
            [batch, sequence, hidden_dim]

        Output:
            [batch, sequence]
        """

        current = current.float()
        previous = previous.float()

        similarity = F.cosine_similarity(
            current,
            previous,
            dim=-1,
            eps=1e-8,
        )

        return 1.0 - similarity

    # =====================================================
    # Diffusion timestep
    # =====================================================

    def timestep(self):

        dt = (
            1.0 - self.eps
        ) / self.num_steps

        return (
            1.0
            - self.forward_idx * dt
        )

    # =====================================================
    # Token categories
    # =====================================================

    def get_token_groups(self):

        prev = self.previous_x
        curr = self.current_x

        return {
            "all":
                torch.ones_like(
                    curr,
                    dtype=torch.bool
                ),

            "changed":
                curr != prev,

            "unchanged":
                curr == prev,

            "still_masked":
                (
                    (prev == self.mask_index)
                    &
                    (curr == self.mask_index)
                ),

            "newly_unmasked":
                (
                    (prev == self.mask_index)
                    &
                    (curr != self.mask_index)
                ),

            "previously_unmasked":
                (
                    (prev != self.mask_index)
                    &
                    (curr != self.mask_index)
                ),
        }

    @staticmethod
    def masked_mean(values, mask):

        if mask.sum().item() == 0:
            return float("nan")

        return (
            values[mask]
            .mean()
            .detach()
            .cpu()
            .item()
        )

    # =====================================================
    # Detect each denoising forward
    # =====================================================

    def model_pre_hook(
        self,
        module,
        inputs,
    ):

        self.forward_idx += 1

        # Ignore additional post-sampling forward, if any.
        if self.forward_idx >= self.num_steps:
            self.current_x = None
            return

        x = inputs[0].detach()

        self.previous_x = self.current_x
        self.current_x = x.clone()

        self.current_k_drift = {}
        self.current_v_drift = {}

    # =====================================================
    # K/V hook
    #
    # Each block.attn_qkv output:
    #
    # [B, S, 3 * hidden_dim]
    #
    # Split into Q, K, V.
    # =====================================================

    def make_qkv_hook(self, layer_idx):

        def hook(module, inputs, output):

            if self.current_x is None:
                return

            qkv = output.detach()

            B, S, three_d = qkv.shape

            hidden_dim = three_d // 3

            q, k, v = torch.split(
                qkv,
                hidden_dim,
                dim=-1,
            )

            # First step: only save reference.
            if layer_idx not in self.previous_k:

                self.previous_k[layer_idx] = k.clone()
                self.previous_v[layer_idx] = v.clone()

                return

            # Compare against previous denoising step.
            k_drift = self.cosine_drift(
                k,
                self.previous_k[layer_idx]
            )

            v_drift = self.cosine_drift(
                v,
                self.previous_v[layer_idx]
            )

            self.current_k_drift[layer_idx] = k_drift
            self.current_v_drift[layer_idx] = v_drift

            self.previous_k[layer_idx] = k.clone()
            self.previous_v[layer_idx] = v.clone()

        return hook

    # =====================================================
    # Hidden-state hook
    # =====================================================

    def make_block_hook(self, layer_idx):

        def hook(module, inputs, output):

            if self.current_x is None:
                return

            current_h = output.detach()

            # First step.
            if layer_idx not in self.previous_h:

                self.previous_h[layer_idx] = (
                    current_h.clone()
                )

                return

            if self.previous_x is None:
                return

            h_drift = self.cosine_drift(
                current_h,
                self.previous_h[layer_idx]
            )

            self.previous_h[layer_idx] = (
                current_h.clone()
            )

            groups = self.get_token_groups()

            changed_fraction = (
                (
                    self.current_x
                    != self.previous_x
                )
                .float()
                .mean()
                .item()
            )

            mask_ratio = (
                (
                    self.current_x
                    == self.mask_index
                )
                .float()
                .mean()
                .item()
            )

            k_drift = self.current_k_drift.get(
                layer_idx
            )

            v_drift = self.current_v_drift.get(
                layer_idx
            )

            if k_drift is None or v_drift is None:
                return

            for group_name, mask in groups.items():

                self.rows.append({
                    "step":
                        self.forward_idx,

                    "t":
                        self.timestep(),

                    "layer":
                        layer_idx,

                    "token_group":
                        group_name,

                    "changed_token_fraction":
                        changed_fraction,

                    "mask_ratio":
                        mask_ratio,

                    "n_tokens":
                        int(mask.sum().item()),

                    "k_drift":
                        self.masked_mean(
                            k_drift,
                            mask
                        ),

                    "v_drift":
                        self.masked_mean(
                            v_drift,
                            mask
                        ),

                    "h_drift":
                        self.masked_mean(
                            h_drift,
                            mask
                        ),
                })

        return hook

    # =====================================================
    # Register hooks
    # =====================================================

    def register(self):

        self.handles.append(
            self.hf_model.register_forward_pre_hook(
                self.model_pre_hook
            )
        )

        for layer_idx, block in enumerate(
            self.blocks
        ):

            # Capture QKV projection
            self.handles.append(
                block.attn_qkv.register_forward_hook(
                    self.make_qkv_hook(layer_idx)
                )
            )

            # Capture block output
            self.handles.append(
                block.register_forward_hook(
                    self.make_block_hook(layer_idx)
                )
            )

        print(
            "\n[RepresentationDriftCollector] "
            f"attached to {len(self.blocks)} layers"
        )

    # =====================================================
    # Save
    # =====================================================

    def save(self):

        fields = [
            "step",
            "t",
            "layer",
            "token_group",
            "changed_token_fraction",
            "mask_ratio",
            "n_tokens",
            "k_drift",
            "v_drift",
            "h_drift",
        ]

        self.output_csv.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with self.output_csv.open(
            "w",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fields
            )

            writer.writeheader()
            writer.writerows(self.rows)

        print(
            "[RepresentationDriftCollector] "
            f"saved {len(self.rows)} rows"
        )

        print(
            "[RepresentationDriftCollector] "
            f"{self.output_csv}"
        )

    def remove(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()
