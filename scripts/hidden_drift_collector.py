import csv
from pathlib import Path

import torch
import torch.nn.functional as F


class HiddenDriftCollector:
    """
    Measure how each Transformer block's hidden state changes
    between consecutive MDLM denoising forward passes.

    This collector DOES NOT change model behavior.
    It only observes tensors through PyTorch hooks.
    """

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

        # MDLM mask token ID
        self.mask_index = diffusion_model.mask_index

        # diffusion_model.backbone
        #     = Hugging Face MDLM
        #
        # diffusion_model.backbone.backbone
        #     = DITBackbone
        #
        # .blocks
        #     = 12 DDiTBlock modules
        self.hf_model = diffusion_model.backbone
        self.dit = self.hf_model.backbone
        self.blocks = self.dit.blocks

        # Forward-pass counter
        self.forward_idx = -1

        # Diffusion token states
        self.current_x = None
        self.previous_x = None

        # Previous hidden state for each layer
        self.previous_hidden = {}

        # CSV rows
        self.rows = []

        # Hook handles
        self.handles = []

    # -----------------------------------------------------
    # Cosine drift
    # -----------------------------------------------------

    @staticmethod
    def cosine_drift(current, previous):
        """
        current:  [B, S, D]
        previous: [B, S, D]

        Returns:
            drift [B, S]

        drift = 1 - cosine_similarity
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

    # -----------------------------------------------------
    # Diffusion timestep
    # -----------------------------------------------------

    def timestep(self):
        """
        MDLM sampling uses:

            torch.linspace(
                1,
                eps,
                num_steps + 1
            )

        So forward_idx 0 corresponds to t = 1.
        """

        dt = (
            1.0 - self.eps
        ) / self.num_steps

        return (
            1.0
            - self.forward_idx * dt
        )

    # -----------------------------------------------------
    # Token groups
    # -----------------------------------------------------

    def get_token_groups(self):
        """
        Categorize token positions by how they changed
        between consecutive denoising states.
        """

        prev = self.previous_x
        curr = self.current_x

        all_tokens = torch.ones_like(
            curr,
            dtype=torch.bool,
        )

        changed = (
            curr != prev
        )

        unchanged = (
            curr == prev
        )

        still_masked = (
            (prev == self.mask_index)
            &
            (curr == self.mask_index)
        )

        newly_unmasked = (
            (prev == self.mask_index)
            &
            (curr != self.mask_index)
        )

        previously_unmasked = (
            (prev != self.mask_index)
            &
            (curr != self.mask_index)
        )

        return {
            "all": all_tokens,
            "changed": changed,
            "unchanged": unchanged,
            "still_masked": still_masked,
            "newly_unmasked": newly_unmasked,
            "previously_unmasked":
                previously_unmasked,
        }

    # -----------------------------------------------------
    # Masked average
    # -----------------------------------------------------

    @staticmethod
    def masked_mean(values, mask):
        """
        values: [B, S]
        mask:   [B, S]
        """

        count = mask.sum().item()

        if count == 0:
            return float("nan")

        return (
            values[mask]
            .mean()
            .detach()
            .cpu()
            .item()
        )

    # -----------------------------------------------------
    # Called BEFORE every HF MDLM forward
    # -----------------------------------------------------

    def model_pre_hook(
        self,
        module,
        inputs,
    ):
        self.forward_idx += 1

        # DDPM has num_steps normal forwards.
        # There may be one additional noise-removal
        # forward after sampling. Ignore it.
        if self.forward_idx >= self.num_steps:
            self.current_x = None
            return

        x = inputs[0].detach()

        self.previous_x = self.current_x

        self.current_x = x.clone()

    # -----------------------------------------------------
    # Hook for one Transformer block
    # -----------------------------------------------------

    def make_block_hook(
        self,
        layer_idx,
    ):

        def hook(
            module,
            inputs,
            output,
        ):
            # Ignore possible final
            # noise-removal forward.
            if self.current_x is None:
                return

            current_hidden = (
                output.detach()
            )

            # First diffusion forward:
            # nothing to compare against yet.
            if (
                layer_idx
                not in self.previous_hidden
            ):
                self.previous_hidden[
                    layer_idx
                ] = current_hidden.clone()

                return

            # Need both previous and current
            # token sequences.
            if self.previous_x is None:
                self.previous_hidden[
                    layer_idx
                ] = current_hidden.clone()

                return

            previous_hidden = (
                self.previous_hidden[
                    layer_idx
                ]
            )

            drift = self.cosine_drift(
                current_hidden,
                previous_hidden,
            )

            groups = (
                self.get_token_groups()
            )

            changed_fraction = (
                (self.current_x
                 != self.previous_x)
                .float()
                .mean()
                .item()
            )

            mask_ratio = (
                (self.current_x
                 == self.mask_index)
                .float()
                .mean()
                .item()
            )

            for (
                group_name,
                group_mask,
            ) in groups.items():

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
                        int(
                            group_mask
                            .sum()
                            .item()
                        ),

                    "h_drift":
                        self.masked_mean(
                            drift,
                            group_mask,
                        ),
                })

            # Current state becomes reference
            # for next diffusion step.
            self.previous_hidden[
                layer_idx
            ] = current_hidden.clone()

        return hook

    # -----------------------------------------------------
    # Register hooks
    # -----------------------------------------------------

    def register(self):

        self.handles.append(
            self.hf_model
            .register_forward_pre_hook(
                self.model_pre_hook
            )
        )

        for (
            layer_idx,
            block,
        ) in enumerate(self.blocks):

            handle = (
                block.register_forward_hook(
                    self.make_block_hook(
                        layer_idx
                    )
                )
            )

            self.handles.append(
                handle
            )

        print(
            "\n[HiddenDriftCollector]"
            f" attached to "
            f"{len(self.blocks)} layers."
        )

    # -----------------------------------------------------
    # Save CSV
    # -----------------------------------------------------

    def save(self):

        self.output_csv.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fields = [
            "step",
            "t",
            "layer",
            "token_group",
            "changed_token_fraction",
            "mask_ratio",
            "n_tokens",
            "h_drift",
        ]

        with self.output_csv.open(
            "w",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fields,
            )

            writer.writeheader()

            writer.writerows(
                self.rows
            )

        print(
            "[HiddenDriftCollector] "
            f"saved {len(self.rows)} rows"
        )

        print(
            f"[HiddenDriftCollector] "
            f"{self.output_csv}"
        )

    # -----------------------------------------------------
    # Remove hooks
    # -----------------------------------------------------

    def remove(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()
