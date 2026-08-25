import csv
import types
from pathlib import Path

import torch
import torch.nn.functional as F

import flash_attn
from flash_attn import flash_attn_func
from flash_attn.layers.rotary import (
    apply_rotary_emb_qkv_,
)

from einops import rearrange


class SelectiveBidirectionalRefresh:
    """
    Phase 4:
    Actual token-selective Transformer recomputation.

    Experimental scope
    ------------------
    * MDLM hf_dit
    * SUBS parameterization
    * sampling / inference
    * batch size = 1

    Stable tokens:
        - retain cached H/K/V

    Active tokens:
        - fresh Q/K/V
        - fresh bidirectional attention
        - fresh MLP

    Active queries still attend to the FULL sequence through
    fresh + cached K/V.

    Therefore bidirectionality is preserved for active tokens.

    Unlike Phase 3, this genuinely skips:
        - QKV projection for stable tokens
        - attention queries for stable tokens
        - attention output projection for stable tokens
        - MLP computation for stable tokens

    Optionally, the vocabulary head is also evaluated only on
    currently masked positions.
    """

    def __init__(
        self,
        diffusion_model,
        num_steps,
        policy="selective",
        selective_start_frac=0.75,
        refresh_interval=2,
        grace_steps=1,
        sparse_output_head=True,
        trace_csv=None,
    ):
        self.model = diffusion_model

        if self.model.parameterization != "subs":
            raise ValueError(
                "Phase 4 currently supports parameterization=subs only."
            )

        self.hf_model = diffusion_model.backbone
        self.dit = self.hf_model.backbone

        self.blocks = self.dit.blocks

        self.mask_index = diffusion_model.mask_index

        self.num_steps = int(num_steps)
        self.policy = str(policy)

        self.selective_start_frac = float(
            selective_start_frac
        )

        self.refresh_interval = int(
            refresh_interval
        )

        self.grace_steps = int(
            grace_steps
        )

        self.sparse_output_head = bool(
            sparse_output_head
        )

        if self.refresh_interval < 1:
            raise ValueError(
                "refresh_interval must be >= 1"
            )

        if self.policy not in {
            "dense",
            "selective",
        }:
            raise ValueError(
                "policy must be dense or selective"
            )

        self.trace_csv = (
            Path(trace_csv)
            if trace_csv
            else None
        )

        # -------------------------------------------------
        # Diffusion trajectory state
        # -------------------------------------------------

        self.forward_idx = 0
        self.previous_tokens = None
        self.reveal_step = None

        # -------------------------------------------------
        # Transformer caches
        #
        # K cache is stored AFTER rotary embedding.
        # -------------------------------------------------

        self.k_cache = {}
        self.v_cache = {}
        self.h_cache = {}

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------

        self.trace = []

        self.total_active_tokens = 0
        self.total_possible_tokens = 0

        self.total_masked_tokens = 0

        self.estimated_dense_macs = 0.0
        self.estimated_phase4_macs = 0.0

        self.original_forward = None

    # =====================================================
    # Token selection
    # =====================================================

    def _stage_fraction(self):

        if self.num_steps <= 1:
            return 1.0

        return min(
            self.forward_idx
            / float(self.num_steps - 1),
            1.0,
        )

    def _select_active_tokens(
        self,
        tokens,
    ):
        """
        Returns [1, S] boolean mask.
        """

        B, S = tokens.shape

        if B != 1:
            raise ValueError(
                "Phase 4 prototype currently assumes batch_size=1."
            )

        device = tokens.device

        # ---------------------------------------------
        # First model call: must build complete cache.
        # ---------------------------------------------

        if self.previous_tokens is None:

            self.reveal_step = torch.full(
                tokens.shape,
                -1,
                dtype=torch.long,
                device=device,
            )

            return torch.ones_like(
                tokens,
                dtype=torch.bool,
            )

        # ---------------------------------------------
        # Token-state information
        # ---------------------------------------------

        still_masked = (
            tokens == self.mask_index
        )

        newly_unmasked = (
            (self.previous_tokens == self.mask_index)
            &
            (tokens != self.mask_index)
        )

        self.reveal_step[
            newly_unmasked
        ] = self.forward_idx

        already_unmasked = (
            (tokens != self.mask_index)
            &
            (~newly_unmasked)
        )

        recently_unmasked = (
            already_unmasked
            &
            (self.reveal_step >= 0)
            &
            (
                self.forward_idx
                - self.reveal_step
                <= self.grace_steps
            )
        )

        # ---------------------------------------------
        # Before Phase-2-supported stable region,
        # refresh everything.
        # ---------------------------------------------

        if (
            self.policy == "dense"
            or self._stage_fraction()
            < self.selective_start_frac
        ):

            return torch.ones_like(
                tokens,
                dtype=torch.bool,
            )

        # ---------------------------------------------
        # Stable already-known tokens are periodically
        # refreshed rather than permanently frozen.
        # ---------------------------------------------

        stable_known = (
            already_unmasked
            &
            (~recently_unmasked)
        )

        positions = torch.arange(
            S,
            device=device,
        )[None, :]

        scheduled_refresh = (
            stable_known
            &
            (
                (
                    positions
                    + self.forward_idx
                )
                % self.refresh_interval
                == 0
            )
        )

        active = (
            still_masked
            |
            newly_unmasked
            |
            recently_unmasked
            |
            scheduled_refresh
        )

        return active

    # =====================================================
    # Rotary tables
    # =====================================================

    @staticmethod
    def _rotary_tables(
        rotary_cos_sin,
    ):
        cos_full, sin_full = (
            rotary_cos_sin
        )

        # Matches MDLM's apply_rotary_pos_emb helper.
        half = (
            cos_full.shape[-1] // 2
        )

        cos = (
            cos_full[
                0,
                :,
                0,
                0,
                :half,
            ]
        )

        sin = (
            sin_full[
                0,
                :,
                0,
                0,
                :half,
            ]
        )

        return cos, sin

    # =====================================================
    # AdaLN helpers
    # =====================================================

    @staticmethod
    def _modulate(
        x,
        shift,
        scale,
    ):
        return (
            x
            * (1 + scale)
            + shift
        )

    # =====================================================
    # Dense block path
    #
    # Used during early denoising and initialization.
    # Also constructs fresh K/V/H caches.
    # =====================================================

    def _dense_block(
        self,
        layer_idx,
        block,
        x,
        rotary_cos_sin,
        c,
    ):
        B, S, D = x.shape

        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = (
            block.adaLN_modulation(c)
            [:, None]
            .chunk(
                6,
                dim=2,
            )
        )

        x_skip = x

        normed = self._modulate(
            block.norm1(x),
            shift_msa,
            scale_msa,
        )

        qkv = block.attn_qkv(
            normed
        )

        H = block.n_heads
        HD = D // H

        qkv = qkv.reshape(
            B,
            S,
            3,
            H,
            HD,
        )

        cos, sin = self._rotary_tables(
            rotary_cos_sin
        )

        with torch.cuda.amp.autocast(
            enabled=False
        ):
            qkv = apply_rotary_emb_qkv_(
                qkv.contiguous(),
                cos.to(qkv.dtype),
                sin.to(qkv.dtype),
                interleaved=False,
            )

        # Cache AFTER rotary.
        self.k_cache[layer_idx] = (
            qkv[:, :, 1]
            .detach()
            .clone()
        )

        self.v_cache[layer_idx] = (
            qkv[:, :, 2]
            .detach()
            .clone()
        )

        # Same packed FlashAttention form as ordinary MDLM.
        qkv_flat = rearrange(
            qkv,
            "b s ... -> (b s) ..."
        )

        cu_seqlens = torch.arange(
            0,
            (B + 1) * S,
            step=S,
            dtype=torch.int32,
            device=x.device,
        )

        attn = (
            flash_attn
            .flash_attn_interface
            .flash_attn_varlen_qkvpacked_func(
                qkv_flat,
                cu_seqlens,
                S,
                0.0,
                causal=False,
            )
        )

        attn = rearrange(
            attn,
            "(b s) h d -> b s (h d)",
            b=B,
        )

        x = (
            x_skip
            +
            gate_msa
            * block.attn_out(attn)
        )

        mlp_in = self._modulate(
            block.norm2(x),
            shift_mlp,
            scale_mlp,
        )

        x = (
            x
            +
            gate_mlp
            * block.mlp(mlp_in)
        )

        self.h_cache[layer_idx] = (
            x.detach().clone()
        )

        return x

    # =====================================================
    # Selective block path
    # =====================================================

    def _selective_block(
        self,
        layer_idx,
        block,
        x,
        rotary_cos_sin,
        c,
        active_mask,
    ):
        B, S, D = x.shape

        active_idx = (
            active_mask[0]
            .nonzero(
                as_tuple=False
            )
            .flatten()
        )

        A = int(
            active_idx.numel()
        )

        if (
            A == S
            or layer_idx
            not in self.h_cache
        ):
            return self._dense_block(
                layer_idx,
                block,
                x,
                rotary_cos_sin,
                c,
            )

        if A == 0:
            return self.h_cache[
                layer_idx
            ]

        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = (
            block.adaLN_modulation(c)
            [:, None]
            .chunk(
                6,
                dim=2,
            )
        )

        # ---------------------------------------------
        # Gather ONLY active token inputs.
        # ---------------------------------------------

        x_active = x[
            :,
            active_idx,
            :
        ]

        x_skip = x_active

        normed = self._modulate(
            block.norm1(
                x_active
            ),
            shift_msa,
            scale_msa,
        )

        # ---------------------------------------------
        # Q/K/V projection only for A active tokens.
        # ---------------------------------------------

        qkv = block.attn_qkv(
            normed
        )

        H = block.n_heads
        HD = D // H

        qkv = qkv.reshape(
            B,
            A,
            3,
            H,
            HD,
        )

        # ---------------------------------------------
        # Correct positional rotary embeddings for the
        # selected token positions.
        # ---------------------------------------------

        cos, sin = self._rotary_tables(
            rotary_cos_sin
        )

        cos_active = cos[
            active_idx
        ]

        sin_active = sin[
            active_idx
        ]

        with torch.cuda.amp.autocast(
            enabled=False
        ):
            qkv = apply_rotary_emb_qkv_(
                qkv.contiguous(),
                cos_active.to(
                    qkv.dtype
                ),
                sin_active.to(
                    qkv.dtype
                ),
                interleaved=False,
            )

        q = qkv[:, :, 0]
        k_new = qkv[:, :, 1]
        v_new = qkv[:, :, 2]

        # ---------------------------------------------
        # Refresh only selected K/V cache entries.
        # ---------------------------------------------

        self.k_cache[
            layer_idx
        ][:, active_idx] = (
            k_new.detach()
        )

        self.v_cache[
            layer_idx
        ][:, active_idx] = (
            v_new.detach()
        )

        # ---------------------------------------------
        # Crucial Phase-4 operation:
        #
        # A active queries
        # attend to
        # S fresh-or-cached K/V states.
        #
        # Still BIDIRECTIONAL.
        # ---------------------------------------------

        attn = flash_attn_func(
            q,
            self.k_cache[
                layer_idx
            ],
            self.v_cache[
                layer_idx
            ],
            dropout_p=0.0,
            causal=False,
        )

        attn = attn.reshape(
            B,
            A,
            D,
        )

        # Output projection only for active tokens.
        x_active = (
            x_skip
            +
            gate_msa
            * block.attn_out(
                attn
            )
        )

        # MLP only for active tokens.
        mlp_in = self._modulate(
            block.norm2(
                x_active
            ),
            shift_mlp,
            scale_mlp,
        )

        x_active = (
            x_active
            +
            gate_mlp
            * block.mlp(
                mlp_in
            )
        )

        # ---------------------------------------------
        # Stable outputs remain cached.
        # Only active states are updated.
        # ---------------------------------------------

        self.h_cache[
            layer_idx
        ][:, active_idx] = (
            x_active.detach()
        )

        return self.h_cache[
            layer_idx
        ]

    # =====================================================
    # Vocabulary head
    # =====================================================

    def _output_probs(
        self,
        hidden,
        tokens,
        c,
    ):
        """
        SUBS distribution.

        Dense mode:
            use original full vocabulary head.

        Sparse-head mode:
            vocabulary projection only at [MASK] positions,
            since MDLM's SUBS parameterization later makes
            unmasked positions deterministic anyway.
        """

        if not self.sparse_output_head:

            logits = (
                self.dit.output_layer(
                    hidden,
                    c,
                )
            )

            return (
                self.model
                ._subs_parameterization(
                    logits=logits,
                    xt=tokens,
                )
            )

        B, S, _ = hidden.shape

        if B != 1:
            raise ValueError(
                "Sparse output prototype assumes batch=1."
            )

        masked = (
            tokens[0]
            == self.mask_index
        )

        masked_idx = (
            masked
            .nonzero(
                as_tuple=False
            )
            .flatten()
        )

        unmasked_idx = (
            (~masked)
            .nonzero(
                as_tuple=False
            )
            .flatten()
        )

        V = self.model.vocab_size
        neg_inf = self.model.neg_infinity

        if masked_idx.numel() > 0:

            h_masked = hidden[
                :,
                masked_idx,
                :
            ]

            logits_m = (
                self.dit.output_layer(
                    h_masked,
                    c,
                )
            )

            logits_m[
                :,
                :,
                self.mask_index
            ] += neg_inf

            logp_m = (
                logits_m
                - torch.logsumexp(
                    logits_m,
                    dim=-1,
                    keepdim=True,
                )
            )

            output = torch.full(
                (B, S, V),
                neg_inf,
                dtype=logp_m.dtype,
                device=hidden.device,
            )

            output[
                :,
                masked_idx,
                :
            ] = logp_m

        else:

            output = torch.full(
                (B, S, V),
                neg_inf,
                dtype=hidden.dtype,
                device=hidden.device,
            )

        # Already-unmasked positions are deterministic
        # under SUBS.
        if unmasked_idx.numel() > 0:

            token_ids = tokens[
                0,
                unmasked_idx
            ]

            output[
                0,
                unmasked_idx,
                token_ids
            ] = 0.0

        return output

    # =====================================================
    # Compute accounting
    # =====================================================

    def _record_compute(
        self,
        tokens,
        active,
    ):
        S = tokens.shape[1]

        A = int(
            active.sum().item()
        )

        M = int(
            (
                tokens
                == self.mask_index
            ).sum().item()
        )

        D = int(
            self.dit.config.hidden_dim
        )

        L = len(
            self.blocks
        )

        V = int(
            self.model.vocab_size
        )

        # MAC proxy:
        #
        # per block:
        # QKV + out + MLP ~= 12*S*D^2
        # attention ~= 2*S^2*D
        #
        dense_blocks = (
            L
            * (
                12
                * S
                * D
                * D
                +
                2
                * S
                * S
                * D
            )
        )

        selected_blocks = (
            L
            * (
                12
                * A
                * D
                * D
                +
                2
                * A
                * S
                * D
            )
        )

        dense_head = (
            S * D * V
        )

        if self.sparse_output_head:
            selected_head = (
                M * D * V
            )
        else:
            selected_head = (
                dense_head
            )

        dense_total = (
            dense_blocks
            + dense_head
        )

        selected_total = (
            selected_blocks
            + selected_head
        )

        self.estimated_dense_macs += (
            dense_total
        )

        self.estimated_phase4_macs += (
            selected_total
        )

        self.total_active_tokens += A
        self.total_possible_tokens += S
        self.total_masked_tokens += M

        return A, M

    # =====================================================
    # Complete MDLM forward
    # =====================================================

    @torch.no_grad()
    def forward(
        self,
        tokens,
        sigma,
    ):
        if tokens.shape[0] != 1:
            raise ValueError(
                "Phase 4 currently requires batch_size=1."
            )

        # Match Diffusion.forward preprocessing.
        sigma = self.model._process_sigma(
            sigma
        )

        # HF DITBackbone also performs this check.
        if not self.dit.config.time_conditioning:
            sigma = torch.zeros_like(
                sigma
            )

        x = self.dit.vocab_embed(
            tokens
        )

        c = F.silu(
            self.dit.sigma_map(
                sigma
            )
        )

        rotary_cos_sin = (
            self.dit.rotary_emb(
                x
            )
        )

        active = (
            self._select_active_tokens(
                tokens
            )
        )

        A, M = self._record_compute(
            tokens,
            active,
        )

        with torch.cuda.amp.autocast(
            dtype=torch.bfloat16
        ):

            for layer_idx, block in enumerate(
                self.blocks
            ):

                x = self._selective_block(
                    layer_idx,
                    block,
                    x,
                    rotary_cos_sin,
                    c,
                    active,
                )

            output = self._output_probs(
                x,
                tokens,
                c,
            )

        # ---------------------------------------------
        # Trace
        # ---------------------------------------------

        S = tokens.shape[1]

        newly = 0

        if self.previous_tokens is not None:
            newly = int(
                (
                    (
                        self.previous_tokens
                        == self.mask_index
                    )
                    &
                    (
                        tokens
                        != self.mask_index
                    )
                )
                .sum()
                .item()
            )

        self.trace.append(
            {
                "forward_idx":
                    self.forward_idx,

                "stage_fraction":
                    self._stage_fraction(),

                "masked_tokens":
                    M,

                "newly_unmasked":
                    newly,

                "active_tokens":
                    A,

                "stable_skipped":
                    S - A,

                "active_fraction":
                    A / S,

                "mask_fraction":
                    M / S,
            }
        )

        self.previous_tokens = (
            tokens.detach().clone()
        )

        self.forward_idx += 1

        return output

    # =====================================================
    # Installation
    # =====================================================

    def install(self):

        if self.original_forward is not None:
            return

        self.original_forward = (
            self.model.forward
        )

        controller = self

        def phase4_forward(
            model_self,
            x,
            sigma,
        ):
            return controller.forward(
                x,
                sigma,
            )

        self.model.forward = (
            types.MethodType(
                phase4_forward,
                self.model,
            )
        )

        print(
            "[Phase4] "
            f"policy={self.policy}, "
            f"start={self.selective_start_frac}, "
            f"refresh={self.refresh_interval}, "
            f"grace={self.grace_steps}, "
            f"sparse_head="
            f"{self.sparse_output_head}"
        )

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        if self.total_possible_tokens > 0:

            mean_active = (
                self.total_active_tokens
                / self.total_possible_tokens
            )

            mean_mask = (
                self.total_masked_tokens
                / self.total_possible_tokens
            )

        else:
            mean_active = 0.0
            mean_mask = 0.0

        if self.estimated_dense_macs > 0:

            compute_ratio = (
                self.estimated_phase4_macs
                / self.estimated_dense_macs
            )

        else:
            compute_ratio = 1.0

        return {
            "policy":
                self.policy,

            "selective_start_frac":
                self.selective_start_frac,

            "refresh_interval":
                self.refresh_interval,

            "grace_steps":
                self.grace_steps,

            "sparse_output_head":
                self.sparse_output_head,

            "n_model_forwards":
                self.forward_idx,

            "mean_active_fraction":
                mean_active,

            "mean_mask_fraction":
                mean_mask,

            "estimated_compute_ratio":
                compute_ratio,

            "estimated_compute_reduction":
                1.0 - compute_ratio,
        }

    # =====================================================
    # Trace output / cleanup
    # =====================================================

    def remove(self):

        if self.trace_csv is not None:

            self.trace_csv.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with self.trace_csv.open(
                "w",
                newline="",
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "forward_idx",
                        "stage_fraction",
                        "masked_tokens",
                        "newly_unmasked",
                        "active_tokens",
                        "stable_skipped",
                        "active_fraction",
                        "mask_fraction",
                    ],
                )

                writer.writeheader()
                writer.writerows(
                    self.trace
                )

        if self.original_forward is not None:

            self.model.forward = (
                self.original_forward
            )

            self.original_forward = None
