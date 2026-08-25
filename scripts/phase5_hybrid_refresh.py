import types

import torch

try:
    from scripts.phase4a_selective_refresh import (
        SelectiveBidirectionalRefresh
    )
except ImportError:
    # Fallback if the previous rename was not performed.
    from scripts.phase4_selective_refresh import (
        SelectiveBidirectionalRefresh
    )


class HybridSelectiveRefresh(
    SelectiveBidirectionalRefresh
):
    """
    Phase 5:
    Hybrid dense -> selective execution.

    Early denoising:
        use the ORIGINAL MDLM forward implementation.

    Late denoising:
        switch to the Phase-4 selective implementation.

    This avoids paying the custom selective-framework
    overhead during the part of generation where Phase 2
    tells us full refresh is still important.

    Sparse vocabulary-head optimization is deliberately
    disabled here so that this phase isolates the effect of
    selective bidirectional Transformer refresh.
    """

    def __init__(
        self,
        diffusion_model,
        num_steps,
        selective_start_frac=0.75,
        refresh_interval=2,
        grace_steps=1,
        trace_csv=None,
    ):

        super().__init__(
            diffusion_model=diffusion_model,
            num_steps=num_steps,

            policy="selective",

            selective_start_frac=(
                selective_start_frac
            ),

            refresh_interval=(
                refresh_interval
            ),

            grace_steps=grace_steps,

            # IMPORTANT:
            # isolate Transformer selective refresh.
            sparse_output_head=False,

            trace_csv=trace_csv,
        )

        self.stock_forwards = 0
        self.transition_forwards = 0
        self.selective_forwards = 0

        self.cache_initialized = False


    # =====================================================
    # Track tokens while original MDLM is running
    # =====================================================

    def _update_stock_token_state(
        self,
        tokens,
    ):

        if self.previous_tokens is None:

            self.reveal_step = torch.full(
                tokens.shape,
                -1,
                dtype=torch.long,
                device=tokens.device,
            )

            newly = 0

        else:

            newly_mask = (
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

            self.reveal_step[
                newly_mask
            ] = self.forward_idx

            newly = int(
                newly_mask
                .sum()
                .item()
            )

        return newly


    # =====================================================
    # Stock MDLM path
    # =====================================================

    @torch.no_grad()
    def _stock_forward(
        self,
        tokens,
        sigma,
    ):

        B, S = tokens.shape

        if B != 1:
            raise ValueError(
                "Phase 5 prototype "
                "requires batch_size=1."
            )

        newly = (
            self._update_stock_token_state(
                tokens
            )
        )

        active = torch.ones_like(
            tokens,
            dtype=torch.bool,
        )

        # Because A == S and sparse_head=False,
        # this records exactly dense compute.
        A, M = self._record_compute(
            tokens,
            active,
        )

        # -------------------------------------------------
        # Crucial difference from Phase 4:
        #
        # execute the ORIGINAL stock MDLM implementation.
        # -------------------------------------------------

        output = self.original_forward(
            tokens,
            sigma,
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
                    S,

                "stable_skipped":
                    0,

                "active_fraction":
                    1.0,

                "mask_fraction":
                    M / S,
            }
        )

        self.previous_tokens = (
            tokens.detach().clone()
        )

        self.forward_idx += 1
        self.stock_forwards += 1

        return output


    # =====================================================
    # Complete hybrid forward
    # =====================================================

    @torch.no_grad()
    def forward(
        self,
        tokens,
        sigma,
    ):

        # -------------------------------------------------
        # EARLY REGION
        #
        # Do not enter custom Phase-4 Transformer at all.
        # -------------------------------------------------

        if (
            self._stage_fraction()
            < self.selective_start_frac
        ):

            return self._stock_forward(
                tokens,
                sigma,
            )


        # -------------------------------------------------
        # TRANSITION
        #
        # We need one dense custom forward to initialize
        # H/K/V caches for all positions.
        #
        # This cost is paid ONCE.
        # -------------------------------------------------

        if not self.cache_initialized:

            original_policy = (
                self.policy
            )

            self.policy = "dense"

            output = super().forward(
                tokens,
                sigma,
            )

            self.policy = (
                original_policy
            )

            self.cache_initialized = True

            self.transition_forwards += 1

            return output


        # -------------------------------------------------
        # LATE REGION
        #
        # Actual token-selective refresh.
        # -------------------------------------------------

        self.selective_forwards += 1

        return super().forward(
            tokens,
            sigma,
        )


    # =====================================================
    # Install
    # =====================================================

    def install(self):

        if self.original_forward is not None:
            return

        self.original_forward = (
            self.model.forward
        )

        controller = self

        def phase5_forward(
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
                phase5_forward,
                self.model,
            )
        )

        print(
            "[Phase5-HybridRefresh] "
            f"start={self.selective_start_frac}, "
            f"refresh={self.refresh_interval}, "
            f"grace={self.grace_steps}"
        )


    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        out = super().summary()

        out.update(
            {
                "method":
                    "hybrid_selective_refresh",

                "stock_forwards":
                    self.stock_forwards,

                "transition_forwards":
                    self.transition_forwards,

                "selective_forwards":
                    self.selective_forwards,
            }
        )

        return out
