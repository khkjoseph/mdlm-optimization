import csv
import json
import types
from pathlib import Path

import torch
import torch.nn.functional as F


try:
    from scripts.phase4a_selective_refresh import (
        SelectiveBidirectionalRefresh
    )
except ImportError:
    from scripts.phase4_selective_refresh import (
        SelectiveBidirectionalRefresh
    )


STAGES = [
    "early",
    "mid_early",
    "mid_late",
    "late",
]


class BudgetedSensitivityRefresh(
    SelectiveBidirectionalRefresh
):
    """
    Phase 5:
    Sensitivity-aware recomputation allocation.

    Core question:
        Under the same recomputation budget,
        can we preserve more quality by spending
        computation where Phase 2B says it matters?

    mode:
        dense
            recompute everything

        uniform
            same refresh fraction for every
            layer/stage

        sensitivity
            layer/stage-specific refresh fractions
            calibrated from Phase 2B

    Always-active tokens:
        - still masked
        - newly revealed
        - recently revealed

    Only older already-revealed tokens compete
    for the refresh budget.
    """

    def __init__(
        self,
        diffusion_model,
        num_steps,
        mode,
        budget,
        policy_json=None,
        grace_steps=1,
        trace_csv=None,
    ):

        super().__init__(
            diffusion_model=diffusion_model,
            num_steps=num_steps,

            policy="selective",

            selective_start_frac=0.0,

            # Parent interval is unused here.
            refresh_interval=1,

            grace_steps=grace_steps,

            # Phase 5 isolates Transformer refresh.
            sparse_output_head=False,

            trace_csv=trace_csv,
        )

        self.mode = str(
            mode
        )

        self.budget = float(
            budget
        )

        if self.mode not in {
            "dense",
            "uniform",
            "sensitivity",
        }:
            raise ValueError(
                "mode must be dense, uniform, "
                "or sensitivity"
            )

        if not (
            0 < self.budget <= 1
        ):
            raise ValueError(
                "budget must be in (0,1]"
            )

        self.policy_data = None

        if policy_json:

            self.policy_data = (
                json.loads(
                    Path(
                        policy_json
                    ).read_text()
                )
            )

        if (
            self.mode
            == "sensitivity"
            and self.policy_data
            is None
        ):
            raise ValueError(
                "sensitivity mode requires "
                "policy_json"
            )


        # Per-layer last refresh times.
        self.last_refresh = {}


        # ---------------------------------------------
        # More detailed Phase-5 accounting
        # ---------------------------------------------

        self.total_layer_token_positions = 0
        self.total_active_layer_tokens = 0

        self.total_stable_candidates = 0
        self.total_optional_refreshed = 0

        self.refreshed_sensitivity_sum = 0.0
        self.skipped_sensitivity_sum = 0.0

        self.refreshed_sensitivity_count = 0
        self.skipped_sensitivity_count = 0


        self.dense_transformer_macs = 0.0
        self.phase5_transformer_macs = 0.0

        self.dense_total_macs = 0.0
        self.phase5_total_macs = 0.0


    # =====================================================
    # Stage
    # =====================================================

    def _stage_name(
        self,
    ):

        frac = (
            self.forward_idx
            / max(
                self.num_steps - 1,
                1,
            )
        )

        if frac < 0.25:
            return "early"

        if frac < 0.50:
            return "mid_early"

        if frac < 0.75:
            return "mid_late"

        return "late"


    # =====================================================
    # Refresh fraction / calibration score
    # =====================================================

    def _refresh_fraction(
        self,
        stage,
        layer_idx,
    ):

        if self.mode == "dense":
            return 1.0

        if self.mode == "uniform":
            return self.budget

        return float(
            self.policy_data[
                "fractions"
            ][stage][
                str(layer_idx)
            ]
        )


    def _sensitivity_score(
        self,
        stage,
        layer_idx,
    ):

        if self.policy_data is None:
            return 1.0

        return float(
            self.policy_data[
                "scores"
            ][stage][
                str(layer_idx)
            ]
        )


    # =====================================================
    # Token-state masks
    # =====================================================

    def _update_token_state(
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

            newly_unmasked = (
                torch.zeros_like(
                    tokens,
                    dtype=torch.bool,
                )
            )

            return newly_unmasked


        newly_unmasked = (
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
            newly_unmasked
        ] = self.forward_idx

        return newly_unmasked


    def _base_masks(
        self,
        tokens,
        newly_unmasked,
    ):

        still_masked = (
            tokens
            == self.mask_index
        )

        unmasked = (
            tokens
            != self.mask_index
        )

        recently_unmasked = (
            unmasked
            &
            (self.reveal_step >= 0)
            &
            (
                (
                    self.forward_idx
                    - self.reveal_step
                )
                <= self.grace_steps
            )
        )

        mandatory = (
            still_masked
            |
            newly_unmasked
            |
            recently_unmasked
        )

        stable_known = (
            unmasked
            &
            (~mandatory)
        )

        return (
            mandatory,
            stable_known,
        )


    # =====================================================
    # Budget allocation INSIDE a layer
    # =====================================================

    def _layer_active_mask(
        self,
        tokens,
        mandatory,
        stable_known,
        layer_idx,
        stage,
    ):

        # First forward initializes complete cache.
        if (
            self.previous_tokens
            is None
            or layer_idx
            not in self.h_cache
        ):

            return torch.ones_like(
                tokens,
                dtype=torch.bool,
            )


        active = (
            mandatory.clone()
        )

        stable_idx = (
            stable_known[0]
            .nonzero(
                as_tuple=False
            )
            .flatten()
        )

        n_stable = int(
            stable_idx.numel()
        )

        if n_stable == 0:
            return active


        fraction = (
            self._refresh_fraction(
                stage,
                layer_idx,
            )
        )


        if fraction >= 1.0:

            active[
                0,
                stable_idx
            ] = True

            return active


        k = int(
            round(
                fraction
                * n_stable
            )
        )

        k = max(
            0,
            min(
                k,
                n_stable,
            )
        )


        if k == 0:
            return active


        # ---------------------------------------------
        # Fairness:
        # refresh the stalest positions first.
        # ---------------------------------------------

        if layer_idx not in (
            self.last_refresh
        ):

            self.last_refresh[
                layer_idx
            ] = torch.zeros(
                tokens.shape,
                dtype=torch.long,
                device=tokens.device,
            )


        last = (
            self.last_refresh[
                layer_idx
            ][
                0,
                stable_idx
            ]
        )

        ages = (
            self.forward_idx
            - last
        ).float()


        # Deterministic positional tiebreak.
        tie = (
            stable_idx.float()
            / max(
                tokens.shape[1],
                1,
            )
            * 1e-4
        )

        priority = (
            ages
            + tie
        )


        selected_rel = torch.topk(
            priority,
            k=k,
            largest=True,
        ).indices


        selected = (
            stable_idx[
                selected_rel
            ]
        )


        active[
            0,
            selected
        ] = True

        return active


    # =====================================================
    # MAC accounting
    # =====================================================

    def _record_layer_compute(
        self,
        S,
        A,
    ):

        D = int(
            self.dit.config.hidden_dim
        )

        dense = (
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

        sparse = (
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

        self.dense_transformer_macs += (
            dense
        )

        self.phase5_transformer_macs += (
            sparse
        )


    # =====================================================
    # Complete forward
    # =====================================================

    @torch.no_grad()
    def forward(
        self,
        tokens,
        sigma,
    ):

        if tokens.shape[0] != 1:
            raise ValueError(
                "Phase 5 prototype "
                "requires batch_size=1."
            )


        B, S = tokens.shape

        sigma = (
            self.model
            ._process_sigma(
                sigma
            )
        )


        if not (
            self.dit.config
            .time_conditioning
        ):

            sigma = (
                torch.zeros_like(
                    sigma
                )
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


        newly_unmasked = (
            self._update_token_state(
                tokens
            )
        )


        (
            mandatory,
            stable_known,
        ) = self._base_masks(
            tokens,
            newly_unmasked,
        )


        stage = (
            self._stage_name()
        )


        per_layer_active = []


        with torch.cuda.amp.autocast(
            dtype=torch.bfloat16
        ):

            for (
                layer_idx,
                block,
            ) in enumerate(
                self.blocks
            ):

                active = (
                    self._layer_active_mask(
                        tokens,
                        mandatory,
                        stable_known,
                        layer_idx,
                        stage,
                    )
                )

                A = int(
                    active.sum().item()
                )


                self._record_layer_compute(
                    S=S,
                    A=A,
                )


                self.total_layer_token_positions += (
                    S
                )

                self.total_active_layer_tokens += (
                    A
                )


                n_stable = int(
                    stable_known
                    .sum()
                    .item()
                )

                optional_selected = int(
                    (
                        active
                        &
                        stable_known
                    )
                    .sum()
                    .item()
                )


                self.total_stable_candidates += (
                    n_stable
                )

                self.total_optional_refreshed += (
                    optional_selected
                )


                sens = (
                    self._sensitivity_score(
                        stage,
                        layer_idx,
                    )
                )


                refreshed = (
                    optional_selected
                )

                skipped = (
                    n_stable
                    - optional_selected
                )


                self.refreshed_sensitivity_sum += (
                    sens
                    * refreshed
                )

                self.refreshed_sensitivity_count += (
                    refreshed
                )


                self.skipped_sensitivity_sum += (
                    sens
                    * skipped
                )

                self.skipped_sensitivity_count += (
                    skipped
                )


                # -----------------------------------------
                # Actual selective computation.
                # -----------------------------------------

                x = self._selective_block(
                    layer_idx,
                    block,
                    x,
                    rotary_cos_sin,
                    c,
                    active,
                )


                if layer_idx not in (
                    self.last_refresh
                ):

                    self.last_refresh[
                        layer_idx
                    ] = torch.zeros(
                        tokens.shape,
                        dtype=torch.long,
                        device=tokens.device,
                    )


                self.last_refresh[
                    layer_idx
                ][
                    active
                ] = self.forward_idx


                per_layer_active.append(
                    A
                )


            output = (
                self._output_probs(
                    x,
                    tokens,
                    c,
                )
            )


        # =================================================
        # Include FULL vocabulary head in both compute totals
        # so Phase 5 isolates Transformer refresh.
        # =================================================

        D = int(
            self.dit.config.hidden_dim
        )

        V = int(
            self.model.vocab_size
        )

        head_macs = (
            S
            * D
            * V
        )


        self.dense_total_macs = (
            self.dense_transformer_macs
            + (
                (self.forward_idx + 1)
                * head_macs
            )
        )


        self.phase5_total_macs = (
            self.phase5_transformer_macs
            + (
                (self.forward_idx + 1)
                * head_macs
            )
        )


        mean_active_this_step = (
            sum(
                per_layer_active
            )
            /
            (
                len(
                    per_layer_active
                )
                * S
            )
        )


        self.trace.append(
            {
                "forward_idx":
                    self.forward_idx,

                "stage":
                    stage,

                "masked_tokens":
                    int(
                        (
                            tokens
                            == self.mask_index
                        )
                        .sum()
                        .item()
                    ),

                "newly_unmasked":
                    int(
                        newly_unmasked
                        .sum()
                        .item()
                    ),

                "stable_candidates":
                    int(
                        stable_known
                        .sum()
                        .item()
                    ),

                "mean_active_fraction":
                    mean_active_this_step,

                "min_active_tokens":
                    min(
                        per_layer_active
                    ),

                "max_active_tokens":
                    max(
                        per_layer_active
                    ),
            }
        )


        self.previous_tokens = (
            tokens.detach().clone()
        )

        self.forward_idx += 1

        return output


    # =====================================================
    # Install
    # =====================================================

    def install(
        self,
    ):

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
            "[Phase5-BudgetedRefresh] "
            f"mode={self.mode}, "
            f"budget={self.budget}, "
            f"grace={self.grace_steps}"
        )


    # =====================================================
    # Summary
    # =====================================================

    def summary(
        self,
    ):

        if (
            self.total_layer_token_positions
            > 0
        ):

            active_fraction = (
                self.total_active_layer_tokens
                /
                self.total_layer_token_positions
            )

        else:
            active_fraction = 1.0


        if (
            self.total_stable_candidates
            > 0
        ):

            optional_fraction = (
                self.total_optional_refreshed
                /
                self.total_stable_candidates
            )

        else:
            optional_fraction = 1.0


        if (
            self.dense_transformer_macs
            > 0
        ):

            transformer_ratio = (
                self.phase5_transformer_macs
                /
                self.dense_transformer_macs
            )

        else:
            transformer_ratio = 1.0


        if (
            self.dense_total_macs
            > 0
        ):

            total_ratio = (
                self.phase5_total_macs
                /
                self.dense_total_macs
            )

        else:
            total_ratio = 1.0


        if (
            self.refreshed_sensitivity_count
            > 0
        ):

            mean_refresh_sens = (
                self.refreshed_sensitivity_sum
                /
                self.refreshed_sensitivity_count
            )

        else:
            mean_refresh_sens = 0.0


        if (
            self.skipped_sensitivity_count
            > 0
        ):

            mean_skip_sens = (
                self.skipped_sensitivity_sum
                /
                self.skipped_sensitivity_count
            )

        else:
            mean_skip_sens = 0.0


        return {
            "mode":
                self.mode,

            "budget":
                self.budget,

            "n_model_forwards":
                self.forward_idx,

            "mean_active_fraction":
                active_fraction,

            "actual_optional_refresh_fraction":
                optional_fraction,

            "transformer_compute_reduction":
                1.0
                - transformer_ratio,

            "total_compute_reduction":
                1.0
                - total_ratio,

            "mean_refreshed_sensitivity":
                mean_refresh_sens,

            "mean_skipped_sensitivity":
                mean_skip_sens,
        }


    # =====================================================
    # Cleanup
    # =====================================================

    def remove(
        self,
    ):

        if self.trace_csv is not None:

            self.trace_csv.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if self.trace:

                with (
                    self.trace_csv
                    .open(
                        "w",
                        newline="",
                    )
                ) as f:

                    writer = csv.DictWriter(
                        f,
                        fieldnames=(
                            self.trace[0]
                            .keys()
                        ),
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
