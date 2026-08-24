import csv
from pathlib import Path

import torch
import torch.nn.functional as F


class Phase2BSensitivity:
    """
    Phase 2B:
    Does a small hidden-state update have a small
    functional effect?

    For controlled adjacent masking states:
        x_prev -> x_curr

    1. capture H_prev and H_curr
    2. select previously-unmasked token positions
    3. replace H_curr with H_prev at one layer
    4. compare baseline vs stale predictions

    IMPORTANT:
    This is a sensitivity experiment, not a speed benchmark.
    """

    def __init__(
        self,
        model,
        csv_path,
        stages=(0.8, 0.6, 0.4, 0.2),
        dt=0.01,
        intervention_size=32,
        seed=123,
    ):
        self.model = model
        self.csv_path = Path(csv_path)

        self.csv_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.stages = list(stages)
        self.dt = float(dt)
        self.intervention_size = int(intervention_size)
        self.seed = int(seed)

        if model.parameterization != "subs":
            raise ValueError(
                "Phase 2B currently assumes "
                "parameterization=subs"
            )

        # Diffusion
        # -> HF MDLM
        # -> DITBackbone
        # -> Transformer blocks
        self.blocks = (
            model.backbone.backbone.blocks
        )

        self.mask_index = model.mask_index

        self.fieldnames = [
            "batch_idx",
            "stage",
            "t_prev",
            "t_curr",
            "layer",
            "n_intervened",
            "n_previously_unmasked",
            "n_masked_eval",
            "mask_ratio",
            "revealed_fraction",
            "h_drift",
            "baseline_nll",
            "stale_nll",
            "delta_nll",
            "abs_delta_nll",
            "delta_nll_pct",
            "output_kl",
            "top1_disagreement",
        ]

    # -----------------------------------------------------
    # CSV
    # -----------------------------------------------------

    def _append_rows(self, rows):
        exists = self.csv_path.exists()

        with self.csv_path.open(
            "a",
            newline="",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self.fieldnames,
            )

            if not exists:
                writer.writeheader()

            writer.writerows(rows)

    # -----------------------------------------------------
    # Capture all block outputs
    # -----------------------------------------------------

    @torch.no_grad()
    def _capture_forward(
        self,
        x,
        sigma,
    ):
        hidden = {}
        handles = []

        def make_hook(layer_idx):
            def hook(
                module,
                inputs,
                output,
            ):
                hidden[layer_idx] = (
                    output.detach().clone()
                )

            return hook

        for layer_idx, block in enumerate(
            self.blocks
        ):
            handles.append(
                block.register_forward_hook(
                    make_hook(layer_idx)
                )
            )

        try:
            log_probs = self.model(
                x,
                sigma,
            ).detach()

        finally:
            for handle in handles:
                handle.remove()

        return log_probs, hidden

    # -----------------------------------------------------
    # Forward with stale H at one layer
    # -----------------------------------------------------

    @torch.no_grad()
    def _stale_forward(
        self,
        x,
        sigma,
        layer_idx,
        previous_hidden,
        selected_positions,
    ):
        block = self.blocks[layer_idx]

        def stale_hook(
            module,
            inputs,
            output,
        ):
            modified = output.clone()

            modified[selected_positions] = (
                previous_hidden[
                    selected_positions
                ].to(
                    dtype=output.dtype,
                    device=output.device,
                )
            )

            return modified

        handle = block.register_forward_hook(
            stale_hook
        )

        try:
            log_probs = self.model(
                x,
                sigma,
            ).detach()

        finally:
            handle.remove()

        return log_probs

    # -----------------------------------------------------
    # Build controlled adjacent corruption states
    # -----------------------------------------------------

    @torch.no_grad()
    def _make_pair(
        self,
        x0,
        valid,
        t_curr_value,
        batch_idx,
        stage_idx,
    ):
        device = x0.device
        batch_size = x0.shape[0]

        t_curr = torch.full(
            (batch_size,),
            float(t_curr_value),
            device=device,
            dtype=torch.float32,
        )

        t_prev = torch.clamp(
            t_curr + self.dt,
            max=0.999,
        )

        sigma_curr, _ = self.model.noise(
            t_curr
        )

        sigma_prev, _ = self.model.noise(
            t_prev
        )

        move_curr = (
            1.0 - torch.exp(-sigma_curr)
        ).reshape(batch_size)

        move_prev = (
            1.0 - torch.exp(-sigma_prev)
        ).reshape(batch_size)

        if not torch.all(
            move_prev >= move_curr
        ):
            raise RuntimeError(
                "Expected previous state to be "
                "at least as masked as current state."
            )

        generator = torch.Generator(
            device=device
        )

        generator.manual_seed(
            self.seed
            + batch_idx * 1000
            + stage_idx * 10
        )

        u = torch.rand(
            x0.shape,
            device=device,
            generator=generator,
        )

        mask_tokens = torch.full_like(
            x0,
            self.mask_index,
        )

        x_prev = torch.where(
            u < move_prev[:, None],
            mask_tokens,
            x0,
        )

        x_curr = torch.where(
            u < move_curr[:, None],
            mask_tokens,
            x0,
        )

        # Respect padding / ignored positions.
        x_prev = torch.where(
            valid,
            x_prev,
            x0,
        )

        x_curr = torch.where(
            valid,
            x_curr,
            x0,
        )

        return (
            x_prev,
            x_curr,
            sigma_prev,
            sigma_curr,
            generator,
        )

    # -----------------------------------------------------
    # Analyze one validation batch
    # -----------------------------------------------------

    @torch.no_grad()
    def analyze_batch(
        self,
        batch,
        batch_idx,
    ):
        x0 = batch["input_ids"]

        # Keep implementation controlled/simple.
        if x0.shape[0] != 1:
            raise ValueError(
                "Use loader.eval_batch_size=1 "
                "for Phase 2B."
            )

        if "attention_mask" in batch:
            valid = (
                batch["attention_mask"].bool()
            )
        else:
            valid = torch.ones_like(
                x0,
                dtype=torch.bool,
            )

        rows = []

        stage_names = [
            "early",
            "mid_early",
            "mid_late",
            "late",
        ]

        for stage_idx, t_curr_value in enumerate(
            self.stages
        ):
            (
                x_prev,
                x_curr,
                sigma_prev,
                sigma_curr,
                generator,
            ) = self._make_pair(
                x0=x0,
                valid=valid,
                t_curr_value=t_curr_value,
                batch_idx=batch_idx,
                stage_idx=stage_idx,
            )

            # ---------------------------------------------
            # Token groups
            # ---------------------------------------------

            previously_unmasked = (
                (x_prev != self.mask_index)
                &
                (x_curr != self.mask_index)
                &
                valid
            )

            newly_unmasked = (
                (x_prev == self.mask_index)
                &
                (x_curr != self.mask_index)
                &
                valid
            )

            still_masked = (
                (x_curr == self.mask_index)
                &
                valid
            )

            eligible_flat = (
                previously_unmasked
                .flatten()
                .nonzero(
                    as_tuple=False
                )
                .flatten()
            )

            if (
                eligible_flat.numel()
                < self.intervention_size
            ):
                print(
                    f"[Phase2B] "
                    f"batch={batch_idx} "
                    f"t={t_curr_value}: "
                    f"not enough previously-"
                    f"unmasked positions "
                    f"({eligible_flat.numel()})"
                )
                continue

            if still_masked.sum() == 0:
                continue

            # Fixed number of interventions.
            permutation = torch.randperm(
                eligible_flat.numel(),
                device=x0.device,
                generator=generator,
            )

            chosen_flat = eligible_flat[
                permutation[
                    :self.intervention_size
                ]
            ]

            selected = torch.zeros_like(
                previously_unmasked,
                dtype=torch.bool,
            )

            selected.view(-1)[
                chosen_flat
            ] = True

            # ---------------------------------------------
            # Baseline representations
            # ---------------------------------------------

            _, h_prev = self._capture_forward(
                x_prev,
                sigma_prev[:, None],
            )

            baseline_logp, h_curr = (
                self._capture_forward(
                    x_curr,
                    sigma_curr[:, None],
                )
            )

            # Only evaluate positions that the model
            # still needs to predict.
            eval_mask = still_masked

            baseline_eval = (
                baseline_logp[
                    eval_mask
                ].float()
            )

            targets = (
                x0[
                    eval_mask
                ].long()
            )

            baseline_nll_vector = (
                -baseline_eval.gather(
                    dim=-1,
                    index=targets[:, None],
                ).squeeze(-1)
            )

            baseline_nll = (
                baseline_nll_vector
                .mean()
                .item()
            )

            # ---------------------------------------------
            # One intervention for each layer
            # ---------------------------------------------

            for layer_idx in range(
                len(self.blocks)
            ):
                # Numerical change of selected H.
                current_selected = (
                    h_curr[layer_idx][
                        selected
                    ].float()
                )

                previous_selected = (
                    h_prev[layer_idx][
                        selected
                    ].float()
                )

                cosine = F.cosine_similarity(
                    current_selected,
                    previous_selected,
                    dim=-1,
                )

                h_drift = (
                    1.0 - cosine
                ).mean().item()

                # Functional intervention.
                stale_logp = (
                    self._stale_forward(
                        x=x_curr,
                        sigma=sigma_curr[:, None],
                        layer_idx=layer_idx,
                        previous_hidden=(
                            h_prev[layer_idx]
                        ),
                        selected_positions=selected,
                    )
                )

                stale_eval = (
                    stale_logp[
                        eval_mask
                    ].float()
                )

                # -----------------------------------------
                # KL:
                # Did the output distribution change?
                # -----------------------------------------

                p_baseline = (
                    baseline_eval.exp()
                )

                kl_per_position = (
                    p_baseline
                    *
                    (
                        baseline_eval
                        - stale_eval
                    )
                ).sum(dim=-1)

                output_kl = (
                    kl_per_position
                    .clamp_min(0)
                    .mean()
                    .item()
                )

                # -----------------------------------------
                # Target NLL:
                # Did prediction of x0 get worse?
                # -----------------------------------------

                stale_nll_vector = (
                    -stale_eval.gather(
                        dim=-1,
                        index=targets[:, None],
                    ).squeeze(-1)
                )

                stale_nll = (
                    stale_nll_vector
                    .mean()
                    .item()
                )

                delta_vector = (
                    stale_nll_vector
                    - baseline_nll_vector
                )

                delta_nll = (
                    delta_vector
                    .mean()
                    .item()
                )

                abs_delta_nll = (
                    delta_vector
                    .abs()
                    .mean()
                    .item()
                )

                if baseline_nll > 0:
                    delta_nll_pct = (
                        100.0
                        * delta_nll
                        / baseline_nll
                    )
                else:
                    delta_nll_pct = 0.0

                # -----------------------------------------
                # Top-1:
                # Did the actual predicted token change?
                # -----------------------------------------

                baseline_top1 = (
                    baseline_eval.argmax(
                        dim=-1
                    )
                )

                stale_top1 = (
                    stale_eval.argmax(
                        dim=-1
                    )
                )

                top1_disagreement = (
                    (
                        baseline_top1
                        != stale_top1
                    )
                    .float()
                    .mean()
                    .item()
                )

                stage_name = (
                    stage_names[stage_idx]
                    if stage_idx
                    < len(stage_names)
                    else f"stage_{stage_idx}"
                )

                rows.append(
                    {
                        "batch_idx":
                            batch_idx,

                        "stage":
                            stage_name,

                        "t_prev":
                            float(
                                min(
                                    t_curr_value
                                    + self.dt,
                                    0.999,
                                )
                            ),

                        "t_curr":
                            float(
                                t_curr_value
                            ),

                        "layer":
                            layer_idx,

                        "n_intervened":
                            int(
                                selected.sum().item()
                            ),

                        "n_previously_unmasked":
                            int(
                                previously_unmasked
                                .sum()
                                .item()
                            ),

                        "n_masked_eval":
                            int(
                                eval_mask
                                .sum()
                                .item()
                            ),

                        "mask_ratio":
                            float(
                                eval_mask.sum().item()
                                / valid.sum().item()
                            ),

                        "revealed_fraction":
                            float(
                                newly_unmasked
                                .sum()
                                .item()
                                / valid.sum().item()
                            ),

                        "h_drift":
                            h_drift,

                        "baseline_nll":
                            baseline_nll,

                        "stale_nll":
                            stale_nll,

                        "delta_nll":
                            delta_nll,

                        "abs_delta_nll":
                            abs_delta_nll,

                        "delta_nll_pct":
                            delta_nll_pct,

                        "output_kl":
                            output_kl,

                        "top1_disagreement":
                            top1_disagreement,
                    }
                )

        self._append_rows(rows)

        print(
            f"[Phase2B] batch={batch_idx}: "
            f"wrote {len(rows)} rows -> "
            f"{self.csv_path}"
        )
