import torch


class StaleKVReuse:
    """
    Phase 3B:
    Trajectory-level stale K/V intervention.

    Purpose
    -------
    Test whether bidirectional attention really needs freshly
    recomputed K/V representations from every already-revealed
    token at every denoising step.

    IMPORTANT
    ---------
    This is NOT yet a runtime optimization.

    attn_qkv is still computed normally. We overwrite selected
    current K/V states with cached older K/V states immediately
    after the projection and before RoPE + attention.

    Therefore this experiment measures trajectory-level
    functional tolerance to stale K/V, not real speedup.
    """

    def __init__(
        self,
        diffusion_model,
        num_steps,
        layers,
        start_frac=0.0,
        end_frac=1.0,
        refresh_interval=2,
        max_tokens_per_layer=32,
        seed=123,
        require_full_budget=True,
    ):
        self.model = diffusion_model

        # Diffusion model -> HF MDLM
        self.hf_model = diffusion_model.backbone

        # HF MDLM -> DITBackbone
        self.dit = self.hf_model.backbone
        self.blocks = self.dit.blocks

        self.mask_index = diffusion_model.mask_index

        self.num_steps = int(num_steps)

        self.layers = set(
            int(x) for x in layers
        )

        self.start_frac = float(start_frac)
        self.end_frac = float(end_frac)

        self.refresh_interval = int(
            refresh_interval
        )

        self.max_tokens_per_layer = int(
            max_tokens_per_layer
        )

        self.seed = int(seed)

        self.require_full_budget = bool(
            require_full_budget
        )

        if not (
            0.0
            <= self.start_frac
            <= self.end_frac
            <= 1.0
        ):
            raise ValueError(
                "Require "
                "0 <= start_frac <= end_frac <= 1."
            )

        if self.refresh_interval < 1:
            raise ValueError(
                "refresh_interval must be >= 1"
            )

        # ---------------------------------------------
        # Current diffusion state
        # ---------------------------------------------

        self.forward_idx = -1
        self.previous_x = None
        self.current_x = None

        # ---------------------------------------------
        # Per-layer cache
        #
        # Cache is BEFORE RoPE.
        # ---------------------------------------------

        self.cache_k = {}
        self.cache_v = {}
        self.cache_tokens = {}
        self.cache_step = {}

        # ---------------------------------------------
        # Metrics
        # ---------------------------------------------

        self.total_layer_token_positions = 0
        self.window_layer_token_positions = 0

        self.eligible_positions = 0
        self.reused_positions = 0

        self.refresh_events = 0
        self.reuse_events = 0
        self.skipped_budget_events = 0

        self.weighted_cache_age = 0

        self.per_layer_reused = {
            int(layer): 0
            for layer in self.layers
        }

        self.handles = []

    # =====================================================
    # Helpers
    # =====================================================

    def _step_fraction(self):
        if self.num_steps <= 1:
            return 1.0

        return (
            self.forward_idx
            / float(self.num_steps - 1)
        )

    def _in_reuse_window(self):
        frac = self._step_fraction()

        return (
            self.start_frac
            <= frac
            <= self.end_frac
        )

    def _store_cache(
        self,
        layer_idx,
        current_k,
        current_v,
    ):
        self.cache_k[layer_idx] = (
            current_k.detach().clone()
        )

        self.cache_v[layer_idx] = (
            current_v.detach().clone()
        )

        self.cache_tokens[layer_idx] = (
            self.current_x.detach().clone()
        )

        self.cache_step[layer_idx] = (
            self.forward_idx
        )

    # =====================================================
    # Track diffusion state
    # =====================================================

    def model_pre_hook(
        self,
        module,
        args,
        kwargs,
    ):
        self.forward_idx += 1

        # Ignore any extra final model call outside the
        # actual configured DDPM trajectory.
        if self.forward_idx >= self.num_steps:
            self.previous_x = self.current_x
            self.current_x = None
            return

        if len(args) > 0:
            x = args[0]
        else:
            x = kwargs.get(
                "input_ids",
                None,
            )

        if x is None:
            raise RuntimeError(
                "Could not locate MDLM token input "
                "inside forward hook."
            )

        self.previous_x = self.current_x

        self.current_x = (
            x.detach().clone()
        )

    # =====================================================
    # Deterministic token subset
    # =====================================================

    def _select_positions(
        self,
        eligible,
        layer_idx,
    ):
        flat = (
            eligible
            .flatten()
            .nonzero(
                as_tuple=False
            )
            .flatten()
        )

        n_eligible = int(
            flat.numel()
        )

        if n_eligible == 0:
            return None

        if (
            self.max_tokens_per_layer > 0
        ):
            requested = (
                self.max_tokens_per_layer
            )

            if (
                self.require_full_budget
                and n_eligible < requested
            ):
                return None

            n_select = min(
                requested,
                n_eligible,
            )

        else:
            n_select = n_eligible

        generator = torch.Generator(
            device=eligible.device
        )

        generator.manual_seed(
            self.seed
            + 1_000_003
            * int(self.forward_idx)
            + 1_009
            * int(layer_idx)
        )

        permutation = torch.randperm(
            n_eligible,
            generator=generator,
            device=eligible.device,
        )

        chosen = flat[
            permutation[:n_select]
        ]

        selected = torch.zeros_like(
            eligible,
            dtype=torch.bool,
        )

        selected.view(-1)[
            chosen
        ] = True

        return selected

    # =====================================================
    # K/V intervention
    # =====================================================

    def make_qkv_hook(
        self,
        layer_idx,
    ):
        def hook(
            module,
            inputs,
            output,
        ):
            if self.current_x is None:
                return output

            if layer_idx not in self.layers:
                return output

            if output.ndim != 3:
                raise RuntimeError(
                    "Expected attn_qkv output "
                    "[B, S, 3*D]."
                )

            B, S, three_d = output.shape

            if three_d % 3 != 0:
                raise RuntimeError(
                    "QKV final dimension "
                    "is not divisible by 3."
                )

            D = three_d // 3

            qkv = output.reshape(
                B,
                S,
                3,
                D,
            )

            # Current states BEFORE RoPE.
            current_k = (
                qkv[:, :, 1, :]
            )

            current_v = (
                qkv[:, :, 2, :]
            )

            self.total_layer_token_positions += (
                B * S
            )

            # -------------------------------------------------
            # Outside reuse window:
            # always maintain a fresh cache.
            # -------------------------------------------------

            if not self._in_reuse_window():

                self._store_cache(
                    layer_idx,
                    current_k,
                    current_v,
                )

                return output

            self.window_layer_token_positions += (
                B * S
            )

            # -------------------------------------------------
            # Need a previous diffusion state/cache.
            # -------------------------------------------------

            if self.previous_x is None:

                self._store_cache(
                    layer_idx,
                    current_k,
                    current_v,
                )

                return output

            if layer_idx not in self.cache_k:

                self._store_cache(
                    layer_idx,
                    current_k,
                    current_v,
                )

                return output

            # -------------------------------------------------
            # Periodic refresh.
            #
            # interval=2:
            # refresh, reuse, refresh, reuse, ...
            # -------------------------------------------------

            cache_age = (
                self.forward_idx
                - self.cache_step[layer_idx]
            )

            if (
                cache_age
                >= self.refresh_interval
            ):
                self._store_cache(
                    layer_idx,
                    current_k,
                    current_v,
                )

                self.refresh_events += 1

                return output

            # -------------------------------------------------
            # Eligible token:
            #
            # - unmasked in previous state
            # - still unmasked now
            # - discrete token did not change
            # - same token as when cache was created
            #
            # This explicitly avoids newly revealed tokens.
            # -------------------------------------------------

            previously_unmasked = (
                (
                    self.previous_x
                    != self.mask_index
                )
                &
                (
                    self.current_x
                    != self.mask_index
                )
                &
                (
                    self.previous_x
                    == self.current_x
                )
            )

            cache_tokens = (
                self.cache_tokens[
                    layer_idx
                ]
            )

            if (
                cache_tokens.shape
                != self.current_x.shape
            ):
                self._store_cache(
                    layer_idx,
                    current_k,
                    current_v,
                )

                return output

            eligible = (
                previously_unmasked
                &
                (
                    cache_tokens
                    == self.current_x
                )
            )

            n_eligible = int(
                eligible.sum().item()
            )

            self.eligible_positions += (
                n_eligible
            )

            selected = (
                self._select_positions(
                    eligible,
                    layer_idx,
                )
            )

            if selected is None:

                self.skipped_budget_events += 1

                # No intervention occurred, so keep
                # the cache fresh.
                self._store_cache(
                    layer_idx,
                    current_k,
                    current_v,
                )

                return output

            n_reused = int(
                selected.sum().item()
            )

            # -------------------------------------------------
            # Current Q is preserved.
            #
            # Only K and V are replaced.
            # -------------------------------------------------

            modified = (
                qkv.clone()
            )

            modified_k = (
                modified[:, :, 1, :]
            )

            modified_v = (
                modified[:, :, 2, :]
            )

            modified_k[selected] = (
                self.cache_k[
                    layer_idx
                ][selected]
            )

            modified_v[selected] = (
                self.cache_v[
                    layer_idx
                ][selected]
            )

            # Do NOT refresh cache on a reuse step.
            # Otherwise it would stop being stale.

            self.reused_positions += (
                n_reused
            )

            self.reuse_events += 1

            self.per_layer_reused[
                int(layer_idx)
            ] += n_reused

            self.weighted_cache_age += (
                n_reused
                * cache_age
            )

            return modified.reshape_as(
                output
            )

        return hook

    # =====================================================
    # Register
    # =====================================================

    def register(self):

        self.handles.append(
            self.hf_model
            .register_forward_pre_hook(
                self.model_pre_hook,
                with_kwargs=True,
            )
        )

        for layer_idx in sorted(
            self.layers
        ):
            if not (
                0
                <= layer_idx
                < len(self.blocks)
            ):
                raise ValueError(
                    f"Invalid layer: "
                    f"{layer_idx}"
                )

            self.handles.append(
                self.blocks[
                    layer_idx
                ]
                .attn_qkv
                .register_forward_hook(
                    self.make_qkv_hook(
                        layer_idx
                    )
                )
            )

        print(
            "[Phase3B-StaleKVReuse] "
            f"layers={sorted(self.layers)}, "
            f"window="
            f"{self.start_frac:.2f}-"
            f"{self.end_frac:.2f}, "
            f"refresh="
            f"{self.refresh_interval}, "
            f"max_tokens="
            f"{self.max_tokens_per_layer}"
        )

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        if (
            self.total_layer_token_positions
            > 0
        ):
            reuse_fraction_total = (
                self.reused_positions
                /
                self.total_layer_token_positions
            )
        else:
            reuse_fraction_total = 0.0

        if (
            self.window_layer_token_positions
            > 0
        ):
            reuse_fraction_window = (
                self.reused_positions
                /
                self.window_layer_token_positions
            )
        else:
            reuse_fraction_window = 0.0

        if self.eligible_positions > 0:
            reuse_fraction_eligible = (
                self.reused_positions
                /
                self.eligible_positions
            )
        else:
            reuse_fraction_eligible = 0.0

        if self.reused_positions > 0:
            mean_cache_age = (
                self.weighted_cache_age
                /
                self.reused_positions
            )
        else:
            mean_cache_age = 0.0

        return {
            "layers":
                sorted(self.layers),

            "start_frac":
                self.start_frac,

            "end_frac":
                self.end_frac,

            "refresh_interval":
                self.refresh_interval,

            "max_tokens_per_layer":
                self.max_tokens_per_layer,

            "reused_token_positions":
                self.reused_positions,

            "reused_kv_vectors":
                2 * self.reused_positions,

            "eligible_positions":
                self.eligible_positions,

            "total_layer_token_positions":
                self.total_layer_token_positions,

            "window_layer_token_positions":
                self.window_layer_token_positions,

            "reuse_fraction_total":
                reuse_fraction_total,

            "reuse_fraction_window":
                reuse_fraction_window,

            "reuse_fraction_eligible":
                reuse_fraction_eligible,

            "mean_cache_age_steps":
                mean_cache_age,

            "refresh_events":
                self.refresh_events,

            "reuse_events":
                self.reuse_events,

            "skipped_budget_events":
                self.skipped_budget_events,

            "per_layer_reused":
                self.per_layer_reused,
        }

    # =====================================================
    # Remove
    # =====================================================

    def remove(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()
