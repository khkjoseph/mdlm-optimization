import torch


class StaleHiddenReuse:
    """
    Experimental quality-sensitivity ablation.

    IMPORTANT:
    This does NOT reduce actual compute.
    The block still executes normally.

    After computation, selected token outputs are replaced
    with cached outputs from a previous refresh step.

    Purpose:
        Test whether stale representations can be reused
        without significantly damaging generation quality.
    """

    def __init__(
        self,
        diffusion_model,
        num_steps,
        layers,
        refresh_interval=2,
    ):

        self.model = diffusion_model

        self.hf_model = (
            diffusion_model.backbone
        )

        self.dit = (
            self.hf_model.backbone
        )

        self.blocks = (
            self.dit.blocks
        )

        self.mask_index = (
            diffusion_model.mask_index
        )

        self.num_steps = num_steps

        self.layers = set(
            int(x)
            for x in layers
        )

        self.refresh_interval = (
            int(refresh_interval)
        )

        if self.refresh_interval < 2:
            raise ValueError(
                "refresh_interval must be >= 2"
            )

        self.forward_idx = -1

        self.previous_x = None
        self.current_x = None

        # Cached block output from most recent refresh.
        self.cache = {}

        # Which token positions were valid unmasked
        # positions when the cache was refreshed.
        self.cache_valid = {}

        self.handles = []

        self.reused_positions = 0
        self.total_selected_positions = 0

        self.refresh_steps = 0
        self.reuse_steps = 0


    # -----------------------------------------------------
    # Track diffusion states
    # -----------------------------------------------------

    def model_pre_hook(
        self,
        module,
        inputs,
    ):

        self.forward_idx += 1

        # Do not modify final noise-removal forward.
        if self.forward_idx >= self.num_steps:
            self.current_x = None
            return

        x = inputs[0].detach()

        self.previous_x = self.current_x

        self.current_x = x.clone()


    # -----------------------------------------------------
    # Hook for selected Transformer blocks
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

            if self.current_x is None:
                return output

            if layer_idx not in self.layers:
                return output

            B, S, _ = output.shape

            self.total_selected_positions += (
                B * S
            )

            # First forward: establish cache.
            if self.previous_x is None:

                self.cache[layer_idx] = (
                    output.detach().clone()
                )

                self.cache_valid[layer_idx] = (
                    self.current_x
                    != self.mask_index
                ).clone()

                return output


            # -------------------------------------------------
            # Periodic refresh
            # -------------------------------------------------

            if (
                self.forward_idx
                % self.refresh_interval
                == 0
            ):

                self.cache[layer_idx] = (
                    output.detach().clone()
                )

                self.cache_valid[layer_idx] = (
                    self.current_x
                    != self.mask_index
                ).clone()

                self.refresh_steps += 1

                return output


            # No usable cache yet.
            if layer_idx not in self.cache:
                return output


            # -------------------------------------------------
            # Reuse only tokens that:
            #
            # 1. were already unmasked
            # 2. remain unmasked
            # 3. have same token identity
            # 4. were already valid at last cache refresh
            # -------------------------------------------------

            previously_unmasked = (
                (self.previous_x != self.mask_index)
                &
                (self.current_x != self.mask_index)
                &
                (self.previous_x == self.current_x)
            )

            eligible = (
                previously_unmasked
                &
                self.cache_valid[layer_idx]
            )

            n_reused = int(
                eligible.sum().item()
            )

            if n_reused == 0:
                return output

            modified = output.clone()

            modified[eligible] = (
                self.cache[layer_idx][eligible]
            )

            self.reused_positions += n_reused
            self.reuse_steps += 1

            return modified

        return hook


    # -----------------------------------------------------
    # Register
    # -----------------------------------------------------

    def register(self):

        self.handles.append(
            self.hf_model
            .register_forward_pre_hook(
                self.model_pre_hook
            )
        )

        for layer_idx in self.layers:

            if (
                layer_idx < 0
                or layer_idx >= len(self.blocks)
            ):
                raise ValueError(
                    f"Invalid layer: {layer_idx}"
                )

            self.handles.append(
                self.blocks[layer_idx]
                .register_forward_hook(
                    self.make_block_hook(
                        layer_idx
                    )
                )
            )

        print(
            "[StaleHiddenReuse] "
            f"layers={sorted(self.layers)}, "
            f"refresh_interval="
            f"{self.refresh_interval}"
        )


    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    def summary(self):

        if self.total_selected_positions == 0:
            fraction = 0.0
        else:
            fraction = (
                self.reused_positions
                /
                self.total_selected_positions
            )

        return {
            "layers":
                sorted(self.layers),

            "refresh_interval":
                self.refresh_interval,

            "reused_layer_token_positions":
                self.reused_positions,

            "total_selected_layer_token_positions":
                self.total_selected_positions,

            "reuse_fraction":
                fraction,

            "refresh_events":
                self.refresh_steps,

            "reuse_events":
                self.reuse_steps,
        }


    # -----------------------------------------------------
    # Remove
    # -----------------------------------------------------

    def remove(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()

