"""
TrSFT Trainer (Phase 0 of ECSD, §3).

Trust-Region SFT warm-up that avoids mode-covering by weighting per-token
gradients with a trust-region parameter α. Only trains on samples where
the model already has partial understanding (pass@k > 0).

Extends TRL's SFTTrainer with the TrSFT loss.
"""

import torch
import torch.nn.functional as F
from transformers.modeling_utils import PreTrainedModel

from trl import SFTTrainer, SFTConfig

from ecsd.losses.trsft_loss import trsft_loss


class TrSFTTrainer(SFTTrainer):
    """
    SFT trainer with Trust-Region token weighting (§3.2).

    Key difference from standard SFT:
      - Per-token loss weight: w_n = min(1, α · p_θ(y_n) / p_E(y_n))
      - Tokens where the model has very low probability get down-weighted
      - This prevents mode-covering and preserves exploration space for RL
    """

    def __init__(
        self,
        alpha: float = 0.2,
        **kwargs,
    ):
        """
        Args:
            alpha: Trust-region parameter in (0, 1].
                   Smaller α → stronger mode-seeking bias.
                   Recommended: 0.2 (§5.4).
            **kwargs: Arguments passed to SFTTrainer.
        """
        super().__init__(**kwargs)
        self.alpha = alpha
        print(f"\n{'='*80}")
        print(f"TrSFT TRAINER INITIALIZED")
        print(f"  Trust-region alpha: {self.alpha}")
        print(f"{'='*80}\n")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Override SFTTrainer's compute_loss with TrSFT weighted NLL.

        The standard SFT loss is:
            L = -Σ_n log p_θ(y_n | x, y_{<n})

        TrSFT modifies this to:
            L = -Σ_n min(1, α · p_θ(y_n)) · log p_θ(y_n | x, y_{<n})
        """
        # Standard forward pass
        outputs = model(**inputs)
        logits = outputs.logits

        # Get labels (provided by SFTTrainer's data collator)
        labels = inputs.get("labels", None)
        if labels is None:
            # Fallback: use input_ids shifted by 1
            labels = inputs["input_ids"].clone()

        # Shift for next-token prediction: logits[:-1] predicts labels[1:]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Compute TrSFT loss
        loss = trsft_loss(
            logits=shift_logits,
            labels=shift_labels,
            alpha=self.alpha,
            reference_logits=None,  # Use simplified form: w = min(1, α·p_θ)
        )

        if return_outputs:
            return loss, outputs
        return loss
