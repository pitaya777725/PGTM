"""
EC-OPSD Trainer (§4.2 of ECSD proposal).

Error-Conditioned On-Policy Self-Distillation. The core innovation of ECSD:
  1. For all-wrong samples (pass@k=0), generate experience summaries from
     error trajectories instead of directly injecting reference answers.
  2. Teacher context includes the experience summary, forcing the teacher
     to reason in the model's own style rather than copying the reference.
  3. Compute JSD loss between teacher and student distributions on the
     student's on-policy trajectory.

Extends TRL's SFTTrainer (same pattern as OPSD's OPSDTrainer).
"""

import random
import time
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import is_peft_model
from transformers import GenerationConfig, PreTrainedModel
from transformers.data.data_collator import DataCollator
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import TrainerCallback, TrainerState, TrainerControl

from trl import SFTTrainer
from trl.experimental.gold.gold_config import GOLDConfig
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.utils import disable_dropout_in_model, empty_cache

from ecsd.losses.jsd_loss import generalized_jsd_loss
from ecsd.data.collator import ECOPSDCollator


class ECOPSDTrainer(SFTTrainer):
    """
    Error-Conditioned On-Policy Self-Distillation Trainer.

    Training step:
      1. Generate on-policy completion from student (problem only)
      2. Teacher forward pass with experience-conditioned context
      3. Compute per-token JSD loss on the student's trajectory
      4. Gradient flows only through student logits
    """

    _tag_names = ["trl", "ecsd", "ec-opsd"]
    _name = "EC-OPSD"

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | str | None = None,
        args: GOLDConfig | None = None,
        train_dataset=None,
        eval_dataset=None,
        processing_class: PreTrainedTokenizerBase | None = None,
        data_collator: DataCollator | None = None,
        peft_config=None,
        # EC-OPSD specific
        beta: float = 0.5,
        temperature: float = 1.0,
        jsd_token_clip: float = 0.05,
        top_k_loss: int | None = None,
        fixed_teacher: bool = False,
        **kwargs,
    ):
        """
        Args:
            beta: JSD interpolation weight. 0=forward KL, 0.5=standard JSD, 1=reverse KL.
            temperature: Softmax temperature for JSD computation.
            jsd_token_clip: Max per-token JSD value (prevents style tokens dominating).
            top_k_loss: Restrict JSD to top-k teacher tokens (None = full vocab).
            fixed_teacher: Use initial policy (base model w/o LoRA) as teacher.
        """
        # Set up data collator if not provided
        if data_collator is None and processing_class is not None:
            data_collator = ECOPSDCollator(
                tokenizer=processing_class,
                max_length=args.max_length if args else 2048,
            )

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            peft_config=peft_config,
            **kwargs,
        )

        # Hyperparameters
        self.beta = beta
        self.temperature = temperature
        self.jsd_token_clip = jsd_token_clip
        self.top_k_loss = top_k_loss
        self.fixed_teacher = fixed_teacher

        if args and args.disable_dropout:
            disable_dropout_in_model(self.model)

        # Validate fixed_teacher
        if self.fixed_teacher and peft_config is None:
            raise ValueError(
                "fixed_teacher=True requires PEFT config. "
                "The fixed teacher disables LoRA adapters for the teacher forward pass."
            )

        # Generation config for student on-policy rollout
        self.generation_config = GenerationConfig(
            max_new_tokens=args.max_completion_length if args else 1024,
            temperature=temperature,
            do_sample=True,
            top_p=getattr(args, "top_p", 0.95),
            top_k=getattr(args, "top_k", 20),
            pad_token_id=processing_class.pad_token_id if processing_class else 0,
            use_cache=True,
        )
        if hasattr(self.model, "generation_config") and self.model.generation_config.eos_token_id is not None:
            self.generation_config.eos_token_id = self.model.generation_config.eos_token_id

        # Metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}

        # vLLM integration
        self.use_vllm = getattr(args, "use_vllm", False)

        print(f"\n{'='*80}")
        print(f"EC-OPSD TRAINER INITIALIZED")
        print(f"  beta (JSD weight): {self.beta}")
        print(f"  temperature: {self.temperature}")
        print(f"  jsd_token_clip: {self.jsd_token_clip}")
        print(f"  fixed_teacher: {self.fixed_teacher}")
        print(f"  max_completion_length: {self.generation_config.max_new_tokens}")
        print(f"{'='*80}\n")

    def _set_signature_columns_if_needed(self):
        """Ensure required columns are not removed by the trainer."""
        super()._set_signature_columns_if_needed()
        required = ["problem", "solution", "experience_summary", "fallback_to_standard"]
        if self._signature_columns is None:
            self._signature_columns = required
        else:
            for col in required:
                if col not in self._signature_columns:
                    self._signature_columns.append(col)

    def generate_on_policy_outputs(self, model, inputs):
        """
        Generate on-policy student completions.

        Args:
            model: The unwrapped model for generation.
            inputs: Collated batch dict with student_prompts etc.

        Returns:
            (generated_ids, attention_mask, labels): Full sequences with generation.
        """
        original_use_cache = model.config.use_cache
        model.config.use_cache = True

        try:
            outputs = model.generate(
                input_ids=inputs["student_prompts"],
                attention_mask=inputs.get("student_prompt_attention_mask"),
                generation_config=self.generation_config,
                return_dict_in_generate=True,
                use_cache=True,
            )
            generated_ids = outputs.sequences
        finally:
            model.config.use_cache = original_use_cache

        # Build attention mask and labels
        attention_mask = torch.ones_like(generated_ids)
        labels = generated_ids.clone()

        pad_id = self.processing_class.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
            attention_mask[generated_ids == pad_id] = 0

        return generated_ids, attention_mask, labels

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute EC-OPSD JSD loss.

        Pipeline:
          1. Student logits from [student_prompt + generation]
          2. Teacher logits from [teacher_prompt + generation] (with experience context)
          3. JSD loss on generation tokens only
        """
        student_prompt_len = inputs["student_prompt_length"]
        teacher_prompt_len = inputs["teacher_prompt_length"]
        sampled_token_ids = inputs["student_input_ids"][:, student_prompt_len:]
        shifted_labels = inputs["labels"][:, student_prompt_len:]

        # === Student forward ===
        outputs_student = model(
            input_ids=inputs["student_input_ids"],
            attention_mask=inputs["student_attention_mask"],
        )
        student_logits = outputs_student.logits[:, student_prompt_len - 1:-1, :]
        student_logits_for_loss = student_logits
        del outputs_student
        empty_cache()

        # === Teacher forward (no gradient) ===
        if self.fixed_teacher and is_peft_model(model):
            adapter_context = self.accelerator.unwrap_model(model).disable_adapter()
        else:
            adapter_context = nullcontext()

        with torch.no_grad(), adapter_context:
            outputs_teacher = model(
                input_ids=inputs["teacher_input_ids"],
                attention_mask=inputs["teacher_attention_mask"],
            )
            teacher_logits = outputs_teacher.logits[:, teacher_prompt_len - 1:-1, :]
            teacher_logits_for_loss = teacher_logits
            del outputs_teacher
            empty_cache()

        # === JSD Loss ===
        loss = generalized_jsd_loss(
            student_logits=student_logits_for_loss,
            teacher_logits=teacher_logits_for_loss,
            labels=shifted_labels,
            beta=self.beta,
            temperature=self.temperature,
            top_k=self.top_k_loss,
            token_clip=self.jsd_token_clip,
        )

        del student_logits_for_loss, teacher_logits_for_loss
        empty_cache()

        if return_outputs:
            class MinimalOutput:
                pass
            out = MinimalOutput()
            out.loss = loss
            return (loss, out)
        return loss

    def training_step(
        self, model: nn.Module, inputs: dict[str, Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        """
        Full EC-OPSD training step:
          1. Generate on-policy student completion
          2. Construct full student and teacher sequences
          3. Compute JSD loss
        """
        # === Generation phase ===
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped:
            generated_ids, gen_attn_mask, _ = self.generate_on_policy_outputs(
                unwrapped, inputs
            )

        student_prompt_len = inputs["student_prompt_length"]
        generation_ids = generated_ids[:, student_prompt_len:]

        # === Construct student full sequence ===
        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = gen_attn_mask

        # === Construct teacher full sequence: [teacher_prompt | generation] ===
        teacher_prompts = inputs["teacher_prompts"]
        teacher_full_ids = torch.cat([teacher_prompts, generation_ids], dim=1)
        teacher_attn = torch.ones_like(teacher_full_ids)
        if self.processing_class.pad_token_id is not None:
            teacher_attn[teacher_full_ids == self.processing_class.pad_token_id] = 0

        inputs["teacher_input_ids"] = teacher_full_ids
        inputs["teacher_attention_mask"] = teacher_attn

        # === Labels: mask prompt tokens ===
        labels = generated_ids.clone()
        for i in range(labels.shape[0]):
            actual_len = inputs["student_prompt_lengths_per_example"][i].item()
            labels[i, :actual_len] = -100
        if self.processing_class.pad_token_id is not None:
            labels[labels == self.processing_class.pad_token_id] = -100
        inputs["labels"] = labels

        # === Compute loss via parent's training_step ===
        loss = super().training_step(model, inputs, num_items_in_batch)
        return loss
