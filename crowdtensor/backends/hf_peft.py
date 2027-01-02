"""Generic Transformers + PEFT LoRA adapter.

Model structure stays entirely inside upstream Transformers/PEFT. CrowdTensor
only snapshots trainable named tensors and exchanges their pseudo-gradients.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

from ..adapters.training import PreparedRun
from ..aggregation.ctpack import CTPackReader, CTPackWriter
from ..core.contracts import ArtifactRef, ComputeIsland, DeltaArtifact, ModelSpec, WorkUnit
from .text_data import read_text_records, validate_dataset_digest


def completion_labels(input_ids, attention_mask, prompt_lengths):
    """Count prompt tokens from the first *unmasked* token, on either pad side."""
    lengths = torch.as_tensor(prompt_lengths, device=input_ids.device)[:, None]
    positions = attention_mask.long().cumsum(dim=1)
    return input_ids.masked_fill((attention_mask == 0) | (positions <= lengths), -100)


class HfPeftPreparedRun(PreparedRun):
    def __init__(self, model, tokenizer, optimizer, trainable_names, metadata):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.trainable_names = tuple(trainable_names)
        self.metadata = metadata
        self.base = {}


class HfPeftTrainingAdapter:
    def prepare(self, model_spec: ModelSpec, island: ComputeIsland) -> HfPeftPreparedRun:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._disable_stale_torchao_dispatcher()

        metadata = dict(model_spec.metadata)
        device = self.resolve_device(metadata, island)
        dtype = self.resolve_dtype(metadata, device)
        seed = metadata.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
        dataset_path = metadata.get("dataset_path")
        if dataset_path:
            metadata["dataset_sha256"] = validate_dataset_digest(
                dataset_path, metadata.get("dataset_sha256"))
        quantization = metadata.get("quantization", "none")
        if quantization == "nf4":
            if device.type != "cuda":
                quantization = "none"
            else:
                try:
                    import bitsandbytes  # noqa: F401
                except ImportError as exc:
                    raise ValueError("nf4_requires_bitsandbytes") from exc
        load_kwargs = {"revision": model_spec.revision} if model_spec.revision else {}
        if quantization == "nf4":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        if quantization != "nf4":
            load_kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_spec.model_id, **load_kwargs)
        # The loader sets the weight dtype but keeps precision-sensitive
        # buffers (e.g. RoPE frequencies) in FP32. Do not recast them.
        model = model.to(device)
        tokenizer_path = metadata.get("tokenizer_path", model_spec.model_id)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, revision=model_spec.revision or None)
        # Decoder-only causal LM evaluation must left-pad batched prompts.  A
        # tokenizer loaded here is independent of the dataset materializer's
        # tokenizer, so set this at the adapter boundary rather than relying on
        # callers to mutate a separate instance.
        tokenizer.padding_side = str(metadata.get("padding_side", "left"))
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        mode = metadata.get("trainable_mode", "lora")
        if mode == "lora":
            lora = dict(metadata.get("lora", {}))
            targets = lora.pop("target_modules", None)
            if not targets:
                raise ValueError("lora_target_modules_required")
            model = get_peft_model(model, LoraConfig(r=int(lora.pop("r", 8)),
                                                     lora_alpha=int(lora.pop("lora_alpha", 16)),
                                                     lora_dropout=float(lora.pop("lora_dropout", 0.0)),
                                                     target_modules=targets, task_type="CAUSAL_LM",
                                                     **lora))
        elif mode != "full":
            raise ValueError(f"unknown_trainable_mode:{mode}")
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("no_trainable_parameters")
        # Keep trainable parameters and their optimizer state in FP32 even when
        # the frozen base model uses FP16. This avoids small-gradient underflow.
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.dtype != torch.float32:
                parameter.data = parameter.data.float()
        if bool(metadata.get("gradient_checkpointing", False)):
            if not hasattr(model, "gradient_checkpointing_enable"):
                raise ValueError("gradient_checkpointing_unsupported")
            model.gradient_checkpointing_enable()
            if hasattr(model, "config"):
                model.config.use_cache = False
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=float(metadata.get("inner_lr", metadata.get("learning_rate", 1e-4))))
        run = HfPeftPreparedRun(model, tokenizer, optimizer, trainable, metadata)
        run.device = device
        run.base = self._snapshot(run)
        return run

    @staticmethod
    def _disable_stale_torchao_dispatcher() -> None:
        """Keep ordinary LoRA independent of an incompatible optional torchao.

        Managed accelerator images may expose an old torchao distribution.
        Recent PEFT probes it from the LoRA dispatcher even for unquantized
        models and raises before the standard dispatcher can handle a layer.
        This only disables that optional dispatcher; NF4 users still need a
        compatible torchao/bitsandbytes environment explicitly.
        """
        try:
            import peft.import_utils as import_utils
            import peft.tuners.lora.model as lora_model
            import peft.tuners.lora.torchao as torchao_dispatch

            def disabled(*args, **kwargs):
                return None

            import_utils.is_torchao_available = lambda: False
            torchao_dispatch.is_torchao_available = lambda: False
            torchao_dispatch.dispatch_torchao = disabled
            lora_model.dispatch_torchao = disabled
        except Exception:
            # The optional module is absent on normal environments.
            return

    @staticmethod
    def resolve_device(metadata: dict, island: ComputeIsland) -> torch.device:
        requested = str(metadata.get("device", "auto")).lower()
        if requested not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"unknown_device:{requested}")
        available = torch.cuda.is_available()
        if requested == "cuda" or (requested == "auto" and island.runtime == "cuda"):
            if not available:
                raise ValueError("cuda_runtime_unavailable")
            return torch.device("cuda")
        if requested == "auto" and available and island.runtime == "cuda":
            return torch.device("cuda")
        return torch.device("cpu")

    @staticmethod
    def resolve_dtype(metadata: dict, device: torch.device) -> torch.dtype:
        name = str(metadata.get("dtype", "fp32")).lower()
        values = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        if name not in values:
            raise ValueError(f"unknown_dtype:{name}")
        if name == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("bf16_unsupported_on_cuda_device")
        return values[name]

    @staticmethod
    def _snapshot(run: HfPeftPreparedRun):
        named = dict(run.model.named_parameters())
        return {name: named[name].detach().cpu().clone() for name in run.trainable_names}

    def sync_checkpoint(self, run: HfPeftPreparedRun, checkpoint_path: Path, *, reset_inner_optimizer=False) -> None:
        reader = CTPackReader(checkpoint_path)
        named = dict(run.model.named_parameters())
        missing = set(run.trainable_names) - set(reader.list_keys())
        if missing:
            raise ValueError(f"checkpoint_missing_trainable_tensors:{sorted(missing)[:3]}")
        with torch.no_grad():
            for name in run.trainable_names:
                named[name].copy_(torch.from_numpy(reader.read_tensor(name)).to(named[name].device))
        if reset_inner_optimizer:
            run.optimizer.state.clear()
        run.base = self._snapshot(run)

    @staticmethod
    def write_checkpoint(run: HfPeftPreparedRun, path: Path, codec="raw_fp32"):
        writer = CTPackWriter(path)
        named = dict(run.model.named_parameters())
        for name in run.trainable_names:
            writer.add(name, named[name].detach().cpu().numpy(), codec)
        writer.close()
        return path

    def run_local_steps(self, run: HfPeftPreparedRun, work: WorkUnit, output_dir: Path, *, codec="int8_blockwise") -> DeltaArtifact:
        dataset_path = run.metadata.get("dataset_path")
        if not dataset_path:
            raise ValueError("dataset_path_required")
        records = read_text_records(dataset_path, work.data_slice.start, work.data_slice.end)
        texts = [str(record["text"]) for record in records]
        max_length = int(run.metadata.get("max_seq_len", run.metadata.get("max_length", 128)))
        encoded = run.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        prompt_lengths = [
            len(run.tokenizer(record["prompt"], add_special_tokens=False)["input_ids"])
            if record.get("prompt") else 0 for record in records
        ]
        labels = completion_labels(input_ids, attention_mask, prompt_lengths)
        if not (labels[:, 1:] != -100).any(dim=1).all():
            raise ValueError("empty_or_truncated_completion")
        batch_size = max(1, int(run.metadata.get("batch_size", len(texts))))
        grad_accum_steps = max(1, int(run.metadata.get("grad_accum_steps", 1)))
        batches = [(input_ids[index:index + batch_size].to(run.device),
                    attention_mask[index:index + batch_size].to(run.device),
                    labels[index:index + batch_size].to(run.device))
                   for index in range(0, len(texts), batch_size)]
        required_batches = work.inner_steps * grad_accum_steps
        if len(batches) < required_batches:
            raise ValueError(
                f"data_slice_too_small_for_inner_steps:need={required_batches * batch_size},"
                f"have={len(texts)}")
        first = last = None
        grad_norm = 0.0
        for step in range(work.inner_steps):
            run.optimizer.zero_grad(set_to_none=True)
            losses = []
            start_batch = step * grad_accum_steps
            for batch_index in range(start_batch, start_batch + grad_accum_steps):
                batch_ids, batch_mask, batch_labels = batches[batch_index]
                output = run.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels)
                loss = output.loss / grad_accum_steps
                losses.append(float(output.loss.detach()))
                loss.backward()
            grad_norm = float(clip_grad_norm_(run.model.parameters(), float(run.metadata.get("max_grad_norm", 1e9))))
            run.optimizer.step()
            mean_loss = sum(losses) / len(losses)
            first = mean_loss if first is None else first
            last = mean_loss
        named = dict(run.model.named_parameters())
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{work.work_id}.ctpack"
        writer = CTPackWriter(path)
        for name in run.trainable_names:
            writer.add(name, (run.base[name] - named[name].detach().cpu()).numpy(), codec)
        writer.close()
        data = path.read_bytes()
        run.base = self._snapshot(run)
        nonpad = int(attention_mask.sum().item())
        ref = ArtifactRef(path.stem, str(path), len(data), hashlib.sha256(data).hexdigest(), codec, 0, 1)
        return DeltaArtifact(ref, work.base_step, work.base_step + work.inner_steps,
                             nonpad, len(texts),
                             float(first), float(last), grad_norm, bool(torch.isfinite(torch.tensor(last))))


def export_peft_adapter(model_spec: ModelSpec, checkpoint_path: Path, output_dir: Path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = HfPeftTrainingAdapter()
    run = adapter.prepare(model_spec, ComputeIsland("export", "cpu", {}))
    adapter.sync_checkpoint(run, checkpoint_path)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    run.model.save_pretrained(output_dir)
    run.tokenizer.save_pretrained(output_dir)
    return output_dir
