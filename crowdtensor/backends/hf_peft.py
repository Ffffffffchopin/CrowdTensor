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
from .text_data import read_text_slice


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

        metadata = dict(model_spec.metadata)
        if island.runtime != "cpu" and not torch.cuda.is_available():
            raise ValueError("cuda_runtime_unavailable")
        device = torch.device("cuda" if island.runtime == "cuda" and torch.cuda.is_available() else "cpu")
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
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                                      bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(model_spec.model_id, **load_kwargs).to(device)
        tokenizer_path = metadata.get("tokenizer_path", model_spec.model_id)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, revision=model_spec.revision or None)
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
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=float(metadata.get("learning_rate", 1e-4)))
        run = HfPeftPreparedRun(model, tokenizer, optimizer, trainable, metadata)
        run.device = device
        run.base = self._snapshot(run)
        return run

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
        texts = read_text_slice(dataset_path, work.data_slice.start, work.data_slice.end)
        max_length = int(run.metadata.get("max_length", 128))
        encoded = run.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        input_ids = encoded["input_ids"].to(run.device)
        attention_mask = encoded["attention_mask"].to(run.device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        first = last = None
        grad_norm = 0.0
        for _ in range(work.inner_steps):
            run.optimizer.zero_grad(set_to_none=True)
            output = run.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = output.loss
            first = float(loss.detach()) if first is None else first
            loss.backward()
            grad_norm = float(clip_grad_norm_(run.model.parameters(), float(run.metadata.get("max_grad_norm", 1e9))))
            run.optimizer.step()
            last = float(loss.detach())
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
                             nonpad * work.inner_steps, len(texts) * work.inner_steps,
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
