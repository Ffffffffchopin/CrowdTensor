"""CPU regressions for FP16 frozen-base PEFT export and padded labels."""
import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from crowdtensor.backends.hf_peft import HfPeftTrainingAdapter, completion_labels
from crowdtensor.core.contracts import ComputeIsland, ModelSpec
from scripts.run_route_a_05b_complete import audit_weights


def test_sft_prompt_mask_counts_unpadded_tokens():
    ids = torch.tensor([[0, 0, 7, 8, 9], [5, 6, 7, 0, 0], [1, 2, 3, 4, 5]])
    mask = (ids != 0).long()
    labels = completion_labels(ids, mask, [2, 1, 0])
    assert labels.tolist() == [[-100, -100, -100, -100, 9],
                               [-100, 6, 7, -100, -100], [1, 2, 3, 4, 5]]


def test_peft_half_base_preserves_buffers_and_bitwise_export(tmp_path):
    from test_gate4_hf_peft_diloco import _make_fixture

    tokenizer, _, _ = _make_fixture(tmp_path)
    model = tmp_path / "base"
    torch.manual_seed(87)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                                num_attention_heads=2, num_key_value_heads=2,
                                num_hidden_layers=2)).save_pretrained(model)
    spec = ModelSpec(str(model), "", metadata={
        "device": "cpu", "dtype": "fp16", "tokenizer_path": str(tokenizer),
        "lora": {"r": 4, "target_modules": ["q_proj", "v_proj"], "lora_dropout": 0.05}})
    adapter = HfPeftTrainingAdapter()
    run = adapter.prepare(spec, ComputeIsland("test", "cpu", {}))
    with torch.no_grad():
        for name, value in run.model.named_parameters():
            if value.requires_grad:
                value.normal_(std=0.05)
    run.model.eval()
    checkpoint = adapter.write_checkpoint(run, tmp_path / "checkpoint.ctpack")
    directory = tmp_path / "adapter"
    run.model.save_pretrained(directory)
    base = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16)
    loaded = PeftModel.from_pretrained(base, directory).eval()
    assert any("inv_freq" in k and t.dtype == torch.float32 for k, t in run.model.named_buffers())
    audit = audit_weights(checkpoint, directory, loaded)
    assert audit["tensor_count"] == len(run.trainable_names) > 0
    assert audit["weight_max_abs_diff"] == audit["reload_weight_max_abs_diff"] == 0
    assert audit["export_bitwise_equal"] and audit["reload_bitwise_equal"]
    with torch.inference_mode():
        ids = torch.arange(100).unsqueeze(0)
        assert torch.equal(run.model(ids).logits, loaded(ids).logits)
    path = directory / "adapter_model.safetensors"
    weights = load_file(path)
    weights.pop(next(iter(weights)))
    save_file(weights, path)
    with pytest.raises(ValueError, match="keys_mismatch"):
        audit_weights(checkpoint, directory)
