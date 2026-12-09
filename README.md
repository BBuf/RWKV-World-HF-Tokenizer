# RWKV World tokenizer for Hugging Face

This repository adapts the RWKV World vocabulary to the Hugging Face tokenizer interface. It also preserves checkpoint conversion scripts, model wrappers and CPU/GPU inference examples for BlinkDL's RWKV World models.

## Encode a prompt locally

From the repository root, use the checked-in [Python tokenizer and vocabulary](rwkv5_world_tokenizer) with Transformers 4.40.2. This example only loads local tokenizer files.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "./rwkv5_world_tokenizer", trust_remote_code=True, local_files_only=True
)
text = "Hello, RWKV!"
ids = tokenizer.encode(text, add_special_tokens=False)
print(ids)
assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text
```

## From a checkpoint to generation

1. The [RWKV5 conversion script](scripts/convert_rwkv5_world_model_to_hf.sh) downloads a specific 3B checkpoint from [BlinkDL/rwkv-5-world](https://huggingface.co/BlinkDL/rwkv-5-world), runs the [Python converter](scripts/convert_rwkv5_checkpoint_to_hf.py), and copies model and tokenizer files into a sibling output directory. Invoke it from the repository root with `bash scripts/convert_rwkv5_world_model_to_hf.sh`. This step requires PyTorch, Hugging Face Hub, a compatible Transformers version and room for the checkpoint and exported weights.
2. Set the custom model class mappings in the exported `config.json` as shown in the [conversion walkthrough](README_zh.md). The [CPU](run_hf_world_model_on_cpu.py) and [GPU](run_hf_world_model_on_gpu.py) examples show how to load a converted model for generation.
3. For a separate RWKV4 World 169M comparison, inspect the [original checkpoint evaluation](check_lambda/lambda_pt.py), the [Hugging Face evaluation](check_lambda/lambda_hf.py), and the [recorded LAMBADA results](README_zh.md). Both historical runs cover 5,153 examples.

This repository is maintained as a reference archive.
