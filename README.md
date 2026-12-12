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

## Check the byte-level behavior offline

The example above prints `[33155, 45, 4171, 1184, 34]`. To compare with the
[original Python trie](rwkv_tokenizer.py), disable automatic BOS insertion and
decode without punctuation cleanup. The [World vocabulary](rwkv_vocab_v20230424.txt)
matches the local adapter at IDs 1 through 65,529. The adapter also reserves ID 0
for `<s>`. To encode the literal three characters `<s>` as ordinary text, pass
both `split_special_tokens=True` and `add_special_tokens=False`.

| Input as a Python literal | IDs without BOS | Why it matters |
| --- | --- | --- |
| `" a "` | `[332, 33]` | The first space belongs to the same token as the letter. |
| `"a  b"` | `[98, 267, 99]` | Two adjacent spaces form a single piece. |
| `"foo\n\n"` | `[7578, 261]` | The final two newlines survive encoding. |
| `"a🙂b"` | `[98, 3319, 2417, 99]` | The emoji crosses a token boundary. |

The tokenizer greedily matches the original UTF-8 bytes. Of the 65,529 ordinary
entries, 486 cannot be decoded as UTF-8 on their own. The token display API
keeps these fragments distinct using byte literal strings. Decode the full ID
sequence together so adjacent fragments can reconstruct a character.

In a Python 3.11 environment, install the dependencies once. The tests run with
the Hub offline and use no model weights or GPU.

```sh
python -m pip install 'transformers==4.40.2' 'numpy<2'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m unittest discover -s tests -v
```

The [tests](tests/test_world_tokenizer.py) compare the two vocabularies,
check every ID round trip, encode each complete UTF-8 piece, and exercise
batch inputs, special tokens and a local save/reload with one new token.
These checks apply to the files in this checkout. Existing converted models
that contain their own copy of `tokenization_rwkv5.py` retain that copy.

## From a checkpoint to generation

1. The [RWKV5 conversion script](scripts/convert_rwkv5_world_model_to_hf.sh) downloads a specific 3B checkpoint from [BlinkDL/rwkv-5-world](https://huggingface.co/BlinkDL/rwkv-5-world), runs the [Python converter](scripts/convert_rwkv5_checkpoint_to_hf.py), and copies model and tokenizer files into a sibling output directory. Invoke it from the repository root with `bash scripts/convert_rwkv5_world_model_to_hf.sh`. This step requires PyTorch, Hugging Face Hub, a compatible Transformers version and room for the checkpoint and exported weights.
2. Set the custom model class mappings in the exported `config.json` as shown in the [conversion walkthrough](README_zh.md). The [CPU](run_hf_world_model_on_cpu.py) and [GPU](run_hf_world_model_on_gpu.py) examples show how to load a converted model for generation.
3. For a separate RWKV4 World 169M comparison, inspect the [original checkpoint evaluation](check_lambda/lambda_pt.py), the [Hugging Face evaluation](check_lambda/lambda_hf.py), and the [recorded LAMBADA results](README_zh.md). Both historical runs cover 5,153 examples.

This repository is maintained as a reference archive.
