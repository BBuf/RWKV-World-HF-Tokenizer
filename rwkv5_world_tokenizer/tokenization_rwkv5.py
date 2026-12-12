# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tokenization classes for RWKV5."""

import ast
import os
from typing import List, Optional, Tuple

from transformers.tokenization_utils import AddedToken, PreTrainedTokenizer
from transformers.utils import logging


logger = logging.get_logger(__name__)

VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.txt",
}
PRETRAINED_VOCAB_FILES_MAP = {
    "vocab_file": {
        "ArthurZ/rwkv-5-utf": "https://huggingface.co/ArthurZ/rwkv-5-utf/blob/main/vocab.txt",
    },
}


def _token_text(value: bytes) -> str:
    """Keep partial UTF-8 sequences distinct in Transformers' string token API."""
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return repr(value)


class Rwkv5Tokenizer(PreTrainedTokenizer):
    vocab_files_names = VOCAB_FILES_NAMES
    pretrained_vocab_files_map = PRETRAINED_VOCAB_FILES_MAP
    max_model_input_sizes = {"ArthurZ/rwkv-5-utf": 2048}

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, bos_token="<s>", eos_token="<s>", unk_token="<s>", **kwargs):
        with open(vocab_file, encoding="utf-8") as reader:
            self.decoder = {i: ast.literal_eval(line) for i, line in enumerate(reader)}
        self.encoder = {value: i for i, value in self.decoder.items()}
        self._token_bytes = {_token_text(value): value for value in self.encoder}
        if len(self._token_bytes) != len(self.decoder):
            raise ValueError("Expected distinct RWKV byte tokens and display strings")

        # Index only lengths that can match at each leading byte. The vocabulary
        # includes all single bytes and multi-space pieces up to 128 bytes long.
        lengths = {}
        for value, index in self.encoder.items():
            if index != 0:  # The framework owns the reserved <s> token.
                lengths.setdefault(value[0], set()).add(len(value))
        self._lengths = {first: sorted(sizes, reverse=True) for first, sizes in lengths.items()}
        self.add_bos_token = True
        self._added_tokens_decoder = {0: AddedToken(str(bos_token))}
        super().__init__(bos_token=bos_token, eos_token=eos_token, unk_token=unk_token, **kwargs)

    @property
    def vocab_size(self):
        return len(self.encoder)

    def get_vocab(self):
        vocab = {token: self.encoder[value] for token, value in self._token_bytes.items()}
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _tokenize(self, text, split_special_tokens=False):
        # RWKV World greedily matches the original byte stream across spaces.
        data = text.encode("utf-8")
        output = []
        start = 0
        while start < len(data):
            for size in self._lengths.get(data[start], ()):
                end = start + size
                if end > len(data):
                    continue
                piece = data[start:end]
                if piece in self.encoder and self.encoder[piece] != 0:
                    output.append(_token_text(piece))
                    start = end
                    break
            else:
                raise ValueError(f"No RWKV vocabulary entry for byte at offset {start}")
        return output

    def _convert_token_to_id(self, token):
        value = token if isinstance(token, bytes) else self._token_bytes.get(token)
        return self.encoder.get(value, self.unk_token_id)

    def _convert_id_to_token(self, index):
        value = self.decoder.get(index)
        return self.unk_token if value is None else _token_text(value)

    def convert_tokens_to_string(self, tokens):
        # A single Unicode character can span several vocabulary IDs. Decode
        # only after reassembling all bytes, including any added token text.
        def as_bytes(token):
            if isinstance(token, bytes):
                return token
            if token in self._token_bytes:
                return self._token_bytes[token]
            return token.encode("utf-8")

        return b"".join(map(as_bytes, tokens)).decode("utf-8", errors="replace")

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> Tuple[str]:
        index = 0
        if os.path.isdir(save_directory):
            vocab_file = os.path.join(
                save_directory, (filename_prefix + "-" if filename_prefix else "") + VOCAB_FILES_NAMES["vocab_file"]
            )
        else:
            vocab_file = (filename_prefix + "-" if filename_prefix else "") + save_directory
        with open(vocab_file, "w", encoding="utf-8") as writer:
            for token, token_index in sorted(self.encoder.items(), key=lambda kv: kv[1]):
                if index != token_index:
                    logger.warning(
                        f"Saving vocabulary to {vocab_file}: vocabulary indices are not consecutive."
                        " Please check that the vocabulary is not corrupted!"
                    )
                    index = token_index
                writer.write(str(token) + "\n")
                index += 1
        return (vocab_file,)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if self.add_bos_token:
            bos_token_ids = [self.bos_token_id]
        else:
            bos_token_ids = []

        output = bos_token_ids + token_ids_0

        if token_ids_1 is None:
            return output

        return output + bos_token_ids + token_ids_1

    def get_special_tokens_mask(
        self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None, already_has_special_tokens: bool = False
    ) -> List[int]:
        """
        Retrieves sequence ids from a token list that has no special tokens added. This method is called when adding
        special tokens using the tokenizer `prepare_for_model` or `encode_plus` methods.

        Args:
            token_ids_0 (`List[int]`):
                List of IDs.
            token_ids_1 (`List[int]`, *optional*):
                Optional second list of IDs for sequence pairs.
            already_has_special_tokens (`bool`, *optional*, defaults to `False`):
                Whether or not the token list is already formatted with special tokens for the model.

        Returns:
            `List[int]`: A list of integers in the range [0, 1]: 1 for a special token, 0 for a sequence token.
        """
        if already_has_special_tokens:
            return super().get_special_tokens_mask(
                token_ids_0=token_ids_0, token_ids_1=token_ids_1, already_has_special_tokens=True
            )

        if not self.add_bos_token:
            return super().get_special_tokens_mask(
                token_ids_0=token_ids_0, token_ids_1=token_ids_1, already_has_special_tokens=False
            )

        if token_ids_1 is None:
            return [1] + ([0] * len(token_ids_0))
        return [1] + ([0] * len(token_ids_0)) + [1] + ([0] * len(token_ids_1))
