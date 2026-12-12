"""Compare the local Transformers adapter against the original Python byte trie."""
import random
import tempfile
import unittest
from pathlib import Path

from transformers import AutoTokenizer

from rwkv_tokenizer import TRIE_TOKENIZER


ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "rwkv5_world_tokenizer"


def load(directory):
    return AutoTokenizer.from_pretrained(
        str(directory), trust_remote_code=True, local_files_only=True
    )


class WorldParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = load(WORLD)
        cls.reference = TRIE_TOKENIZER(ROOT / "rwkv_vocab_v20230424.txt")

    def test_every_vocabulary_id(self):
        adapter, reference = self.adapter, self.reference
        self.assertEqual(len(reference.idx2token), 65529)
        self.assertEqual(adapter.vocab_size, 65530)
        self.assertEqual(len(adapter), adapter.vocab_size)
        self.assertEqual(set(adapter.get_vocab().values()), set(range(adapter.vocab_size)))
        ids = list(range(1, adapter.vocab_size))
        pieces = adapter.convert_ids_to_tokens(ids)
        self.assertEqual(adapter.convert_tokens_to_ids(pieces), ids)
        for index in ids:
            self.assertEqual(adapter.decoder[index], reference.idx2token[index])

    def test_complete_utf8_pieces(self):
        # The remaining 486 entries may need neighboring bytes to form UTF-8.
        count = 0
        for index, data in self.reference.idx2token.items():
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.assertEqual(self.adapter.encode(text, add_special_tokens=False), [index])
            count += 1
        self.assertEqual(count, 65043)

    def test_batched_byte_parity(self):
        samples = [
            "", "Hello, RWKV!", " a ", "a  b", " " * 129, "\t\r\n", "foo\n\n",
            "你好，世界！", "a🙂b", "🦊", "漢字𠮷", "e\u0301", "\x00", "a\ufffdb",
            r"b'\x80'", "print('hi')\n    return 1\n", " ! ? .",
        ]
        rng = random.Random(42)
        alphabet = "ab\t\r\n \x00中語🦊🙂𠮷\u0301é"
        samples.extend("".join(rng.choices(alphabet, k=k)) for k in range(1, 129))
        encoded = self.adapter(samples, add_special_tokens=False)
        self.assertEqual(encoded["input_ids"], [self.reference.encode(s) for s in samples])
        self.assertEqual(
            self.adapter.batch_decode(encoded["input_ids"], clean_up_tokenization_spaces=False),
            samples,
        )

    def test_bos_and_literal_marker(self):
        ids = self.reference.encode(" a ")
        self.assertEqual(self.adapter.encode(" a "), [0] + ids)
        self.assertEqual(self.adapter.encode("<s>", add_special_tokens=False), [0])
        self.assertEqual(
            self.adapter.encode("<s>", split_special_tokens=True, add_special_tokens=False),
            self.reference.encode("<s>"),
        )
        self.assertEqual(
            self.adapter.decode([0] + ids, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False), " a "
        )

    def test_new_token_and_local_reload(self):
        adapter = load(WORLD)
        marker = "<probe>"
        self.assertEqual(adapter.add_tokens([marker]), 1)
        with tempfile.TemporaryDirectory() as directory:
            adapter.save_pretrained(directory)
            reloaded = load(directory)
            self.assertEqual(reloaded.convert_tokens_to_ids(marker), 65530)
            self.assertEqual(reloaded.convert_ids_to_tokens(65044), "Authentication")
            self.assertEqual(reloaded.encode(" a🙂\n", add_special_tokens=False),
                             self.reference.encode(" a🙂\n"))
            self.assertEqual((Path(directory) / "vocab.txt").read_bytes(),
                             (WORLD / "vocab.txt").read_bytes())


if __name__ == "__main__":
    unittest.main()
