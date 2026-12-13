"""Bounded, CPU-only MiniLM inference with the same 384-dimensional output."""
from pathlib import Path
from threading import Lock
import numpy as np


class MiniLM:
    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        root = Path(folder)
        self.lock = Lock()
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = options.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(root / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts, **kwargs):
        rows = []
        with self.lock:
            for start in range(0, len(texts), 4):
                batch = self.tokenizer.encode_batch(list(texts[start:start + 4]))
                feed = {name: np.asarray([getattr(t, attr) for t in batch], dtype=np.int64)
                        for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                           ("token_type_ids", "type_ids"))}
                hidden = self.session.run(None, feed)[0]
                mask = feed["attention_mask"][..., None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
                rows.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12))
        return np.concatenate(rows) if rows else np.empty((0, 384), dtype=np.float32)

