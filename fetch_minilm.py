from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import shutil

url = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/"
root = Path("/opt/minilm")
root.mkdir(parents=True, exist_ok=True)
for name, target, digest in [
    ("onnx/model_quantized.onnx", "model.onnx", "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"),
    ("tokenizer.json", "tokenizer.json", "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
]:
    path = root / target
    with urlopen(url + name, timeout=120) as response, path.open("wb") as output:
        shutil.copyfileobj(response, output)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected model artifact " + name)

