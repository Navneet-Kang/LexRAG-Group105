"""A small quantized, instruction-tuned text-to-text language model for CPU demos."""
import hashlib
import os
import threading
import urllib.request
from pathlib import Path

import numpy as np

REVISION = "311454e83bc784267fd7eef5940ee854144abbec"
BASE = f"https://huggingface.co/Xenova/flan-t5-small/resolve/{REVISION}/"
FILES = {
    "tokenizer.json": "tokenizer.json",
    "encoder_model_quantized.onnx": "onnx/encoder_model_quantized.onnx",
    "decoder_model_quantized.onnx": "onnx/decoder_model_quantized.onnx",
}
SHA256 = {
    "tokenizer.json": "d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335",
    "encoder_model_quantized.onnx": "968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90",
    "decoder_model_quantized.onnx": "7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216",
}
ROOT = Path(os.getenv("LEXRAG_LLM_DIR", Path(__file__).resolve().parent / "flan_model"))
LOCK = threading.Lock()
MODEL = None

def fetch_model():
    """Download pinned official ONNX conversion; never download during hosted queries."""
    ROOT.mkdir(parents=True, exist_ok=True)
    for filename, remote in FILES.items():
        dest = ROOT / filename
        if dest.exists():
            continue
        temp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(BASE + remote, timeout=90) as response, temp.open("wb") as out:
                while data := response.read(1024 * 1024):
                    out.write(data)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != SHA256[filename]:
                raise RuntimeError(f"Checksum mismatch: {filename}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)

class CompactModel:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        if not all((ROOT / f).is_file() for f in FILES):
            raise RuntimeError("Run python compact_llm.py once to install the free FLAN-T5 model.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.tok.enable_truncation(max_length=416)
        self.encoder = ort.InferenceSession(str(ROOT / "encoder_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(ROOT / "decoder_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    def complete(self, prompt):
        ids = np.array([self.tok.encode(prompt).ids], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = self.encoder.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
        output = [0]
        for _ in range(32):
            logits = self.decoder.run(["logits"], {"input_ids": np.array([output], dtype=np.int64), "encoder_attention_mask": mask, "encoder_hidden_states": hidden})[0]
            token = int(np.argmax(logits[0,-1]))
            if token == 1:
                break
            output.append(token)
        return self.tok.decode(output, skip_special_tokens=True).strip()

def generate(question, sources):
    """Generate one bounded answer from each of up to three passages, quote-verify it."""
    global MODEL
    import re
    def clean(t): return re.sub(r"\s+", " ", t).strip().casefold()
    with LOCK:
        if MODEL is None:
            MODEL = CompactModel()
        for i, s in enumerate(sources[:3], 1):
            prompt = f"Based on the passage, answer the question with a short phrase.\nPassage: {s['text']}\nQuestion: {question}\nAnswer:"
            output = MODEL.complete(prompt)
            # A fluent hallucination, generic refusal, and empty generations are not answers.
            normalized = clean(output).strip('"“”').rstrip(".")
            question_words = set(re.findall(r"\w+", clean(question)))
            answer_words = set(re.findall(r"\w+", normalized))
            if (normalized and answer_words - question_words
                    and normalized not in {"unknown", "not stated", "not enough information", "no", "yes"}
                    and re.search(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)", clean(s["text"]))):
                return f"{output} [S{i}]", "FLAN-T5-small LLM (verified extractive answer)"
    return "The model did not produce a verifiable answer. Inspect the cited source chunks or rephrase the question.", "FLAN-T5 answer rejected"

if __name__ == "__main__":
    fetch_model()
