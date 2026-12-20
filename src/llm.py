"""Local LLM access (Qwen2.5-0.5B-Instruct via transformers, CPU, greedy decoding) with a deterministic stub.

Default = deterministic stub (Hugging Face downloads were blocked on the build machine; the stub keeps every result reproducible).
Set ZOMATO_LLM=qwen to use the local Qwen model instead (falls back to the stub if it cannot be loaded).
"""
import os
from functools import lru_cache

MODEL_NAME = os.environ.get("ZOMATO_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


class LocalLLM:
    def __init__(self, model_name: str = MODEL_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(42)
        self.name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        self.model.eval()
        self._torch = torch

    def chat(self, user: str, system: str | None = None, max_new_tokens: int = 64) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        inputs = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_llm():
    """Returns a LocalLLM, or None when the stub is used (default, or model unavailable)."""
    if os.environ.get("ZOMATO_LLM", "stub").lower() not in ("qwen", "local"):
        return None
    try:
        return LocalLLM()
    except Exception as exc:  # offline, blocked download, too little memory
        print(f"[llm] local model unavailable ({type(exc).__name__}: {exc}); using deterministic stub")
        return None


def backend_name() -> str:
    llm = get_llm()
    return llm.name if llm is not None else "deterministic stub"
