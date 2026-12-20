"""Local Hugging Face chat client for the student model (no API, no cost).

Used by the P6 smoke evaluation and by any offline inference. It implements the
same `ChatModel` protocol as `agent.llm.OpenAICompatClient`:

    client = HFLocalClient("Qwen/Qwen2.5-Coder-1.5B-Instruct",
                           adapter="outputs/sft_lora_r16_20261218-233206")
    resp = client.chat([{"role": "user", "content": "..."}])
    resp.text, resp.usage

Sampling is greedy by default (`temperature=0`), so two runs on the same prompt
give the same answer — useful when comparing checkpoints.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

from .llm import ChatResponse, Usage


class HFLocalClient:
    def __init__(self, model: str, adapter: Optional[str] = None, *,
                 max_new_tokens: int = 1024, temperature: float = 0.0,
                 dtype: str = "fp16", device: str = "cuda") -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.model_name = model
        self.model = model
        self.adapter = adapter
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device
        self.model_id = model if not adapter else f"{model}+{adapter}"
        self._torch = torch

        torch_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.hf = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch_dtype, device_map={"": 0},
            attn_implementation="sdpa", trust_remote_code=True,
        )
        if adapter:
            from peft import PeftModel  # noqa: PLC0415
            self.hf = PeftModel.from_pretrained(self.hf, adapter)
        self.hf.eval()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls = 0

    # ------------------------------------------------------------------
    def _encode(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        templated = self.tokenizer.apply_chat_template(
            list(messages), tokenize=True, add_generation_prompt=True)
        if isinstance(templated, str):
            return self.tokenizer(templated, add_special_tokens=False)["input_ids"]
        if hasattr(templated, "keys"):
            return list(templated["input_ids"])
        return list(templated)

    def chat(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> ChatResponse:
        import torch  # noqa: PLC0415

        prompt_ids = self._encode(messages)
        max_new = int(kwargs.get("max_tokens") or self.max_new_tokens)
        temperature = float(kwargs.get("temperature", self.temperature))
        input_ids = torch.tensor([prompt_ids], device=self.device)
        started = time.perf_counter()
        with torch.no_grad():
            output = self.hf.generate(
                input_ids=input_ids,
                max_new_tokens=max_new,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=0.95 if temperature > 0 else None,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = output[0][input_ids.shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        latency_ms = (time.perf_counter() - started) * 1000.0

        self.calls += 1
        self.total_prompt_tokens += len(prompt_ids)
        self.total_completion_tokens += len(generated)
        usage = Usage(prompt_tokens=len(prompt_ids),
                      completion_tokens=len(generated),
                      total_tokens=len(prompt_ids) + len(generated))
        return ChatResponse(
            text=text,
            reasoning="",
            usage=usage,
            finish_reason="length" if len(generated) >= max_new else "stop",
            model=self.model_id,
            latency_ms=round(latency_ms, 1),
            attempts=1,
            truncated=len(generated) >= max_new,
        )

    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "model": self.model_id,
            "priced": False,
            "cost_estimate": 0.0,
        }

    def close(self) -> None:
        del self.hf
        try:
            self._torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass