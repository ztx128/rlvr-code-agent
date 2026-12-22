"""Single source of truth for the P5/P6 single-turn prompt.

Both the SFT data builder and the (future) student-model inference path must
produce byte-identical prompts, otherwise training and inference drift apart.

    from agent.prompting import single_turn_prompt, single_turn_completion
    prompt = single_turn_prompt(statement, sample_tests)          # training + first attempt
    prompt = single_turn_prompt(statement, sample_tests, feedback) # retry, same prefix

`tests/test_sft.py` asserts that this function reproduces every stored prompt in
`data/processed/sft/sft_single_turn.jsonl` exactly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .graph import format_samples

INSTRUCTION = ("## 要求\n先用一两句话说明思路，再给出完整、可直接运行的 Python 3 代码块"
               "（从 stdin 读入，向 stdout 输出）。")

# The student model was trained only on Python (P5 rejection sampling is
# Python-only), so `lang="cpp"` is an explicit, documented degradation: the
# prompt asks for C++17 but the model's competence there is unmeasured.
INSTRUCTIONS = {
    "python": INSTRUCTION,
    "cpp": ("## 要求\n先用一两句话说明思路，再给出完整、可直接运行的 C++17 代码块"
            "（从 stdin 读入，向 stdout 输出）。"),
}


def single_turn_prompt(statement: str, samples: Sequence[Dict[str, str]],
                       feedback: Optional[str] = None, lang: str = "python") -> str:
    """The one prompt the student model ever sees (plus optional retry feedback).

    `lang="python"` is byte-identical to the prompt the SFT data was built with
    (tests/test_sft.py pins this); other values switch the requested language.
    """
    instruction = INSTRUCTIONS.get(lang, INSTRUCTION)
    text = f"{statement}\n\n## 样例\n{format_samples(list(samples))}\n\n{instruction}"
    if feedback:
        text += f"\n\n## 上一轮失败信息\n{feedback}"
    return text


def single_turn_completion(plan: str, code: str) -> str:
    """思路 + fenced code, exactly the shape stored in the SFT file."""
    return f"思路：{(plan or '').strip()}\n\n```python\n{(code or '').rstrip()}\n```"


def split_completion(completion: str) -> Dict[str, str]:
    """Recover (思路, code) from a model answer, for scoring or inspection."""
    text = completion or ""
    plan, _, rest = text.partition("```python")
    code = rest.split("```", 1)[0] if rest else ""
    return {"plan": plan.replace("思路：", "", 1).strip(), "code": code.strip()}