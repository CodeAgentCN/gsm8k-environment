import re
from typing import Optional

import verifiers as vf
from datasets import Dataset, load_dataset
from verifiers.parsers.parser import Parser
from verifiers.types import Messages


class GSM8KParser(Parser):
    """Parser for GSM8K math problems - extracts final answer."""
    
    _ANSWER_PATTERN = re.compile(r"#### ([\-\d,]+)")
    _FINAL_PATTERN = re.compile(r"answer is ([\d,]+(?:\.\d+)?)", re.IGNORECASE)
    _BRACKET_PATTERN = re.compile(r"\[([\d,]+)\]")
    
    def parse(self, text: str) -> Optional[str]:
        if not text:
            return None
        text = text.strip()
        if m := self._ANSWER_PATTERN.search(text):
            return m.group(1).replace(",", "")
        if m := self._FINAL_PATTERN.search(text):
            return m.group(1).replace(",", "")
        if m := self._BRACKET_PATTERN.search(text):
            return m.group(1).replace(",", "")
        numbers = re.findall(r"([\d,]+(?:\.\d+)?)", text)
        if numbers:
            return numbers[-1].replace(",", "")
        return None

    def parse_answer(self, completion: Messages) -> Optional[str]:
        content = completion[-1]["content"] if isinstance(completion, list) else completion
        return self.parse(content)


def load_environment(split: str = "test", **kwargs) -> vf.Environment:
    valid_splits = ["train", "test"]
    if split not in valid_splits:
        raise ValueError(f"Invalid split '{split}'. Must be one of {valid_splits}")
    
    def generator():
        raw = load_dataset("gsm8k", "main", split=split)
        for ex in raw:
            answer = ex["answer"]
            final_answer = None
            if m := re.search(r"#### ([\d,]+)", answer):
                final_answer = m.group(1).replace(",", "")
            yield {
                "messages": [{"role": "user", "content": f"Solve step by step: {ex['question']}\n\nFormat answer as \\boxed{{answer}}."}],
                "ground_truth": final_answer,
                "metadata": {"source": "gsm8k", "split": split}
            }
    
    return vf.SingleTurnEnv(
        dataset=Dataset.from_generator(generator),
        parser=GSM8KParser(),
    )
