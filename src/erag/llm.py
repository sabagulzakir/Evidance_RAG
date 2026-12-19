"""LLM wrapper: one model, greedy decoding, used by every system."""
import re

import torch


class LLM:
    def __init__(self, cfg, device=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(cfg.llm_name)
        kwargs = {}
        if cfg.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = {"": 0}      # whole model on the GPU, never split to CPU
        else:
            kwargs["dtype"] = torch.float32       # CPU smoke tests only
        self.model = AutoModelForCausalLM.from_pretrained(cfg.llm_name, **kwargs)
        if not cfg.load_in_4bit and device:
            self.model.to(device)
        self.model.eval()
        self.yes_id = self._single_token("Yes")
        self.no_id = self._single_token("No")

    def _single_token(self, word):
        ids = self.tok.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{word!r} is not a single token: {ids}")
        return ids[0]

    def _inputs(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt").to(self.model.device)

    @torch.inference_mode()
    def generate(self, system, user, max_new_tokens):
        enc = self._inputs(system, user)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  pad_token_id=self.tok.eos_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip(), int(enc["input_ids"].shape[1])

    @torch.inference_mode()
    def p_yes(self, system, user):
        """P(Yes) renormalised over {Yes, No} for the first answer token."""
        enc = self._inputs(system, user)
        logits = self.model(**enc).logits[0, -1].float()
        two = torch.stack([logits[self.yes_id], logits[self.no_id]])
        return float(torch.softmax(two, dim=0)[0])


# Tried in order. Fixed before any real run (found in the CPU smoke test, where the model
# sometimes wrote "A. <option text>" instead of "Answer: A").
ANSWER_PATTERNS = [
    re.compile(r"Answer\s*[:\-]\s*\(?\**\s*([A-D])\b", re.IGNORECASE),
    re.compile(r"^\s*\**\(?([A-D])[\.\):]", re.MULTILINE),
    re.compile(r"answer is\s*:?\s*\(?\**\s*([A-D])\b", re.IGNORECASE),
]
CITE_RE = re.compile(r"\[(\d+)\]")


def parse_answer(text, valid_letters):
    for pat in ANSWER_PATTERNS:
        m = pat.search(text)
        if m and m.group(1).upper() in valid_letters:
            return m.group(1).upper()
    return None  # unparseable -> counted as a wrong answer, reported separately


def parse_citations(text):
    line = next((l for l in text.splitlines() if l.lower().startswith("citations")), "")
    return sorted({int(x) for x in CITE_RE.findall(line)})
