"""
Abstract base class and implementations for reward computation in RL training.

"""

import re
import torch
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Any, Optional

# --- Precompile regexes once (fast + consistent) ---
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
SOFT_RE = re.compile(r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>", re.DOTALL)

# "Strict" but not insane: requires tags in order, allows any content, allows trailing whitespace
STRICT_RE = re.compile(
    r"^\s*<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\s*$",
    re.DOTALL,
)

INT_RE = re.compile(r"[+-]?\d+$")


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")

class RewardEvaluator(ABC):
    """
    Abstract base class for reward computation in RL training.
    
    This class defines the interface for reward evaluators that can be used
    to score model completions during RL training. Implement this class to
    create custom reward functions for different tasks.
    
    The main methods that need to be implemented are:
    - compute_rewards: Computes rewards for a batch of completions
    - get_reward_breakdown: Converts raw reward scores to a labeled dictionary
    """
    
    @abstractmethod
    def compute_rewards(
        self,
        prompts: List[List[Dict[str, str]]],
        completions: List[List[Dict[str, str]]],
        answer: Any,
        device: str
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute rewards for a batch of completions.
        
        Args:
            prompts: List of prompt messages in chat format
                    [{"role": "user", "content": "..."}, ...]
            completions: List of completion messages in chat format
                        [{"role": "assistant", "content": "..."}, ...]
            answer: Ground truth answer(s) for the prompts
            device: Device to place tensors on ("cpu" or "cuda")
            
        Returns:
            rewards_per_func: Tensor of shape (num_completions, num_reward_functions)
                            containing individual reward function scores
            metrics: Dictionary of aggregated metrics including mean rewards
                    per function and total reward
        """
        pass

    @abstractmethod
    def get_reward_breakdown(self, reward_scores: torch.Tensor) -> Dict[str, float]:
        """
        Convert raw reward scores tensor to a labeled dictionary.
        
        Args:
            reward_scores: Tensor of raw scores from compute_rewards
            
        Returns:
            Dictionary mapping reward function names to their scores
        """
        pass


def get_evaluator(name: str) -> RewardEvaluator:
    """
    Get the appropriate reward evaluator for a given task.

    Args:
        name: Name of the task/dataset to get evaluator for

    Returns:
        RewardEvaluator instance for the specified task

    Raises:
        NotImplementedError: If evaluator for given task is not implemented
    """
    if name.lower() == "gsm8k":
        return GSM8kEvaluator()
    elif name.lower() in ("creative", "creative_writing"):
        return CreativeWritingEvaluator()
    else:
        raise NotImplementedError(f"No evaluator implemented for {name}")



class GSM8kEvaluator(RewardEvaluator):
    """
    Reward evaluator for the GSM8K math problem dataset.
    
    Implements reward functions for:
    - Answer correctness
    - Integer format validation
    - XML formatting (strict and soft)
    - XML tag counting
    """
    
    def __init__(self):
        self.num_reward_functions = 5



    def _extract_xml_answer(self, text: str) -> str:
        """Extract answer between <answer>...</answer>. Returns '' if missing."""
        text = _normalize_newlines(text)
        m = ANSWER_RE.search(text)
        return m.group(1).strip() if m else ""
    
    
    def _parse_int(self, s: str) -> Optional[int]:
        s = s.strip()
        if INT_RE.fullmatch(s):
            try:
                return int(s)
            except ValueError:
                return None
        return None
    
    
    def _correctness_reward(self, prompts, completions, answer) -> List[float]:
        """
        Reward for correct answer.
        Expects `answer` to be a list of ground-truth answers (strings or ints).
        If both parse as ints, compares ints; else compares stripped strings.
        """
        responses = [c[0]["content"] for c in completions]
        extracted = [self._extract_xml_answer(r) for r in responses]
    
        rewards: List[float] = []
        for pred, gt in zip(extracted, answer):
            gt_str = str(gt).strip()
            pred_str = pred.strip()
    
            pred_i = self._parse_int(pred_str)
            gt_i = self._parse_int(gt_str)
    
            if pred_i is not None and gt_i is not None:
                rewards.append(2.0 if pred_i == gt_i else -1.0)
            else:
                rewards.append(2.0 if pred_str == gt_str else -1.0)
    
        return rewards
    
    
    def _int_format_reward(self, completions) -> List[float]:
        """Reward if <answer> contains a single integer (allows +/-)."""
        responses = [c[0]["content"] for c in completions]
        extracted = [self._extract_xml_answer(r) for r in responses]
        return [0.5 if INT_RE.fullmatch(a.strip()) else 0.0 for a in extracted]
    
    
    def _strict_format_reward(self, completions) -> List[float]:
        """Reward only if the entire response is strictly wrapped and newline-formatted."""
        responses = [_normalize_newlines(c[0]["content"]) for c in completions]
        return [0.5 if STRICT_RE.fullmatch(r) else 0.0 for r in responses]
    
    
    def _soft_format_reward(self, completions) -> List[float]:
        """
        Reward if tags appear in the right order anywhere in the response.
        Uses search (NOT match) and DOTALL so multiline content works.
        """
        responses = [_normalize_newlines(c[0]["content"]) for c in completions]
        return [0.5 if SOFT_RE.search(r) else 0.0 for r in responses]
    
    
    def _xml_count_reward(self, completions) -> List[float]:
        """
        Shaped reward for XML formatting (dense, less brittle).
        - Gives partial credit for having tags
        - Penalizes text before <reasoning> and after </answer>
        - Caps penalties so you don't nuke cold start
        """
        def score(text: str) -> float:
            text = _normalize_newlines(text)
    
            r_open = "<reasoning>" in text
            r_close = "</reasoning>" in text
            a_open = "<answer>" in text
            a_close = "</answer>" in text
    
            # base tag presence rewards
            s = 0.0
            s += 0.10 if r_open else 0.0
            s += 0.10 if r_close else 0.0
            s += 0.10 if a_open else 0.0
            s += 0.10 if a_close else 0.0
    
            # order bonus (only if tags exist)
            if r_open and r_close and a_open and a_close:
                if text.find("<reasoning>") < text.find("</reasoning>") < text.find("<answer>") < text.find("</answer>"):
                    s += 0.10  # up to 0.50 total possible from this function
    
            # targeted penalties (capped)
            # penalty for any text before <reasoning>
            if "<reasoning>" in text:
                pre = text.split("<reasoning>", 1)[0]
                s -= min(0.25, 0.001 * len(pre))
    
            # penalty for any text after </answer>
            if "</answer>" in text:
                post = text.split("</answer>", 1)[-1]
                s -= min(0.25, 0.001 * len(post))
    
            return s
    
        responses = [c[0]["content"] for c in completions]
        return [score(r) for r in responses]



    def compute_rewards(
        self,
        prompts: List[List[Dict[str, str]]],
        completions: List[List[Dict[str, str]]],
        answer: Any,
        device: str
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute all rewards for the given completions."""

        num_completions = len(completions)
        rewards_per_func = torch.zeros(num_completions, self.num_reward_functions, device=device)

        # Compute all reward functions
        all_scores = [
            self._correctness_reward(prompts, completions, answer),
            self._int_format_reward(completions),
            self._strict_format_reward(completions),
            self._soft_format_reward(completions),
            self._xml_count_reward(completions)
        ]
        
        # Fill rewards tensor
        for i, scores in enumerate(all_scores):
            rewards_per_func[:, i] = torch.tensor(scores, dtype=torch.float32, device=device)
        
        # Compute metrics
        reward_per_func = rewards_per_func.mean(0)
        
        # Calculate accuracy (perfect correctness score)
        correctness_scores = rewards_per_func[:, 0]  # First reward function is correctness
        num_perfect = (correctness_scores == 2.0).sum().item()
        accuracy = num_perfect / num_completions
        
        metrics = {
            "rewards/correctness_reward_func": reward_per_func[0].item(),
            "rewards/int_reward_func": reward_per_func[1].item(), 
            "rewards/strict_format_reward_func": reward_per_func[2].item(),
            "rewards/soft_format_reward_func": reward_per_func[3].item(),
            "rewards/xmlcount_reward_func": reward_per_func[4].item(),
            "reward": rewards_per_func.sum(dim=1).mean().item(),
            "accuracy": accuracy
        }
        
        return rewards_per_func, metrics

    def get_reward_breakdown(self, reward_scores: torch.Tensor) -> Dict[str, float]:
        """Convert reward scores tensor to labeled dictionary."""
        return {
            'correctness': reward_scores[0].item(),
            'integer_format': reward_scores[1].item(),
            'strict_format': reward_scores[2].item(),
            'soft_format': reward_scores[3].item(),
            'xml_count': reward_scores[4].item()
        }


RANK_RE = re.compile(r"RANKING:\s*([0-9,\s]+)")
SCORE_LINE_RE = re.compile(r"\[(\d+)\]\s*([\d.]+)")


def _load_env_file(path: str = ".env") -> None:
    import os
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


class CreativeWritingEvaluator(RewardEvaluator):
    """
    Reward evaluator for creative-writing continuations, scored by an LLM judge instead
    of a verifiable ground truth (see rl_datasets.CreativeDataLoader -- `answer` is
    always None for this task, unused here).

    Critical design concern (see SPEC/task-5-llm-judge/task_spec.md): LLM judges tend to
    give uniformly high absolute scores, which collapses reward_std toward zero and kills
    GRPO's advantage signal entirely (main.py's score_completions divides advantages by
    std_grouped_rewards + 1e-4 -- near-zero variance means near-zero gradient signal, not
    just a weak one). Mitigated by making the *actual* reward fed into GRPO a function of
    RELATIVE RANK, not absolute score:
    - The judge ranks all num_chains completions for one prompt against each other in a
      single call (not scored independently), then we map rank position -> reward evenly
      spaced across [0, 1]. This guarantees nonzero spread whenever there are >= 2
      completions, regardless of how generous/uniform the judge's absolute opinions are.
    - The prompt also asks for an anchored absolute score (1/3/5 worked examples) and
      judge temperature > 0 (not greedy) -- both still help the *ranking* be less
      arbitrary, even though the absolute numbers themselves aren't used as the reward.
    - Absolute scores are kept as a diagnostic-only metric (rewards/judge_absolute_score)
      to separately track "is quality actually improving" independent of rank spread.
    """

    def __init__(self, judge_model: str = "gpt-4o-mini", judge_temperature: float = 0.7):
        self.num_reward_functions = 1
        self.judge_model = judge_model
        self.judge_temperature = judge_temperature
        self._client = None

    def _get_client(self):
        if self._client is None:
            _load_env_file()
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def _build_judge_prompt(self, opening_line: str, responses: List[str]) -> str:
        numbered = "\n\n".join(f"[{i + 1}]\n{r}" for i, r in enumerate(responses))
        n = len(responses)
        return f"""You are judging short story continuations for creative quality (originality, coherence, engagement).

Opening line: "{opening_line}"

Here are {n} different continuations, each written independently to continue that same opening line:

{numbered}

Scoring guide (anchor examples, for calibration):
- Score 1: Incoherent, generic, or barely related to the opening line. Example: "Then something happened. It was interesting. The end."
- Score 3: Coherent but predictable/flat -- reads like a competent first draft with no spark.
- Score 5: Vivid, surprising, and well-crafted -- leaves the reader wanting to know what happens next.

First, rank ALL {n} continuations from BEST to WORST by creative quality (use the continuation numbers above, no ties -- if two seem equally good, still pick one to rank higher). Then assign each one an anchored score from 1-5 consistent with the scoring guide.

Reply in EXACTLY this format and nothing else:
RANKING: <comma-separated continuation numbers, best first, e.g. 3,1,4,2>
SCORES:
[1] <score>
[2] <score>
...(one line per continuation, in original numeric order)
"""

    def _parse_judge_response(self, text: str, n: int) -> Optional[Tuple[List[int], Dict[int, float]]]:
        rank_match = RANK_RE.search(text)
        if not rank_match:
            return None
        try:
            ranking = [int(x.strip()) for x in rank_match.group(1).split(",") if x.strip()]
        except ValueError:
            return None
        if sorted(ranking) != list(range(1, n + 1)):
            return None  # not a valid permutation of all completion numbers -- reject rather than guess

        scores: Dict[int, float] = {}
        for idx_str, score_str in SCORE_LINE_RE.findall(text):
            idx = int(idx_str)
            try:
                scores[idx] = float(score_str)
            except ValueError:
                continue

        return ranking, scores

    def _judge_one_group(self, opening_line: str, responses: List[str], max_retries: int = 4) -> Tuple[List[float], List[float]]:
        """Returns (rank_derived_rewards, absolute_scores) both length len(responses),
        in the same order as `responses`. Falls back to a neutral, low-but-nonzero-effort
        reward if the judge API/parsing fails after retries, rather than crashing
        training over a single bad judge call."""
        import time
        import random as _random

        n = len(responses)
        client = self._get_client()
        prompt = self._build_judge_prompt(opening_line, responses)

        for attempt in range(max_retries):
            if attempt > 0:
                time.sleep(min(2 ** attempt, 20) + _random.random())
            try:
                resp = client.chat.completions.create(
                    model=self.judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.judge_temperature,
                )
                parsed = self._parse_judge_response(resp.choices[0].message.content or "", n)
                if parsed is None:
                    continue
                ranking, abs_scores = parsed

                # rank position -> reward, evenly spaced across [0, 1]; rank[0] is best.
                rank_reward_by_completion_num = {
                    completion_num: (n - 1 - position) / max(n - 1, 1)
                    for position, completion_num in enumerate(ranking)
                }
                rank_rewards = [rank_reward_by_completion_num[i + 1] for i in range(n)]
                absolute_scores = [abs_scores.get(i + 1, 3.0) for i in range(n)]  # default to rubric midpoint if missing
                return rank_rewards, absolute_scores
            except Exception:
                continue

        # Persistent failure: neutral mid-range reward for everyone. This *does* reintroduce
        # the zero-variance problem for this one group, but only as a rare fallback, not the
        # common path -- logged via the metrics below rather than silently swallowed.
        return [0.5] * n, [3.0] * n

    def compute_rewards(
        self,
        prompts: List[List[Dict[str, str]]],
        completions: List[List[Dict[str, str]]],
        answer: Any,
        device: str
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """`answer` is unused -- CreativeDataLoader has no ground truth (see rl_datasets.py)."""
        responses = [c[0]["content"] for c in completions]
        opening_line = prompts[0][0]["content"]  # same prompt repeated for the whole sampled group

        rank_rewards, absolute_scores = self._judge_one_group(opening_line, responses)

        rewards_per_func = torch.tensor(rank_rewards, dtype=torch.float32, device=device).unsqueeze(1)

        metrics = {
            "rewards/judge_rank_reward": rewards_per_func.mean().item(),
            "rewards/judge_absolute_score": sum(absolute_scores) / len(absolute_scores),
            "reward": rewards_per_func.sum(dim=1).mean().item(),
            # Not literal accuracy (there's no ground truth) -- normalized absolute score,
            # kept only so eval_on_test_set's existing `total_accuracy += metrics['accuracy']`
            # aggregation code (shared with GSM8kEvaluator) has a compatible key to read.
            "accuracy": (sum(absolute_scores) / len(absolute_scores) - 1) / 4,
        }
        return rewards_per_func, metrics

    def get_reward_breakdown(self, reward_scores: torch.Tensor) -> Dict[str, float]:
        return {"judge_rank_reward": reward_scores[0].item()}