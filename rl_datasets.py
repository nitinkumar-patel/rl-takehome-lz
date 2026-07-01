"""
Hold all data sets 

"""

import json
import random
import numpy as np
from tqdm import tqdm
from datasets import load_dataset, Dataset
from abc import ABC, abstractmethod
from typing import Tuple, Any



class DataLoader(ABC):
    """
    Abstract base class for data loaders.
    
    This class defines the interface that all dataset loaders should implement.
    Specific dataset loaders should inherit from this class and implement the
    required methods.
    
    Attributes:
        random (bool): If True, returns items randomly; if False, returns sequentially
        current_index (int): Current position for sequential access
    """
    
    def __init__(self, random: bool = False) -> None:
        self.random = random
        self.current_index = 0
        
    @abstractmethod
    def __len__(self) -> int:
        """Return the total number of items in the dataset."""
        pass
        
    @abstractmethod
    def __iter__(self) -> 'DataLoader':
        """Return self as iterator."""
        return self
        
    @abstractmethod
    def __next__(self) -> Any:
        """Return the next item(s) in the dataset."""
        pass


def extract_hash_answer(text: str) -> str | None:
    if "####" not in text:
        return None
    return text.split("####")[1].strip()



SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""



class GSM8KLoader(DataLoader):
    """
    A loader class that provides iteration over GSM8K math problems.
    
    This class implements both sequential and random access to math problems through
    standard Python iterator protocols. It can be used to iterate over problems either
    in order or randomly, making it suitable for both training and evaluation.
    
    Attributes:
        questions (List[str]): List of math question strings
        answers (List[str]): List of corresponding answer strings
        random (bool): If True, returns problems randomly; if False, returns sequentially
        current_index (int): Current position in the lists for sequential access
    """
    
    def __init__(self, questions: list[str], answers: list[str], random: bool = False) -> None:
        super().__init__(random)
        self.questions = questions
        self.answers = answers
        self.pre_prompt = """You must reply in exactly the following XML format and nothing else:

<reasoning>
...your reasoning...
</reasoning>
<answer>
INTEGER
</answer>

Rules:
- The very first characters of your response must be "<reasoning>\n".
- The very last characters of your response must be "\n</answer>".
- Do not write anything outside the <reasoning>...</reasoning> and <answer>...</answer> tags.
- The <answer> section must contain a single integer (optionally with a leading minus sign) and no other characters.
- Do not add extra tags, headings, or commentary."""
        #self.system_prompt = SYSTEM_PROMPT
        
    def __len__(self) -> int:
        return len(self.questions)
        
    def __iter__(self) -> 'GSM8KLoader':
        return self
        
    def __next__(self) -> tuple[str, str]:
        if self.current_index >= len(self.questions):
            raise StopIteration
        
        if self.random:
            idx = random.randint(0, len(self.questions) - 1)
        else:
            idx = self.current_index
            self.current_index += 1
            
        return self.questions[idx], self.answers[idx]

    def reset(self):
        self.current_index = 0 


def build_gsm8k_dataloaders() -> Tuple[GSM8KLoader, GSM8KLoader]: 
    data = load_dataset('openai/gsm8k', 'main')["train"]

    questions = []
    parsed_answers = [] 
    for i in tqdm(range(len(data)), desc="Processing"):
        # Try to get answer - if is None dont use this sample 
        ans = extract_hash_answer(data[i]['answer'])
        if ans is None: 
            continue 
        else:
            questions.append(data[i]['question'])
            parsed_answers.append(ans)

    # Randomly split into train/test sets
    total_samples = len(questions)
    test_size = int(total_samples * 0.01)  # 10% for test set
    
    # Generate random indices for test set
    test_indices = random.sample(range(total_samples), test_size)
    test_indices_set = set(test_indices)
    
    # Convert to numpy arrays for easier indexing
    questions = np.array(questions)
    parsed_answers = np.array(parsed_answers)
    
    # Create boolean mask for test indices
    test_mask = np.zeros(total_samples, dtype=bool)
    test_mask[list(test_indices_set)] = True
    
    # Split using boolean indexing
    test_questions = questions[test_mask]
    test_answers = parsed_answers[test_mask]
    train_questions = questions[~test_mask] 
    train_answers = parsed_answers[~test_mask]

    # Setup data loaders 
    trainloader = GSM8KLoader(train_questions.tolist(), train_answers.tolist(), random=True)
    testloader = GSM8KLoader(test_questions.tolist(), test_answers.tolist())
    
    return trainloader, testloader


class CreativeDataLoader(DataLoader):
    """
    A loader class that provides iteration over creative-writing prompts (story opening
    lines). Unlike GSM8KLoader, there is no ground-truth "answer" to compare against --
    reward comes from an LLM judge (see CreativeWritingEvaluator), not string/int
    comparison. __next__ still returns a 2-tuple (matching GSM8KLoader's interface, since
    main.py's training loop does `question, answer = next(train_loader)` unconditionally)
    but the second element is always None.

    Attributes:
        prompts (List[str]): List of story opening lines
        random (bool): If True, returns prompts randomly; if False, returns sequentially
        current_index (int): Current position for sequential access
    """

    def __init__(self, prompts: list[str], random: bool = False) -> None:
        super().__init__(random)
        self.prompts = prompts
        self.pre_prompt = """You are a creative writer. Continue the given opening line with a short, engaging continuation (3-6 sentences).

Write only the continuation -- no headers, no commentary, and do not repeat the opening line."""

    def __len__(self) -> int:
        return len(self.prompts)

    def __iter__(self) -> 'CreativeDataLoader':
        return self

    def __next__(self) -> tuple[str, None]:
        if self.current_index >= len(self.prompts):
            raise StopIteration

        if self.random:
            idx = random.randint(0, len(self.prompts) - 1)
        else:
            idx = self.current_index
            self.current_index += 1

        return self.prompts[idx], None

    def reset(self):
        self.current_index = 0


def build_creative_dataloaders(path: str = "creative_writing_prompts.json") -> Tuple[CreativeDataLoader, CreativeDataLoader]:
    with open(path) as f:
        prompts = json.load(f)

    # Held-out split, same convention as build_gsm8k_dataloaders -- 10% rather than GSM8K's 1%
    # since this dataset is far smaller (1% of ~70 prompts would round to 0 held-out examples).
    total_samples = len(prompts)
    test_size = max(1, int(total_samples * 0.10))
    test_indices = set(random.sample(range(total_samples), test_size))

    train_prompts = [p for i, p in enumerate(prompts) if i not in test_indices]
    test_prompts = [p for i, p in enumerate(prompts) if i in test_indices]

    trainloader = CreativeDataLoader(train_prompts, random=True)
    testloader = CreativeDataLoader(test_prompts)

    return trainloader, testloader


def get_dataloaders(dataset_name: str) -> Tuple[DataLoader, DataLoader]:
    """
    Factory function to get train and test data loaders for a specified dataset.

    Args:
        dataset_name (str): Name of the dataset to load ('gsm8k' or 'creative_writing')

    Returns:
        Tuple[DataLoader, DataLoader]: Train and test data loaders

    Raises:
        ValueError: If dataset_name is not supported
    """
    if dataset_name.lower() == 'gsm8k':
        return build_gsm8k_dataloaders()
    elif dataset_name.lower() in ('creative', 'creative_writing'):
        return build_creative_dataloaders()
    else:
        raise ValueError(f"Dataset {dataset_name} not supported. Currently 'gsm8k' and 'creative_writing' are available.")


if __name__ == "__main__": 
    trainloader, testloader = get_dataloaders('gsm8k')