import numpy as np
from typing import List, Tuple
import random

def create_nsp_examples(
    documents: List[List[str]], 
    num_examples: int,
    seed: int = None
) -> List[Tuple[str, str, int]]:
    
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    examples = []
    
    # Flatten all sentences for negative sampling
    all_sentences = [sent for doc in documents for sent in doc]
    
    for _ in range(num_examples):
        
        # Decide positive or negative
        if random.random() < 0.5:
            # ✅ Positive (IsNext)
            doc = random.choice(documents)
            
            # ensure at least 2 sentences
            if len(doc) < 2:
                continue
            
            idx = random.randint(0, len(doc) - 2)
            sent_a = doc[idx]
            sent_b = doc[idx + 1]
            label = 1
        
        else:
            # ❌ Negative (NotNext)
            doc = random.choice(documents)
            
            if len(doc) < 1:
                continue
            
            sent_a = random.choice(doc)
            
            # pick random sentence (prefer different doc)
            other_doc = random.choice(documents)
            sent_b = random.choice(other_doc)
            
            label = 0
        
        examples.append((sent_a, sent_b, label))
    
    return examples


class NSPHead:
    
    def __init__(self, hidden_size: int):
        self.W = np.random.randn(hidden_size, 2) * 0.02
        self.b = np.zeros(2)
    
    def forward(self, cls_hidden: np.ndarray) -> np.ndarray:
        # cls_hidden shape: (batch_size, hidden_size)
        logits = np.dot(cls_hidden, self.W) + self.b
        return logits


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)