"""
CSE 476 Final Project - Inference-Time Agent

This agent implements multiple inference-time techniques:
1. Chain-of-Thought (CoT) prompting
2. Self-Consistency with majority voting
3. Self-Reflection and answer refinement
4. Domain-specific prompt routing
"""

from .api_client import LLMClient
from .techniques import chain_of_thought, self_consistency, self_reflection
from .domain_detector import detect_domain
from .agent import ReasoningAgent

__all__ = [
    'LLMClient',
    'chain_of_thought',
    'self_consistency',
    'self_reflection',
    'detect_domain',
    'ReasoningAgent'
]
