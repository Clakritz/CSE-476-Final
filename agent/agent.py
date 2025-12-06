"""
Main Reasoning Agent that combines all inference-time techniques.

The agent uses:
1. Domain detection to route questions appropriately
2. Chain-of-Thought for step-by-step reasoning
3. Self-Consistency with majority voting for reliability
4. Self-Reflection to catch and fix errors
"""

from typing import Dict, Any, Optional
from .api_client import LLMClient
from .domain_detector import detect_domain, is_multiple_choice, extract_options
from .techniques import chain_of_thought, self_consistency, self_reflection, extract_answer
import re


class ReasoningAgent:
    """
    An inference-time reasoning agent that combines multiple techniques
    to solve diverse question types.
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        use_self_consistency: bool = True,
        use_reflection: bool = True,
        consistency_samples: int = 2,
        max_calls_per_question: int = 8,
        verbose: bool = False
    ):
        """
        Initialize the reasoning agent.

        Args:
            client: LLM API client (creates default if None)
            use_self_consistency: Whether to use majority voting
            use_reflection: Whether to use self-reflection
            consistency_samples: Number of samples for self-consistency
            max_calls_per_question: Maximum API calls per question
            verbose: Print debug information
        """
        self.client = client or LLMClient()
        self.use_self_consistency = use_self_consistency
        self.use_reflection = use_reflection
        self.consistency_samples = consistency_samples
        self.max_calls_per_question = max_calls_per_question
        self.verbose = verbose

    def solve(self, question: str) -> Dict[str, Any]:
        """
        Solve a question using the full agent pipeline.

        Args:
            question: The question to answer

        Returns:
            Dict with: answer, domain, reasoning, confidence, calls_used
        """
        self.client.reset_call_count()

        # Step 1: Detect domain
        domain, domain_confidence = detect_domain(question)

        if self.verbose:
            print(f"Domain: {domain} (confidence: {domain_confidence:.2f})")

        # Step 2: Check if multiple choice
        is_mc = is_multiple_choice(question)
        options = extract_options(question) if is_mc else []

        # Step 3: Apply techniques based on domain and budget
        if self.use_self_consistency and self.client.get_call_count() < self.max_calls_per_question - 3:
            # Use self-consistency for more reliable answers
            answer, all_answers, reasoning = self_consistency(
                self.client,
                question,
                domain=domain,
                num_samples=min(self.consistency_samples,
                              self.max_calls_per_question - self.client.get_call_count() - 1)
            )
            confidence = self._calculate_confidence(all_answers, answer)
        else:
            # Fall back to single CoT
            reasoning, answer = chain_of_thought(self.client, question, domain=domain)
            confidence = 0.7
            all_answers = [answer]

        # Step 4: Apply self-reflection if enabled and budget allows
        if self.use_reflection and self.client.get_call_count() < self.max_calls_per_question - 1:
            # Only reflect if we're not very confident
            if confidence < 0.9:
                refined_answer, reflection = self_reflection(
                    self.client,
                    question,
                    answer,
                    reasoning,
                    domain=domain
                )
                if refined_answer:
                    answer = refined_answer
                    reasoning = f"{reasoning}\n\n[Reflection]: {reflection}"

        # Step 5: Format answer for multiple choice if needed
        if is_mc and options:
            answer = self._format_mc_answer(answer, options)

        # Step 6: Final cleanup
        answer = self._clean_answer(answer, domain)

        # Step 7: Handle special question types
        answer = self._format_special_answers(answer, question)

        return {
            "answer": answer,
            "domain": domain,
            "reasoning": reasoning,
            "confidence": confidence,
            "calls_used": self.client.get_call_count()
        }

    def _calculate_confidence(self, all_answers: list, best_answer: str) -> float:
        """Calculate confidence based on answer agreement."""
        if not all_answers:
            return 0.0

        agreement = sum(1 for a in all_answers if a == best_answer)
        return agreement / len(all_answers)

    def _format_mc_answer(self, answer: str, options: list) -> str:
        """Format answer to match multiple choice option."""
        answer_lower = answer.lower().strip()

        # Check if answer is already a letter
        if answer_lower in ['a', 'b', 'c', 'd']:
            return answer_lower.upper()

        # Check for (A), (B), etc.
        match = re.search(r'\(?([A-Da-d])\)?', answer)
        if match:
            return match.group(1).upper()

        # Try to match answer text to options
        for letter, text in options:
            if answer_lower in text.lower() or text.lower() in answer_lower:
                return letter

        # Return cleaned answer if no match
        return answer

    def _clean_answer(self, answer: str, domain: str) -> str:
        """Clean up the final answer."""
        if not answer:
            return ""

        # For math domain with long answers, try to extract the number first
        if domain == "math" and len(answer) > 50:
            # Look for "answer is X" or "= X" patterns
            patterns = [
                r'(?:correct )?answer is[:\s]*\$?\s*(-?\d+(?:\.\d+)?)\s*\$?',
                r'=\s*\$?\s*(-?\d+(?:\.\d+)?)\s*\$?\s*$',
                r'\$\s*(-?\d+(?:\.\d+)?)\s*\$',
            ]
            for pattern in patterns:
                match = re.search(pattern, answer, re.IGNORECASE)
                if match:
                    return match.group(1)

        # Remove common prefixes
        prefixes_to_remove = [
            "the answer is",
            "answer:",
            "final answer:",
            "therefore,",
            "thus,",
            "so,",
        ]

        answer_lower = answer.lower()
        for prefix in prefixes_to_remove:
            if answer_lower.startswith(prefix):
                answer = answer[len(prefix):].strip()
                answer_lower = answer.lower()

        # Remove quotes if they wrap the whole answer
        if (answer.startswith('"') and answer.endswith('"')) or \
           (answer.startswith("'") and answer.endswith("'")):
            answer = answer[1:-1]

        # Remove markdown/LaTeX formatting
        answer = re.sub(r'^\*+|\*+$', '', answer)
        answer = re.sub(r'^\$+|\$+$', '', answer)

        # Remove trailing punctuation (except for numbers)
        if domain == "math":
            answer = answer.rstrip('.')
        else:
            answer = answer.rstrip('.,;:')

        # For math, try to extract just the number if possible
        if domain == "math":
            # Check if it's a simple number answer
            clean = answer.strip()
            match = re.search(r'^-?\d+\.?\d*$', clean)
            if match:
                return match.group(0)

            # Try to find a number at the end
            match = re.search(r'(-?\d+(?:\.\d+)?)\s*$', clean)
            if match:
                return match.group(1)

            # Try to extract any number if answer is short
            if len(clean) < 100:
                match = re.search(r'(-?\d+(?:\.\d+)?)', clean)
                if match:
                    return match.group(1)

        return answer.strip()

    def _format_special_answers(self, answer: str, question: str) -> str:
        """Format answers for special question types."""
        q_lower = question.lower()
        ans_lower = answer.lower().strip()

        # Yes/No questions
        if "plausible" in q_lower or ("yes" in q_lower and "no" in q_lower):
            if "yes" in ans_lower or "plausible" in ans_lower or "true" in ans_lower:
                return "yes"
            if "no" in ans_lower or "not plausible" in ans_lower or "false" in ans_lower:
                return "no"

        # Multiple choice - ensure single letter
        if re.search(r'options:|[A-D]\)', question, re.IGNORECASE):
            # Try to extract just the letter
            match = re.search(r'\b([A-D])\b', answer.upper())
            if match:
                return match.group(1)

        return answer

    def solve_simple(self, question: str) -> str:
        """
        Simplified solve that returns only the answer string.

        Args:
            question: The question to answer

        Returns:
            The final answer string
        """
        result = self.solve(question)
        return result["answer"]
