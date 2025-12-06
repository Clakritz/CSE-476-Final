# CSE 476 Final Project - Inference-Time Reasoning Agent

An inference-time reasoning agent that combines multiple techniques to solve diverse question types including math, science, logic, and reading comprehension.

## Inference-Time Techniques Implemented

This agent implements **4 inference-time techniques**:

### 1. Chain-of-Thought (CoT) Prompting
- Prompts the model to reason step-by-step before providing a final answer
- Uses domain-specific prompting for better reasoning quality
- Extracts final answers using structured markers

### 2. Self-Consistency with Majority Voting
- Generates multiple answers (default: 3 samples) with varying temperatures
- Uses majority voting to select the most consistent answer
- Improves reliability by reducing random errors

### 3. Self-Reflection
- After generating an initial answer, asks the model to review and critique its solution
- Catches calculation errors, logical mistakes, and formatting issues
- Can correct errors before final submission

### 4. Domain Detection and Specialized Routing
- Automatically detects question type (math, science, logic, reading comprehension)
- Applies domain-specific prompts and processing
- Handles multiple choice questions with answer extraction

## Project Structure

```
CSE 476 Final/
├── agent/
│   ├── __init__.py          # Package initialization
│   ├── api_client.py        # LLM API client wrapper
│   ├── techniques.py        # CoT, self-consistency, reflection
│   ├── domain_detector.py   # Question type detection
│   └── agent.py             # Main reasoning agent
├── run_agent.py             # Main script to generate answers
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── cse_476_final_project_test_data.json    # Test questions
├── cse476_final_project_dev_data.json      # Development data
└── cse_476_final_project_answers.json      # Generated answers
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Connect to ASU VPN** (required to access the LLM API)

3. **Verify API access:**
   ```python
   from agent import LLMClient
   client = LLMClient()
   result = client.chat("What is 2+2?")
   print(result)
   ```

## Usage

### Generate answers for test data:
```bash
python run_agent.py
```

### Test on development data (with evaluation):
```bash
python run_agent.py --dev --limit 10 --verbose
```

### Command line options:
- `--dev`: Use development data instead of test data
- `--limit N`: Process only first N questions
- `--verbose` or `-v`: Show detailed output per question
- `--output PATH`: Custom output file path

## How It Works

For each question, the agent:

1. **Detects Domain**: Analyzes the question to determine if it's math, science, logic, reading comprehension, or general
2. **Applies CoT**: Uses domain-specific chain-of-thought prompting
3. **Self-Consistency**: Generates multiple answers and selects by majority vote
4. **Self-Reflection**: Reviews the answer for errors and corrects if needed
5. **Formats Output**: Cleans and formats the final answer appropriately

### API Call Budget
The agent is designed to use fewer than 15 API calls per question:
- 3 calls for self-consistency samples
- 1 call for self-reflection
- Total: ~4-7 calls per question typically

## Key Implementation Files

- **`agent/techniques.py`**: Core implementation of CoT, self-consistency, and reflection
- **`agent/domain_detector.py`**: Question classification logic
- **`agent/agent.py`**: Main agent that orchestrates all techniques
- **`run_agent.py`**: Entry point for generating answers

## Example

```python
from agent import ReasoningAgent

agent = ReasoningAgent(verbose=True)

question = "If x + 5 = 12, what is x?"
result = agent.solve(question)

print(f"Answer: {result['answer']}")
print(f"Domain: {result['domain']}")
print(f"Confidence: {result['confidence']}")
```

## Notes

- The agent requires ASU VPN access to reach the LLM API at `http://10.4.58.53:41701/v1`
- All answers are validated to meet the submission format requirements
- The agent handles multiple languages (English, Chinese, Spanish) present in the test data
