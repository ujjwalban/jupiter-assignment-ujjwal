# Fine-Tuning / LoRA Adapter Design Document

This document outlines the design for fine-tuning a small language model to improve the Funnel Drop Chatbot's performance on domain-specific tasks.

---

## 1. Objectives

Fine-tune a small model (7B or less) to excel at:
- Funnel troubleshooting explanations
- Error code interpretation
- Nudge generation in multiple languages
- Drop-off reason prediction

---

## 2. Base Model Selection

**Recommended Models:**

| Model | Parameters | Pros | Cons |
|-------|-----------|------|------|
| Mistral-7B | 7B | Strong reasoning, efficient | Requires GPU |
| Llama-3-8B | 8B | Excellent instruction following | Larger memory footprint |
| Phi-3-mini | 3.8B | Very efficient, good quality | Smaller context window |
| Gemma-2B | 2B | Ultra lightweight | Less nuanced responses |

**Recommendation**: Start with **Phi-3-mini** for rapid iteration, graduate to **Mistral-7B** for production quality.

---

## 3. Training Dataset Design

### 3.1 Dataset Categories

```
total_examples: 5000+
├── troubleshooting_qa: 1500 examples
├── error_code_explanations: 1000 examples  
├── nudge_generation: 1500 examples
├── drop_reason_prediction: 500 examples
└── multilingual_examples: 500 examples
```

### 3.2 Troubleshooting Q&A Format

```json
{
  "instruction": "A user dropped off during VKYC verification with error VKYC_NOT_AVAILABLE at 11:30 PM. Explain why this happened and what they should do.",
  "input": "",
  "output": "The VKYC verification failed because it was attempted outside the supported hours. VKYC is available only from 9 AM to 11 PM IST. Since you tried at 11:30 PM, the service was offline. To complete your verification, please retry between 9 AM and 11 PM, ideally between 12 PM and 6 PM when agent availability is highest.",
  "metadata": {
    "stage": "vkyc",
    "error_code": "VKYC_NOT_AVAILABLE",
    "category": "troubleshooting"
  }
}
```

### 3.3 Error Code Explanation Format

```json
{
  "instruction": "Explain the error code EKYC_MISMATCH in simple terms for a customer.",
  "input": "",
  "output": "The EKYC_MISMATCH error means that the details you entered (like your name or date of birth) don't match what's on your documents. Please double-check that the information you typed matches exactly what's printed on your PAN card or other ID documents, including spelling and format.",
  "metadata": {
    "error_code": "EKYC_MISMATCH",
    "category": "error_explanation"
  }
}
```

### 3.4 Nudge Generation Format

```json
{
  "instruction": "Generate an empathetic nudge for a user who faced VKYC queue issues. The message should be supportive and encouraging.",
  "input": "",
  "output": "We understand how frustrating long queues can be, and we apologize for the wait. This happens during peak hours and isn't anything you did wrong. Please try again during off-peak hours (12-6 PM) when connections are much faster. We're here to help you complete your verification smoothly!",
  "metadata": {
    "stage": "vkyc",
    "nudge_type": "empathetic",
    "category": "nudge_generation"
  }
}
```

### 3.5 Multilingual Format (Hindi)

```json
{
  "instruction": "Generate an explanatory nudge in Hindi for OTP expiration issue.",
  "input": "",
  "output": "OTP सत्यापन में समस्या हुई क्योंकि OTP समय सीमा समाप्त हो गई। OTP केवल 60 सेकंड के लिए वैध होता है। कृपया एक नया OTP मांगें और इसे तुरंत दर्ज करें। सुनिश्चित करें कि आपके पास अच्छी नेटवर्क कनेक्टिविटी है।",
  "metadata": {
    "stage": "otp",
    "language": "hi",
    "category": "multilingual"
  }
}
```

---

## 4. Data Collection Strategy

### 4.1 Sources

1. **Existing Support Logs** (anonymized)
   - Real user queries and agent responses
   - Error patterns from system logs

2. **Funnel Documentation**
   - The context.txt knowledge base
   - Internal SOPs and FAQs

3. **Synthetic Generation**
   - Use GPT-4/Claude to generate diverse examples
   - Human review and filtering

4. **Expert Curation**
   - Domain experts write gold-standard examples
   - Quality assurance review

### 4.2 Data Quality Criteria

- [ ] Clear, unambiguous instructions
- [ ] Accurate, helpful responses
- [ ] Consistent tone (friendly, non-blaming)
- [ ] Factually grounded in documentation
- [ ] No financial advice or promises
- [ ] Proper language for multilingual examples

---

## 5. Training Configuration

### 5.1 LoRA/QLoRA Hyperparameters

```python
lora_config = {
    "r": 16,                    # LoRA rank
    "lora_alpha": 32,           # Scaling factor
    "lora_dropout": 0.05,       # Dropout for regularization
    "target_modules": [         # Modules to adapt
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    "bias": "none",
    "task_type": "CAUSAL_LM"
}
```

### 5.2 Training Hyperparameters

```python
training_args = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "fp16": True,               # Mixed precision
    "logging_steps": 10,
    "save_strategy": "epoch",
    "evaluation_strategy": "epoch",
    "max_seq_length": 2048
}
```

### 5.3 Quantization (for QLoRA)

```python
bnb_config = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_use_double_quant": True
}
```

---

## 6. Evaluation Metrics

### 6.1 Automated Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Perplexity** | Model confidence | < 3.0 |
| **BLEU Score** | Text similarity | > 0.4 |
| **ROUGE-L** | Longest common subsequence | > 0.5 |
| **BERTScore** | Semantic similarity | > 0.85 |

### 6.2 Domain-Specific Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Factual Accuracy** | Claims match documentation | > 95% |
| **Nudge Helpfulness** | LLM-as-judge score | > 4.0/5.0 |
| **Tone Compliance** | Non-blaming, friendly | > 98% |
| **Error Code Accuracy** | Correct error explanations | > 90% |
| **Hindi Quality** | Native speaker evaluation | > 4.0/5.0 |

### 6.3 Human Evaluation

- Sample 100 responses for human review
- Rate on: Accuracy, Helpfulness, Tone, Clarity (1-5 scale)
- Target: Average score > 4.0

---

## 7. Before/After Comparison Framework

### 7.1 Test Set

Hold out 500 examples for evaluation, stratified by:
- Stage type (VKYC, eKYC, OTP, Payment)
- Error code category
- Language (English, Hindi)
- Query type (question, no query)

### 7.2 Comparison Metrics

```
┌────────────────────────┬────────────┬────────────┐
│ Metric                 │ Base Model │ Fine-tuned │
├────────────────────────┼────────────┼────────────┤
│ Factual Accuracy       │ TBD        │ TBD        │
│ Nudge Helpfulness      │ TBD        │ TBD        │
│ Average Latency (ms)   │ TBD        │ TBD        │
│ Hallucination Rate     │ TBD        │ TBD        │
│ Hindi Quality Score    │ TBD        │ TBD        │
└────────────────────────┴────────────┴────────────┘
```

---

## 8. Deployment Considerations

### 8.1 Model Serving

- **Option A**: vLLM for high-throughput serving
- **Option B**: TGI (Text Generation Inference) for managed deployment
- **Option C**: GGUF/llama.cpp for CPU inference

### 8.2 Adapter Loading

```python
# Load base model + LoRA adapter
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_model = AutoModelForCausalLM.from_pretrained("base_model_path")
model = PeftModel.from_pretrained(base_model, "lora_adapter_path")
model = model.merge_and_unload()  # Optional: merge for faster inference
```

### 8.3 Fallback Strategy

If fine-tuned model fails or produces low-confidence output:
1. Fall back to base model
2. Fall back to rule-based responses
3. Flag for human review

---

## 9. Training Infrastructure

### 9.1 Hardware Requirements

| Configuration | GPU | Memory | Training Time |
|--------------|-----|--------|---------------|
| Minimal | 1x RTX 3090 | 24GB | ~8 hours |
| Recommended | 1x A100 | 40GB | ~2 hours |
| Fast | 2x A100 | 80GB | ~1 hour |

### 9.2 Estimated Costs

- Google Colab Pro+: ~$50 for full training
- AWS g5.xlarge: ~$30 for full training
- Lambda Labs A100: ~$20 for full training

---

## 10. Next Steps

1. [ ] Collect and curate training dataset (2 weeks)
2. [ ] Set up training infrastructure 
3. [ ] Baseline evaluation of candidate models
4. [ ] Fine-tune with LoRA/QLoRA
5. [ ] Evaluate and iterate
6. [ ] Deploy to staging environment
7. [ ] A/B test against base model
8. [ ] Production deployment

---

## Appendix: Sample Training Script

```python
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import get_peft_model, LoraConfig, TaskType
from trl import SFTTrainer

# Load model and tokenizer
model_name = "microsoft/phi-3-mini-4k-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto")

# Configure LoRA
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

# Load dataset
dataset = load_dataset("json", data_files="training_data.json")

# Training arguments
training_args = TrainingArguments(
    output_dir="./funnel_drop_model",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-4,
    fp16=True,
    save_strategy="epoch"
)

# Train with SFTTrainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    peft_config=peft_config,
    args=training_args,
    tokenizer=tokenizer
)

trainer.train()
trainer.save_model("./funnel_drop_lora")
```
