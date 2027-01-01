# Hindi Speech-to-Text Fine-Tuning using Whisper Small

This project explores fine-tuning an open-source Automatic Speech Recognition (ASR) model to improve transcription accuracy on Hindi-language audio.

The project uses **OpenAI Whisper Small**, the **Google FLEURS Hindi dataset**, and **Low-Rank Adaptation (LoRA)** for parameter-efficient fine-tuning.

## Project Objective

The objective is to fine-tune a pre-trained speech-to-text model for Hindi transcription and evaluate whether fine-tuning improves its performance on unseen audio.

The experiment covers:
- Research and selection of an appropriate ASR model.
- Exploration and selection of a Hindi speech dataset.
- Baseline evaluation of the original pre-trained model.
- Parameter-efficient fine-tuning using LoRA.
- Evaluation using Word Error Rate (WER) and Character Error Rate (CER).
- A simple Gradio interface for testing Hindi audio transcription.

## Model and Dataset

| Component | Selection |
|---|---|
| Base model | `openai/whisper-small` |
| Dataset | Google FLEURS – Hindi (`hi_in`) |
| Fine-tuning method | LoRA |
| Framework | Hugging Face Transformers and PEFT |
| Training environment | Google Colab |
| GPU | NVIDIA Tesla T4 (16 GB) |

### Dataset Distribution

| Split | Samples | Purpose |
|---|---:|---|
| Training | 2,120 | Model fine-tuning |
| Validation | 239 | Checkpoint selection |
| Test | 418 | Final evaluation |
| **Total** | **2,777** | |

The training split was used for fine-tuning, the validation split for selecting the best checkpoint, and the test split for final evaluation.

## Methodology

The implementation follows these stages:

1. **Baseline Evaluation:** Evaluate the original Whisper Small model on the Hindi test split.
2. **Data Preparation:** Resample audio to 16 kHz and prepare Whisper input features and Hindi tokenized transcripts.
3. **LoRA Fine-Tuning:** Adapt selected attention projection layers while keeping the original model weights frozen.
4. **Final Evaluation:** Evaluate the fine-tuned model using WER and CER on the held-out test split.
5. **Demonstration:** Use a Gradio interface to upload Hindi audio and obtain a transcription.

### LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (`r`) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Target modules | `q_proj`, `v_proj` |
| Epochs | 5 |
| Learning rate | 0.0001 |
| Effective batch size | 8 |

Only approximately **0.73% of the model parameters** were trainable during fine-tuning.

## Results

The following results were obtained on the FLEURS Hindi test split:

| Metric | Original Whisper Small | Fine-Tuned Whisper Small |
|---|---:|---:|
| Word Error Rate (WER) | 67.04% | 38.10% |
| Character Error Rate (CER) | 34.09% | 14.71% |

### Improvement

- Absolute WER reduction: 28.94 percentage points.
- Relative WER improvement: 43.17%.
- Absolute CER reduction: 19.38 percentage points.
- Relative CER improvement: 56.84%.

These results indicate improved Hindi transcription performance after fine-tuning on the selected dataset.

## Repository Structure

```text
hindi-speech-to-text-whisper-finetuning/
│
├── notebooks/
│   ├── Hindi_ASR_Baseline_Evaluation_Whisper_Small.ipynb
│   └── Hindi_ASR_LoRA_Fine_Tuning_Whisper_Small.ipynb
│
├── report/
│   └── Hindi Speech-to-Text Whisper Finetuning Report.pdf
│
├── demo/
│   └── Hindi_ASR_Whisper_Small_Fine_Tuning_Demo.mp4
│
├── README.md
└── .gitignore
```

## Notebooks

- **[Baseline Evaluation Notebook](notebooks/Hindi_ASR_Baseline_Evaluation_Whisper_Small.ipynb)** – Evaluates the original pre-trained Whisper Small model.
- **[Fine-Tuning and Evaluation Notebook](notebooks/Hindi_ASR_LoRA_Fine_Tuning_Whisper_Small.ipynb)** – Covers data preparation, LoRA fine-tuning, final evaluation, and the Gradio demonstration.

## Demonstration

The demonstration video shows the fine-tuned model transcribing uploaded Hindi audio through the Gradio interface.

**Video:** `demo/Hindi_ASR_Whisper_Small_Fine_Tuning_Demo.mp4`

## Tools and Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT (LoRA)
- OpenAI Whisper
- Google FLEURS
- JiWER
- Gradio
- Google Colab

## Limitations and Future Scope

- The experiment uses read Hindi speech and may not represent spontaneous everyday conversations.
- Performance on noisy audio, regional accents, dialects, and code-switching requires further evaluation.
- Future experiments could explore larger or Hindi-specialized ASR models and additional Hindi speech datasets.
---

*This project was developed as a hands-on experiment in Hindi automatic speech recognition and parameter-efficient model fine-tuning.*
