# TP4 · PubMedQA with Qwen2.5-1.5B-Instruct

**Kacimi El Hassani Amina Ayah · Lachi Elhadja Khadidja**  
ING5 · Generative AI · 2026/27

**GRPO did not improve the pretrained baseline.** The pretrained and QLoRA-adapted models made identical decisions on all 120 validation and 140 test questions. Both got 79 test questions right, two more than always answering Yes. Neither ever predicted Maybe on the test set.

[Executed Colab notebook](https://github.com/Ayakcm/TP4-PubMedQA/blob/main/notebooks/TP4_Qwen15_T4.ipynb) · [One-minute Streamlit demo](https://github.com/Ayakcm/TP4-PubMedQA/blob/main/demo.webm) · [Hugging Face adapter](https://huggingface.co/ayahkacimi/tp4-pubmedqa-v2) · [Source](https://github.com/Ayakcm/TP4-PubMedQA)

## Task and protocol

Given a biomedical research question and its abstract, predict Yes, No or Maybe. Only the question and research context enter the chat template. [PubMedQA](https://github.com/pubmedqa/pubmedqa) provides 1,000 expert-labeled records. After excluding 140 previously tested PMIDs, the study preserved earlier development roles and stratified the remaining data with seed 2042. The new holdout contained only previously unused PMIDs.

| Partition | Yes | No | Maybe | Total |
|---|---:|---:|---:|---:|
| Training pool | 332 | 201 | 67 | 600 |
| Validation | 66 | 41 | 13 | 120 |
| Untouched test | 77 | 48 | 15 | 140 |

## Before and after

| Partition | Model | Accuracy | Macro F1 | Balanced accuracy |
|---|---|---:|---:|---:|
| Validation | Majority | 55.00% | 0.2366 | 0.3333 |
| Validation | Pretrained | 55.83% | 0.2537 | 0.3415 |
| Validation | GRPO | 55.83% | 0.2537 | 0.3415 |
| Test | Majority | 55.00% | 0.2366 | 0.3333 |
| Test | Pretrained | 56.43% | 0.2763 | 0.3498 |
| Test | GRPO | 56.43% | 0.2763 | 0.3498 |

The final test confusion matrix is identical for the pretrained and trained models. Rows are true labels. All outputs were valid.

| True label | Predicted Yes | Predicted No | Predicted Maybe | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Yes | 76 | 1 | 0 | 55.88% | 98.70% |
| No | 45 | 3 | 0 | 75.00% | 6.25% |
| Maybe | 15 | 0 | 0 | 0% | 0% |

## Training and selection

[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) was loaded in 4-bit NF4. TRL GRPO sampled four one-token completions per question at temperature 1.8. PEFT trained QLoRA adapters on the attention Q, K, V and output projections. The prompt limit was 640 tokens. The exact reward was **1 for a correct final label and 0 for any incorrect or invalid answer** after case and whitespace normalization.

Each experiment started from the same base revision. R2 changed learning rate, R3 enabled minority oversampling, and R4 increased rank while maintaining the LoRA scaling ratio. Batch size 2 and gradient accumulation 4 gave eight sampled answers per optimizer step. The 24-step cap allowed 48 prompt slots per run, not a full epoch of the 600-example pool.

| Run | LR | Rank | Balanced | Mean reward | Seconds | Peak GPU MiB | Accuracy | Macro F1 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| R1 | 5e-06 | 8 | False | 0.4844 | 68.97 | 6634.4 | 55.83% | 0.2537 |
| R2 | 1e-05 | 8 | False | 0.4844 | 73.88 | 6634.4 | 55.83% | 0.2537 |
| R3 | 1e-05 | 8 | True | 0.3490 | 80.63 | 6927.5 | 55.83% | 0.2537 |
| R4 | 1e-05 | 16 | True | 0.3490 | 81.82 | 6967.0 | 55.83% | 0.2537 |

All four experiments tied on validation macro F1, balanced accuracy, accuracy and invalid rate. Stable ordering selected R1. The final refit used learning rate 5e-6, rank 8, natural sampling and 24 optimizer steps. Its mean binary reward was 0.4844. It used 2,179,072 trainable parameters, 72.02 seconds and 6,634 MiB peak allocated GPU memory. The refit was locked before one paired evaluation on the fresh test set. Its mean measured inference time was 118.6 ms per example in the evaluation batches.

## Interpretation

The final policy predicted Yes for 136 of 140 test questions. All four answers in 68.75% of the final rollout groups earned identical rewards, so their relative advantages were zero. The adapter changed, but the update budget was small and minority-class recall remained poor. The experiment failed its predefined improvement threshold. This checkpoint documents a negative result and is unsuitable for diagnosis or treatment.

## Five test examples

- PMID 24799031 · Is diffusion-weighted imaging a significant indicator of the development of vascularization in hypovascular hepatocellular lesions? · Gold no, predicted yes
- PMID 23497210 · Are women with major depression in pregnancy identifiable in population health data? · Gold no, predicted yes
- PMID 21689015 · Can dogs prime autistic children for therapy? · Gold yes, predicted yes
- PMID 22720085 · Does insulin resistance drive the association between hyperglycemia and cardiovascular risk? · Gold yes, predicted yes
- PMID 20354380 · Do women residents delay childbearing due to perceived career threats? · Gold yes, predicted yes

## Run the app

Use Python 3.12. From the extracted project root run the following commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501, select a validation example or paste a question and abstract, then click **Generate Answer**. The included adapter is checked against its saved SHA-256. On first launch the app downloads the pinned base weights (about 3 GB). No external inference service is used. To use an existing copy set TP4_BASE_DIR to its directory. For CUDA install matching PyTorch and bitsandbytes 0.48.2, then enable the sidebar option. CPU uses float32 by default. Set TP4_CPU_BF16=1 for a lower-memory CPU demo. Device precision can change predictions. The bars show relative token scores, not medical probabilities.

## Review the experiment

The one-minute demo uses the final adapter on a real validation question. The video shortens the CPU wait while retaining the on-screen inference time.

Open [the executed notebook](notebooks/TP4_Qwen15_T4.ipynb) to inspect the original Colab outputs without rerunning training. It includes the training source and Part B. The archive preserves the original saved outputs, including the failed promotion check. The optional automatic upload was disabled. The separate model repository documents this negative result. The submitted app adds a checksum check and an evaluation summary.

[Experiment log](results/experiments.csv) · [Paired test predictions](results/final.json) · [Split manifest](results/splits.json) · [Earlier submission](https://github.com/Ayakcm/TP4-PubMedQA/tree/tp4-v1)

![Training diagnostics](results/training.png)
