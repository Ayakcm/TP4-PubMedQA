# TP4 · Answering biomedical questions with reinforcement learning

**Student 1** [Name] · **Student 2** [Name] · ING5 · 2026/27

Given an English research question and abstract, predict yes, no or maybe. All answers are computed locally. This is a classroom experiment and cannot support clinical decisions.

## Run the application

Clone this repository or extract the GitHub ZIP and open a terminal in its root. Python 3.12 is recommended. On Windows with uv installed use

```powershell
uv venv --python 3.12 .venv
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For NVIDIA use cu126 in place of cpu in the index URL. On Linux use .venv/bin/python. With standard Python use python -m venv .venv and the environment's python -m pip instead of uv pip install (use python -m pip install). Open [the local demo](http://localhost:8501), choose a study and click Generate Answer. The app requires adapter/policy.pt. It uses the small/ folder when supplied, otherwise Transformers downloads public weights on first use. No remote inference.

## Reproduce Part A

From the root use the same environment.

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=900 notebooks/TP4_PubMedQA.ipynb
```

Review mode is the default. Open the executed notebook directly to see the preserved CPU results. In Colab upload the GitHub source ZIP or either submission ZIP through the Files pane and run the first two setup cells. To reproduce training intentionally, edit REPRODUCE to True in a separate copy first. Running nbconvert in place replaces displayed outputs. Keep the original for submission.

## Data and model

[PubMedQA labeled](https://github.com/pubmedqa/pubmedqa) has 1,000 abstracts with a question, context sections, long answer, decision and metadata. After checking unique IDs, questions and contexts, sample 20% within each class using seed 42. Hold out 40 validation and 40 test examples. Train on 120. Only question and context enter the chat template. We preserve the beginning and end of long abstracts within a 384-token budget.

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) minimizes download and computation compared with SmolLM2-360M and both larger Qwen candidates. This is a resource choice, with no comparative accuracy claim. FP16 on CUDA or FP32 on CPU fits without quantization.

## Training flow

1. Evaluate the unmodified model with decoding restricted to three single-token labels. Cache the last hidden state and three raw logits. Since the backbone stays frozen these values remain exact across runs.
2. Add a trainable low-rank residual B(Ah) to those output rows. B starts at zero. Sample G independent one-token completions per prompt. A correct final answer earns 1. Incorrect and invalid answers earn 0.
3. Subtract the group mean and divide by sample standard deviation plus 1e-6. Apply two AdamW steps with the clipped GRPO ratio objective (0.8 to 1.2), no KL term, eight prompts per batch. A uniform reward group has no gradient signal. No supervised loss is used.
4. Reset weights and seed each run. Change learning rate, then group size, then epochs. Select by validation macro F1, break ties by accuracy. Retrain from scratch, save and reload before testing once.

The log measures policy optimization separately from shared feature extraction. Mean inference milliseconds combine single-example encoding with amortized head time. Matrix rows are true labels and columns predictions in yes, no, maybe order. See results/metrics.json for per-class metrics and all predictions.

![Training and validation](results/plots/training.png)

## One-minute demonstration

Start Streamlit, choose a study and generate once to warm the cache. On Windows select the browser window and press Win+Alt+R. From 0–10 s explain the task. From 10–25 s select a different paper and show the question and evidence. From 25–40 s generate and point out the answer and latency. From 40–55 s try another paper. End with the model name and medical disclaimer. Stop with Win+Alt+R at 60 s. Find the MP4 in Videos/Captures. The included demo was recorded in a local Chromium session.

## Submission

[Public trained adapter and tokenizer](https://huggingface.co/ayahkacimi/tp4-pubmedqa) · [Recorded browser demo](demo.webm) · [Executed notebook](notebooks/TP4_PubMedQA.ipynb)

The repository includes the trained adapter and run configuration. To restore it separately, use hf download ayahkacimi/tp4-pubmedqa --local-dir adapter. Run the app from the project root. The custom head uses src/inference.py and is not a standalone Transformers model.

All four runs tied on both validation metrics, so the first configuration won by stable order. The adapter weights changed, but greedy decoding produced yes on all 40 validation cases and all 40 test cases. This matches a majority-class rule. Recall for no and maybe was zero. The 55% accuracy provides no evidence of improved question answering. Only four test cases were maybe. A follow-up could use a larger training subset and inspect action probabilities while keeping the binary reward unchanged.

Training and evaluation ran on CPU with PyTorch 2.8.0+cpu. Shared training feature extraction took 141.68 seconds. Experiment times cover the cached policy updates alone. GPU memory is unmeasured.

## Measured results

| Evaluation | Accuracy | Macro F1 | Invalid | Mean ms |
|---|---:|---:|---:|---:|
| Baseline validation | 0.550 | 0.237 | 0.000 | 774.4 |
| Trained validation | 0.550 | 0.237 | 0.000 | 774.3 |
| Final test | 0.550 | 0.237 | 0.000 | 1497.1 |

## Validation experiments

| Run | LR | Rank | G | Epochs | Mean reward | Accuracy | Macro F1 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 0.001 | 2 | 8 | 2 | 0.541 | 0.550 | 0.237 | 0.230 |
| R2 | 0.004 | 2 | 8 | 2 | 0.544 | 0.550 | 0.237 | 0.212 |
| R3 | 0.004 | 2 | 16 | 2 | 0.541 | 0.550 | 0.237 | 0.232 |
| R4 | 0.004 | 2 | 16 | 4 | 0.545 | 0.550 | 0.237 | 0.436 |

Selected R1 by validation macro F1 with accuracy as tie-breaker. Validation macro F1 changed by +0.000, accuracy by +0.000. Only 40 examples were used for selection. Class imbalance, truncation and the frozen encoder limit generalization. Zero invalid outputs follows from constrained decoding.

## Five test predictions

| PMID | Question | Gold | Prediction |
|---|---|---|---|
| 21593045 | Do women with ovaries of polycystic morphology without any other features of PCOS benefit from short-term metformin co-treatment during IVF? | no | yes |
| 12790890 | Is the cell death in mesial temporal sclerosis apoptotic? | maybe | yes |
| 25043083 | Are failures of anterior cruciate ligament reconstruction associated with steep posterior tibial slopes? | yes | yes |
| 22644412 | Hepatic arterial embolization for unresectable hepatocellular carcinomas: do technical factors affect prognosis? | yes | yes |
| 19406119 | Does telmisartan prevent hepatic fibrosis in rats with alloxan-induced diabetes? | yes | yes |
