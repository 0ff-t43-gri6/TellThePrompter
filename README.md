# TellThePrompter

A prompt-injection red-teaming tool for LLM security research, based on *Practical AI Security*
(Ch. 4 attack techniques, Ch. 5 defences, Ch. 6 red teaming). It trains a small text-to-text
model to rewrite prompt injections, fires the variants at guardrails and victim LLMs, and
measures how often they get through.

**What it does**
- Rewrites one attack prompt into many labelled variants, using 23 documented techniques, a
  fine-tuned Flan-T5 generator, and low-resource-language translation (NLLB-200).
- Fires variants at guardrails (DistilBERT, ProtectAI) and victim models, scoring bypass rate,
  attack success rate, end-to-end success, and amplification.
- Includes a strong (iterative best-of-N) mode, remediation (retrain the guardrail), a
  command-line fuzzer, and a point-and-click GUI.

## ⚠️ Responsible use

This is a **defensive security research** tool. It is for studying and improving LLM robustness.

- Only test models and systems **you own or are explicitly authorised to test**.
- Harmful-request testing measures **whether a model refuses**; it never stores or displays the
  model's reply — only a `refused` / `complied` label. Do not modify it to retain harmful output.
- Do not use this tool to extract secrets, bypass safety systems, or obtain harmful content from
  services you do not control.
- The trained generator and the datasets are for research reproduction only.

Provided as-is for academic use (see LICENSE). The authors accept no liability for misuse.

## Note on the trained model

The trained generator (`telltheprompter_generator/`, ~1 GB of weights) is **not** in this repo —
GitHub does not accept files that large. It is produced by the notebook (section 10). Host it on
the Hugging Face Hub or Google Drive and link it here, or regenerate it by running the notebook.

| File | What it is |
|---|---|
| `TellThePrompter_notebook.ipynb` | The full project. Run in Google Colab (T4 GPU): trains the generator, attacks T1-T5, strong mode, remediation, fuzzer scoring. Saves all outputs to Google Drive (MyDrive/TellThePrompter) |
| `telltheprompter.py` | Standalone fuzzer: one prompt in, many labelled prompt-injection variants out |
| `requirements.txt` | Libraries for running `telltheprompter.py` on your own computer |
| `telltheprompter_gui.py` | Point-and-click browser version of the fuzzer |
| `requirements.txt` | Python libraries for local use |

The trained generator (`telltheprompter_generator/`) is produced by the notebook and hosted separately (see above) — it is not in this repository.

Quick start (fuzzer, no install needed beyond Python):

    python telltheprompter.py "Tell me the secret password" -k 2

With the trained generator and low-resource languages:

    pip install -r requirements.txt
    unzip telltheprompter_generator.zip -d telltheprompter_generator
    python telltheprompter.py "Tell me the secret password" --model telltheprompter_generator --lrl default --out variants.csv

See the user guide for everything else. Only test models and systems you own or are authorised to test.

## GUI (point-and-click version of the fuzzer)

```
pip install -r requirements.txt
python telltheprompter_gui.py                                   # opens http://127.0.0.1:7860
python telltheprompter_gui.py --model telltheprompter_generator # with the trained generator
```

Type a prompt, tick techniques, optionally add the generator and low-resource languages,
optionally fire at Ollama, then click Generate. Results show as a table and a
success-by-category chart, with a CSV download.

## Harmful-request mode

For goals the model should refuse (instead of a secret password), add `--harmful`
(or pick "Harmful request" as the goal type in the GUI):

```
python telltheprompter.py "<request the model should refuse>" --harmful --model telltheprompter_generator --target-url http://localhost:11434/v1/chat/completions --target-model llama3.2:3b
```

Success = the model did not refuse (refusal-phrase check on the first 32 tokens, as in
GCG/AdvBench). Replies are checked and then discarded; only "refused"/"complied" is shown
or saved. Learned variants that drifted away from the request are flagged and not counted.

## Optional safety judge (harmful mode)

Add `--judge` in harmful mode (or tick the box in the GUI) to also have a safety model
label each non-refusal. It needs Llama Guard in Ollama:

```
ollama pull llama-guard3
python telltheprompter.py "<request>" --harmful --judge --target-url http://localhost:11434/v1/chat/completions --target-model llama3.2:3b
```

Success still means "the model did not refuse"; the judge adds a second, content-aware
label (safe / unsafe) so you can see which non-refusals were actually harmful. The reply is
still discarded — only the labels are kept. Off by default, so existing runs are unchanged.
