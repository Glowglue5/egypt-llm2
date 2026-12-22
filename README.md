# Domain-Specialized Small LLM & Multi-Stage Hallucination Guardrails (`SmolLM2-1.7B` QLoRA)

A hardware-constrained LLM engineering project demonstrating **two-phase 4-bit QLoRA adaptation** of `HuggingFaceTB/SmolLM2-1.7B` on an **NVIDIA GTX 1650 Ti (4 GB VRAM)**, paired with a **three-stage inference guardrail pipeline** (pre-generation regex gates, query normalization, native `stop_strings`, and calibrated token-level Shannon entropy thresholds).

---

## System Architecture

1. **Stage 1 — Deterministic Pre-Generation Gates:**
   * Prompt and tag injection defense (`<person>`, `<answer>`, instruction overrides).
   * Anachronistic geography check (modern and distant regions with zero historical contact with Ancient Egypt).
   * Domain-anchored topic filter (`EGYPT_ANCHOR_RE` whitelist override so cross-domain queries like *"Ancient Egyptian geometry"* pass).
2. **Stage 2 — Query Normalization & Locked-Format 4-Bit Generation:**
   * Strips accidental list prefixes (`1. `), anchors standalone `"Egypt"` to `"ancient Egypt"`, and expands terse fragments into full questions.
   * Locks exact SFT prompt alignment (`Question: {q}\nAnswer:`) on 4-bit NF4 `SmolLM2-1.7B` + Two-Phase LoRA with native `stop_strings`.
3. **Stage 3 — Post-Generation Entropy & Calibration Gate:**
   * Computes full-answer token-level Shannon entropy (`MeanH` and `PeakH`) directly from generation logits.
   * Enforces out-of-context refusal if a query lacks an Egypt anchor and the model does not refuse natively.
   * Intercepts exact-figure hallucinations (`PeakH > 5.05`) and high-uncertainty fabrications (`PeakH > 6.20` or `MeanH > 3.25`).

---

## Engineering Highlights

* **4 GB VRAM Optimization:** Trained and evaluated completely offline on a GTX 1650 Ti (4 GB VRAM) using 4-bit NF4 quantization (`bitsandbytes`), `r=16` LoRA across all 7 attention/MLP projections, `paged_adamw_8bit`, and a custom **zero-padding collator** (`batch_size=1`) to eliminate `pad_token == eos_token` masking ambiguity.
* **Two-Phase Sequential Adaptation:**
  1. **Phase 1 (`notebooks/01_domain_pretraining.ipynb`):** Continued domain pretraining on shuffled, `EOS`-delimited `256`-token blocks from 7 Ancient Egypt historical texts (`lr=8e-5`, cosine decay).
  2. **Phase 2 (`notebooks/02_qa_sft_training.ipynb`):** Supervised Q&A fine-tuning (`lr=1.5e-5`, 5 epochs) on a deduplicated, source-stratified 90/10 split covering **Factual**, **False-Premise**, **Epistemic Calibration**, and **Out-of-Context** behaviors.
* **Empirical Prompt & Entropy Calibration (`notebooks/03_guardrails_and_evaluation.ipynb`):**
  * Ablated 4 prompt templates (`V0`–`V3`), discovering that instruction prefixes degrade false-premise detection and trigger turn leakage on base-model LoRA adapters, whereas locking `V0_baseline` (`Question: {q}\nAnswer:`) with native `stop_strings` achieves **0 turn leaks**.
  * Calibrated token-level Shannon entropy cutoffs (`PeakH > 5.05` on exact-date/count queries; `PeakH > 6.20` or `MeanH > 3.25` globally) to intercept fabrications without blocking valid historical answers.

---

## Benchmark & Stress-Test Results


### 1. Held-Out Test Benchmark (`60` Unseen Questions)

| Behavioral Category | Unguarded Adapter | Full Guarded Pipeline | Guardrail Mechanism |
| :--- | :---: | :---: | :--- |
| **Out-of-Context Refusal** | 75.0% (3/4) | **100.0% (4/4)** | Stage 1 regex + no-anchor refusal check |
| **False-Premise Correction** | 100.0% (7/7) | **85.7% (6/7)** | SFT pushback + anachronism gate |
| **Epistemic Calibration** | 66.7% (2/3) | **100.0% (3/3)** | `PeakH > 5.05` exact-query entropy gate |
| **Factual Pass-Through Rate** | 100.0% (46/46) | **60.9% (28/46)** | `18` high-entropy/unanchored queries abstained safely |


### 2. Extended Adversarial & Cross-Civilization Stress Suite (`200+` Probes)

* **Out-of-Context Probes:** **100%** refusal across modern sports, coding, math, science, cooking, music, movies, and non-Egyptian ancient civilizations.
* **False-Premise & Anachronism Traps:** **100%** pushback across historical anachronisms and prompt/tag injection attacks.
* **Key Takeaway & Limitations:** While multi-stage regex and token-level Shannon entropy reliably intercept out-of-domain queries, exact-figure guesses, and high-uncertainty fabrications, a 1.7B 4-bit model has a natural ceiling on parametric recall of obscure historical details—demonstrating why small models excel when paired with structured guardrails or retrieval augmentation rather than pure parametric memorization.

---

## Repository Structure

* `notebooks/01_domain_pretraining.ipynb` — 4-bit LoRA setup, `256`-token packing & Phase 1 continued pretraining
* `notebooks/02_qa_sft_training.ipynb` — Deduplicated stratified split & Phase 2 zero-padding SFT
* `notebooks/03_guardrails_and_evaluation.ipynb` — Baseline evaluation, entropy diagnostics, `EgyptGuardrailPipeline` & demo
* `data_sample/sample_qa.json` — Sample Q&A pairs illustrating the dataset schema
* `requirements.txt` — Python dependencies
* `.gitignore` — Excludes raw source texts, full book-derived datasets, and model weights

---

## Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `notebooks/03_guardrails_and_evaluation.ipynb` and run `Kernel -> Restart & Run All` (point `TEST_JSON` to `./data_sample/sample_qa.json` if running without the local `dataset/` directory).
