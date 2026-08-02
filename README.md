# Mechanistic Interpretability of Large Language Models

*Reverse-Engineering Transformers: From the Residual Stream to Automated Circuit Discovery*

A complete course: 2 prerequisite refreshers plus 11 chapters, each with a textbook chapter, a runnable lab notebook, a quiz, and an exam, capped by a comprehensive final. All labs run on CPU against GPT-2 small (requirements: Python 3.10+, `torch`, `transformer_lens`, `einops`, `matplotlib`).

## Start here

1. **syllabus.pdf** - course description, unit objectives, 13-week pacing plan, assessment scheme.
2. **textbook.pdf** - the full textbook: front matter, Refreshers A and B, Chapters 1-11, glossary, references. Authored by Travis Lelle, TravisML.ai. Also available as **textbook.html**, a standalone single-file web edition with the same content, typeset math, and embedded fonts (open in any browser).
3. **labs/** - one Jupyter notebook per unit, in course order. Each is self-contained, asserts its own checkpoints, and finishes with troubleshooting, stretch goals, and cleanup.
4. **assessments/** - printable quiz (8 questions) and exam (16 questions) PDFs per unit, plus `final-exam.pdf` (32 questions).

## Recommended order per unit

Read the chapter in the textbook, complete the unit's lab, take the quiz (open notes), then the exam (closed book). Sit the final after Chapter 11.

## Course map

| Unit | Lab notebook | Assessments |
|---|---|---|
| Refresher A: Transformer Anatomy | labs/prereq-1-transformer-anatomy-lab.ipynb | assessments/prereq-1-transformer-anatomy-{quiz,exam}.pdf |
| Refresher B: Linear Algebra and Tooling | labs/prereq-2-linear-algebra-tooling-lab.ipynb | assessments/prereq-2-linear-algebra-tooling-{quiz,exam}.pdf |
| 1. Tracing the Residual Stream | labs/ch-01-residual-stream-lab.ipynb | assessments/ch-01-residual-stream-{quiz,exam}.pdf |
| 2. Logit Lens and DLA | labs/ch-02-logit-lens-dla-lab.ipynb | assessments/ch-02-logit-lens-dla-{quiz,exam}.pdf |
| 3. Attention Heads: QK/OV and SVD | labs/ch-03-attention-svd-lab.ipynb | assessments/ch-03-attention-svd-{quiz,exam}.pdf |
| 4. Activation Patching | labs/ch-04-activation-patching-lab.ipynb | assessments/ch-04-activation-patching-{quiz,exam}.pdf |
| 5. Attribution Patching and EAP | labs/ch-05-attribution-patching-eap-lab.ipynb | assessments/ch-05-attribution-patching-eap-{quiz,exam}.pdf |
| 6. Automated Circuit Discovery | labs/ch-06-circuit-discovery-lab.ipynb | assessments/ch-06-circuit-discovery-{quiz,exam}.pdf |
| 7. Probing and Subnetwork Probing | labs/ch-07-probing-subnetworks-lab.ipynb | assessments/ch-07-probing-subnetworks-{quiz,exam}.pdf |
| 8. Steering Vectors | labs/ch-08-steering-vectors-lab.ipynb | assessments/ch-08-steering-vectors-{quiz,exam}.pdf |
| 9. Model Editing (ROME, MEMIT) | labs/ch-09-model-editing-lab.ipynb | assessments/ch-09-model-editing-{quiz,exam}.pdf |
| 10. Superposition and SAE Training | labs/ch-10-sae-training-lab.ipynb | assessments/ch-10-sae-training-{quiz,exam}.pdf |
| 11. Frontier: Transcoders, Crosscoders, Attribution Graphs | labs/ch-11-frontier-lab.ipynb | assessments/ch-11-frontier-{quiz,exam}.pdf |
| Final | - | assessments/final-exam.pdf |

## Instructor materials (do not distribute to students)

- **assessments/answer-keys/** - answer keys with per-question explanations for every quiz, exam, and the final.

