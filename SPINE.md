# SPINE: Mechanistic Interpretability of Large Language Models

Single source of truth for the course build. Every chapter subagent reads this file first.

## Course title and subtitle

**Mechanistic Interpretability of Large Language Models**
*Reverse-Engineering Transformers: From the Residual Stream to Automated Circuit Discovery*

## Target outcome

A student who completes this course moves from "I know what interpretability is" to being able to run a real mechanistic interpretability investigation end to end. Concretely, at the end the student can: load any GPT-style model in TransformerLens and instrument it with hooks; decompose model behavior into per-component contributions using direct logit attribution and the logit lens; localize behavior causally with activation patching and scale that localization with attribution patching and edge attribution patching; run and evaluate automated circuit discovery; analyze attention heads through their QK/OV weight matrices with SVD; train, evaluate, and interpret a sparse autoencoder on real model activations; construct steering vectors and apply them for controlled generation; perform a rank-one model edit (ROME-style) and articulate its failure modes; use linear and subnetwork probing to test what is represented where; and read current interpretability papers (transcoders, crosscoders, attribution graphs) critically, knowing which claims are causal and which are correlational. The student should be able to reproduce the core results of papers like the IOI circuit analysis and design their own follow-up experiments.

## Audience and tone rules

Audience: ML engineers, researchers, and advanced students comfortable with Python and basic deep learning, who want research-grade skill in LLM interpretability. Voice: precise, direct, technical but readable; explains why, not just what; worked examples over abstraction. Requester style constraints (apply verbatim to ALL materials): Do not use em-dashes anywhere. Be concise and direct; remove words that do not add meaning. When giving examples, avoid the generic AI format of posing a question and answering it with three bullet points; prefer prose and worked examples. No student-facing material may reference any individual, an AI, or how the course was generated.

## Deliverable scope (REDUCED, per course owner)

Produce ONLY: course scaffold (SPINE.md, syllabus.pdf, README.md), textbook.pdf (assembled from per-chapter HTML), one lab notebook per unit (.ipynb, executed), quiz PDFs, exam ("test") PDFs, the final exam PDF, and answer-key PDFs in assessments/answer-keys/. Do NOT produce slides, cheat sheets, narration scripts, or interactive quiz HTML. The manifest below overrides references/file-manifest.md.

## Prerequisites (refresher chapters, run before Chapter 1)

- **prereq-1-transformer-anatomy**: Transformer architecture seen the interpretability way: tokens and embeddings, the residual stream as the central object, attention heads as independent additive components, MLP blocks, LayerNorm, unembedding, weight tying. Why needed: every technique in the course is stated in terms of this decomposition. Depth: full mathematical walkthrough of a forward pass of GPT-2 small, with shapes. Learn-from-scratch links: Vaswani et al. 2017 "Attention Is All You Need"; Elhage et al. 2021 "A Mathematical Framework for Transformer Circuits" (transformer-circuits.pub); Karpathy's "Let's build GPT" video. Lab: coding (build a minimal GPT-2 forward pass and verify against TransformerLens).
- **prereq-2-linear-algebra-tooling**: Linear algebra for interpretability plus the tooling stack. Vector spaces, bases and change of basis, projections, inner products as similarity, rank, SVD and low-rank structure, why "directions in activation space" is the working ontology; einops notation; PyTorch hooks; TransformerLens conventions (HookedTransformer, ActivationCache, hook names). Why needed: the course manipulates activation tensors and weight matrices constantly. Depth: operational fluency, not proofs. Learn-from-scratch links: 3Blue1Brown "Essence of Linear Algebra"; Strang's Linear Algebra lectures; TransformerLens documentation (transformerlensorg.github.io). Lab: coding (einops drills, hook basics, cache exploration on GPT-2 small).

## Building blocks (numbered chapters)

Each unit: id, depends-on, summary, objectives, lab format (all labs are coding notebooks), key references.

### ch-01-residual-stream — Tracing the Residual Stream
Depends: prereqs. The residual stream as a communication channel: additive component decomposition, virtual weights, reading and writing subspaces, norm growth across layers, accumulated residual decomposition, per-layer contribution analysis, residual stream tracing of a single prompt end to end. Objectives: (1) decompose final residual state into embedding + per-head + per-MLP contributions and verify the sum reconstructs the model output; (2) trace how a specific token's representation evolves layer by layer; (3) compute and interpret cosine similarity and norm profiles across depth; (4) explain virtual weights and compute one head-to-head virtual weight matrix; (5) explain why LayerNorm complicates linear attribution and how folding LayerNorm mitigates it. References: Elhage et al. 2021 (Mathematical Framework); nostalgebraist 2020 (logit lens post, residual stream framing); TransformerLens docs.

### ch-02-logit-lens-dla — The Logit Lens and Direct Logit Attribution
Depends: ch-01. Projecting intermediate residual states through the unembedding (logit lens), its failure modes and the tuned lens fix, direct logit attribution (DLA) to heads/MLPs/neurons, logit difference as the standard metric, DLA on the IOI task. Objectives: (1) implement the logit lens and plot prediction trajectories across layers; (2) explain when and why the raw logit lens misleads and what the tuned lens changes; (3) implement DLA per component and per attention head with correct LayerNorm handling; (4) use logit difference between candidate completions as a metric and justify it; (5) attribute the IOI logit difference to individual heads and identify name-mover-like heads. References: nostalgebraist 2020; Belrose et al. 2023 (Tuned Lens, arXiv:2303.08112); Wang et al. 2022 (IOI, arXiv:2211.00593); Elhage et al. 2021.

### ch-03-attention-svd — Attention Heads as Linear Maps: QK/OV Circuits and SVD
Depends: ch-01, ch-02. Attention heads factored into QK (where to attend) and OV (what to move) circuits; W_QK and W_OV as low-rank bilinear/linear maps; SVD of W_OV and W_QK to map what a head reads and writes; interpreting singular vectors via the vocabulary (projecting through embedding/unembedding); eigenvalue analysis for copying heads; induction heads and composition (Q-, K-, V-composition); attention pattern analysis and its limits. Objectives: (1) compute W_QK and W_OV for any head and explain the factorization; (2) run SVD on a head's W_OV and interpret top singular directions through the unembedding; (3) detect copying heads via positive eigenvalue mass of W_OV projected to vocab space; (4) find induction heads on repeated random tokens and verify via prefix-matching score; (5) measure composition scores between heads. References: Elhage et al. 2021; Olsson et al. 2022 (In-context Learning and Induction Heads); Millidge & Black 2022 (SVD of transformer weights, AI Alignment Forum); Conmy et al. attention analysis practice.

### ch-04-activation-patching — Activation Patching and Causal Localization
Depends: ch-02. The core causal method: clean vs corrupted runs, denoising (restore clean into corrupted) vs noising (corrupt into clean) and why they answer different questions, choice of corruption (token swap vs Gaussian noise), patching residual stream positions, layers, heads; patching metrics (logit diff, KL); causal tracing (ROME-style) as patching with noised embeddings; the IOI circuit found by hand; pitfalls (backup heads, self-repair, metric choice). Objectives: (1) implement activation patching from scratch with hooks; (2) produce layer x position patching heatmaps and read them correctly; (3) distinguish denoising from noising and pick the right one for a claim; (4) patch per-head outputs to localize the IOI name movers; (5) articulate self-repair/backup-head phenomena and how they distort naive patching conclusions. References: Meng et al. 2022 (ROME causal tracing, arXiv:2202.05262); Wang et al. 2022 (IOI); Heimersheim & Nanda 2024 (How to use and interpret activation patching, arXiv:2404.15255); Zhang & Nanda 2023 (Towards Best Practices of Activation Patching, arXiv:2309.16042).

### ch-05-attribution-patching-eap — Attribution Patching and Edge Attribution Patching
Depends: ch-04. Scaling patching with gradients: attribution patching as a first-order Taylor approximation of activation patching; when the linear approximation fails (attention saturation, LayerNorm); node vs edge attribution; edge attribution patching (EAP) over the computational graph; EAP with integrated gradients (EAP-IG) and why it is more faithful; comparing EAP results to ground-truth activation patching. Objectives: (1) derive the attribution patching formula and implement it with backward hooks; (2) validate attribution estimates against true patching and characterize where they diverge; (3) define the edge-level computational graph of a transformer; (4) implement EAP scores for edges and rank IOI edges; (5) explain integrated gradients and the EAP-IG refinement. References: Nanda 2023 (Attribution Patching post); Syed et al. 2023 (Attribution Patching Outperforms Automated Circuit Discovery, arXiv:2310.10348); Hanna et al. 2024 (EAP-IG, "Have Faith in Faithfulness", arXiv:2403.17806); Kramar et al. 2024 (AtP*, arXiv:2403.00745).

### ch-06-circuit-discovery — Automated Circuit Discovery and Faithfulness
Depends: ch-05. From manual to automated: subnetwork/circuit formalism; ACDC greedy edge pruning with KL threshold; comparison of ACDC, EAP, and subnetwork probing on benchmarks; evaluating discovered circuits: faithfulness, completeness, minimality; ablation types (zero, mean, resample); known circuits as ground truth (IOI, Greater-Than, Docstring); limitations and gaming of faithfulness metrics. Objectives: (1) formalize a circuit as a subgraph and define faithfulness metrics precisely; (2) implement a simplified ACDC on a small model/task; (3) compare zero, mean, and resample ablation and justify a choice; (4) evaluate a candidate circuit for faithfulness and completeness; (5) critique automated discovery results and identify failure modes. References: Conmy et al. 2023 (ACDC, arXiv:2304.14997); Hanna et al. 2024; Syed et al. 2023; Miller et al. 2024 (faithfulness metrics critique, arXiv:2403.17806 family); Shi et al. 2024 (Hypothesis Testing the Circuit Hypothesis).

### ch-07-probing-subnetworks — Linear Probing and Subnetwork Probing
Depends: ch-01, ch-04. What is represented vs what is used: linear probes, probe accuracy vs causal relevance, selectivity controls, control tasks; the linear representation hypothesis; subnetwork probing: learning a differentiable mask over weights/heads to find a sparse subnetwork sufficient for a behavior; continuous relaxation (hard-concrete masks); probing vs patching as complementary evidence. Objectives: (1) train linear probes on residual activations for a syntactic/semantic property across layers; (2) design control tasks to detect probe overfitting; (3) implement a learnable head-mask subnetwork probe with an L0-style sparsity penalty; (4) compare the discovered subnetwork with patching-based localization; (5) state precisely why high probe accuracy does not imply causal use, with an experiment. References: Alain & Bengio 2016 (linear probes); Hewitt & Liang 2019 (control tasks); Cao et al. 2021 (Low-Complexity Probing / subnetwork probing, arXiv:2104.03514); Belinkov 2022 (probing survey); Elazar et al. 2021 (amnesic probing).

### ch-08-steering-vectors — Steering Vectors and Activation Engineering
Depends: ch-01, ch-07. Controlling models by adding directions: activation addition (ActAdd) from contrastive prompt pairs; contrastive activation addition (CAA) averaged over datasets; choosing layer and injection site; scaling coefficients and side effects; function vectors from in-context tasks; evaluating steering (behavioral shift vs capability damage); relation to the linear representation hypothesis; refusal directions and safety-relevant steering as a case study (conceptual). Objectives: (1) extract a steering vector from contrastive pairs and apply it during generation with hooks; (2) build a CAA-style vector from a small contrastive dataset and measure behavioral shift; (3) sweep layers and coefficients and characterize the steering/coherence tradeoff; (4) extract a function vector from ICL examples and apply it zero-shot; (5) design an evaluation that separates steering effect from general capability degradation. References: Turner et al. 2023 (ActAdd, arXiv:2308.10248); Rimsky et al. 2024 (CAA, arXiv:2312.06681); Todd et al. 2024 (Function Vectors, arXiv:2310.15213); Arditi et al. 2024 (refusal direction, arXiv:2406.11717).

### ch-09-model-editing — Model Editing: ROME, MEMIT, and Their Limits
Depends: ch-04. Editing stored knowledge: MLPs as key-value memories; causal tracing to locate factual recall; the ROME rank-one update derivation (least-squares insertion of a new key-value pair); MEMIT's multi-layer batched extension; evaluation (efficacy, paraphrase generalization, specificity/neighborhood); known problems: bleedover, disabled edits under paraphrase, ripple effects, editing vs knowing distinction. Objectives: (1) explain the key-value memory view of MLP layers with the associated math; (2) run causal tracing to select an edit layer; (3) implement a ROME-style rank-one edit on GPT-2 and verify the new fact; (4) measure specificity damage on neighboring facts; (5) summarize MEMIT's changes and why batched multi-layer editing scales better; (6) critique editing evaluations using ripple-effect findings. References: Meng et al. 2022 (ROME); Meng et al. 2023 (MEMIT, arXiv:2210.07229); Geva et al. 2021 (KV memories, arXiv:2012.14913); Cohen et al. 2023 (ripple effects, arXiv:2307.12976); Hase et al. 2023 (does localization inform editing, arXiv:2301.04213).

### ch-10-sae-training — Superposition and Sparse Autoencoder Training
Depends: ch-01, ch-07. Why neurons are polysemantic: superposition hypothesis, toy models of superposition; SAEs as sparse dictionary learning on activations: architecture, L1 vs TopK vs JumpReLU sparsity, training recipe (data, normalization, dead-feature resampling/auxiliary loss), evaluation (reconstruction/CE loss recovered, L0, feature interpretability, auto-interp), using SAELens and Neuronpedia; feature splitting; limitations (reconstruction errors, feature absorption, SAEs miss computation). Objectives: (1) reproduce a toy superposition result; (2) train an SAE on GPT-2 activations from scratch and monitor the sparsity/fidelity frontier; (3) evaluate the SAE with L0, loss recovered, and manual feature inspection; (4) find and interpret at least three monosemantic features via max-activating examples and logit weights; (5) explain TopK and JumpReLU variants and dead-feature mitigation; (6) state current critiques of SAEs honestly. References: Elhage et al. 2022 (Toy Models of Superposition); Bricken et al. 2023 (Towards Monosemanticity); Templeton et al. 2024 (Scaling Monosemanticity); Gao et al. 2024 (TopK SAEs, arXiv:2406.04093); Rajamanoharan et al. 2024 (JumpReLU, arXiv:2407.14435); SAELens docs.

### ch-11-frontier — Transcoders, Crosscoders, Attribution Graphs, and Open Problems
Depends: ch-05, ch-06, ch-10. The current frontier: transcoders (sparse replacements for MLP computation enabling input-invariant circuit analysis); cross-layer transcoders; crosscoders (shared dictionaries across layers/models, model diffing); attribution graphs and circuit tracing (feature-level causal graphs for single prompts, replacement models, error nodes); what held up and what did not; open problems: scalability, faithfulness, universality, dark matter of interpretability; how to enter the research community (venues, benchmarks, tooling). Objectives: (1) explain the transcoder objective and why it improves circuit tracing over SAEs; (2) describe crosscoders and one model-diffing use case; (3) walk through an attribution graph and identify features, edges, and error nodes; (4) train a small transcoder on one GPT-2 MLP and compare to an SAE on the same layer; (5) map three open problems to concrete research directions and current benchmarks (MIB, InterpBench). References: Dunefsky et al. 2024 (Transcoders, arXiv:2406.11944); Lindsey et al. 2024 (Sparse Crosscoders, transformer-circuits.pub); Ameisen et al. 2025 (Circuit Tracing / Attribution Graphs, transformer-circuits.pub); Lindsey et al. 2025 (On the Biology of a Large Language Model); Sharkey et al. 2025 (Open Problems in Mechanistic Interpretability, arXiv:2501.16496); Mueller et al. 2025 (MIB benchmark).

## Difficulty tiers

Foundational: prereqs, ch-01, ch-02. Intermediate: ch-03, ch-04, ch-07, ch-08. Advanced: ch-05, ch-06, ch-09, ch-10. Frontier: ch-11.

## Course-wide technical decisions

- Course is technical-with-coding. ALL labs are Jupyter notebooks (.ipynb), executed top to bottom in the build environment before being considered done.
- Reference model for all labs: **GPT-2 small (117M)** loaded via `transformer_lens.HookedTransformer.from_pretrained("gpt2")`, CPU, `torch.set_grad_enabled(False)` by default, grads enabled only where needed. Keep every notebook executable in under about 10 minutes on CPU: small batch sizes, short prompt sets, few training steps for SAE/masks/probes (hundreds, not thousands), tiny dictionary sizes for SAEs/transcoders (e.g., d_sae=1024 on d_model=768, small activation buffers).
- Environment preamble in every notebook: pip install cell (commented note that build env preinstalls), imports of torch, numpy, einops, matplotlib, transformer_lens; seed everything (torch.manual_seed(42), np.random.seed(42)).
- Labs may NOT depend on artifacts written by other chapters' labs. Self-contain everything.
- No em-dashes anywhere in any file. Define every domain acronym at first use per chapter, e.g. sparse autoencoder (SAE), direct logit attribution (DLA).
- Assessments: quiz = 8 multiple-choice questions, exam = 16 multiple-choice questions, final exam = 32 multiple-choice questions. All built with scripts/assessment_helpers.py assert_balanced (positions exactly even). PDFs rendered with the shared build/render_pdf.py (WeasyPrint). Answer keys are separate PDFs in assessments/answer-keys/ with per-question explanations.
- Chapter HTML uses the shared stylesheet build/textbook.css and the structural conventions of the frozen exemplar chapters/ch-01-residual-stream.html (same class names, same section ordering: objectives, terminology block, body sections, worked example, going deeper, summary, lab/assessment pointer).
- Textbook front matter, glossary, references, syllabus, final exam, README are produced by the orchestrator after all chapters exist.

## File-naming manifest (resolved, REDUCED SCOPE)

Output root: llm-mechanistic-interpretability/

Per unit {id} in [prereq-1-transformer-anatomy, prereq-2-linear-algebra-tooling, ch-01-residual-stream, ch-02-logit-lens-dla, ch-03-attention-svd, ch-04-activation-patching, ch-05-attribution-patching-eap, ch-06-circuit-discovery, ch-07-probing-subnetworks, ch-08-steering-vectors, ch-09-model-editing, ch-10-sae-training, ch-11-frontier]:

```
chapters/{id}.html
labs/{id}-lab.ipynb            (executed, all assertions passing)
assessments/{id}-quiz.pdf
assessments/{id}-exam.pdf
assessments/answer-keys/{id}-quiz-ANSWER-KEY.pdf
assessments/answer-keys/{id}-exam-ANSWER-KEY.pdf
```

Cross-course files:

```
SPINE.md
syllabus.pdf
textbook.pdf
assessments/final-exam.pdf
assessments/answer-keys/final-exam-ANSWER-KEY.pdf
README.md
```

Explicitly excluded (do not create): slides/, cheat-sheets/, narration-scripts/, assessments/*.html.

## References (course-wide authoritative list)

- Elhage et al. 2021, A Mathematical Framework for Transformer Circuits, transformer-circuits.pub/2021/framework
- Olsson et al. 2022, In-context Learning and Induction Heads, transformer-circuits.pub
- Elhage et al. 2022, Toy Models of Superposition, transformer-circuits.pub
- Bricken et al. 2023, Towards Monosemanticity; Templeton et al. 2024, Scaling Monosemanticity, transformer-circuits.pub
- Ameisen et al. 2025, Circuit Tracing: Revealing Computational Graphs in Language Models; Lindsey et al. 2025, On the Biology of a Large Language Model, transformer-circuits.pub
- Wang et al. 2022, Interpretability in the Wild (IOI), arXiv:2211.00593
- Meng et al. 2022, Locating and Editing Factual Associations in GPT (ROME), arXiv:2202.05262; Meng et al. 2023, MEMIT, arXiv:2210.07229
- Conmy et al. 2023, Towards Automated Circuit Discovery (ACDC), arXiv:2304.14997
- Syed et al. 2023, Attribution Patching Outperforms Automated Circuit Discovery, arXiv:2310.10348
- Hanna et al. 2024, Have Faith in Faithfulness (EAP-IG), arXiv:2403.17806
- Kramar et al. 2024, AtP*, arXiv:2403.00745
- Heimersheim & Nanda 2024, How to Use and Interpret Activation Patching, arXiv:2404.15255
- Zhang & Nanda 2023, Towards Best Practices of Activation Patching, arXiv:2309.16042
- Cao et al. 2021, Low-Complexity Probing via Finding Subnetworks, arXiv:2104.03514
- Hewitt & Liang 2019, Designing and Interpreting Probes with Control Tasks, arXiv:1909.03368
- Turner et al. 2023, Activation Addition, arXiv:2308.10248; Rimsky et al. 2024, CAA, arXiv:2312.06681
- Todd et al. 2024, Function Vectors in Large Language Models, arXiv:2310.15213
- Arditi et al. 2024, Refusal in Language Models Is Mediated by a Single Direction, arXiv:2406.11717
- Gao et al. 2024, Scaling and Evaluating Sparse Autoencoders (TopK), arXiv:2406.04093
- Rajamanoharan et al. 2024, JumpReLU SAEs, arXiv:2407.14435
- Dunefsky et al. 2024, Transcoders Find Interpretable LLM Feature Circuits, arXiv:2406.11944
- Lindsey et al. 2024, Sparse Crosscoders for Cross-Layer Features and Model Diffing, transformer-circuits.pub
- Belrose et al. 2023, Eliciting Latent Predictions with the Tuned Lens, arXiv:2303.08112
- Sharkey et al. 2025, Open Problems in Mechanistic Interpretability, arXiv:2501.16496
- Nanda et al., TransformerLens documentation, transformerlensorg.github.io/TransformerLens
- Millidge & Black 2022, The Singular Value Decompositions of Transformer Weight Matrices are Highly Interpretable, AI Alignment Forum
- ARENA curriculum (arena.education) and Neuronpedia (neuronpedia.org) as ongoing practice resources
