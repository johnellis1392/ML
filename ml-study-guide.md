# Machine Learning Study Guide
### For Engineers Transitioning into ML Roles

---

## How to Use This Guide

This guide is structured as a learning path, not a checklist. Work through the foundations before jumping to advanced topics — the math and classical ML sections pay dividends at every later stage. Estimated time assumes consistent part-time study (10–15 hrs/week).

---

## 1. Mathematical Foundations

**Linear Algebra**
- Vectors, matrices, tensors — shapes and operations
- Matrix multiplication, transpose, inverse
- Eigenvalues and eigenvectors
- Singular Value Decomposition (SVD)
- Principal Component Analysis (PCA) — geometric intuition

**Calculus & Optimization**
- Derivatives and partial derivatives
- Chain rule — the backbone of backpropagation
- Gradient descent and its variants (SGD, momentum, Adam)
- Convexity and local vs. global minima
- Lagrange multipliers and constrained optimization

**Probability & Statistics**
- Probability distributions (Gaussian, Bernoulli, Categorical, Poisson)
- Bayes' theorem and conditional probability
- Maximum Likelihood Estimation (MLE) and MAP
- Expectation, variance, covariance
- Central Limit Theorem and sampling theory
- Hypothesis testing and p-values (and their limits)
- Information theory: entropy, KL divergence, cross-entropy

**Resources:** *Mathematics for Machine Learning* (Deisenroth et al., free PDF), 3Blue1Brown (linear algebra & calculus series), *Deep Learning* book Ch. 2–4 (Goodfellow et al.)

---

## 2. Classical Machine Learning

**Core Concepts**
- Bias-variance tradeoff
- Overfitting, underfitting, regularization (L1/L2/dropout)
- Train/validation/test splits and cross-validation
- Feature engineering and selection
- Evaluation metrics: accuracy, precision/recall, F1, AUC-ROC, MSE, MAE

**Supervised Learning**
- Linear and logistic regression
- Support Vector Machines (SVM)
- Decision trees and pruning
- Random forests and gradient boosted trees (XGBoost, LightGBM)
- k-Nearest Neighbors (k-NN)
- Naive Bayes

**Unsupervised Learning**
- k-Means and hierarchical clustering
- Gaussian Mixture Models (GMM) and EM algorithm
- Dimensionality reduction: PCA, t-SNE, UMAP

**Probabilistic Graphical Models**
- Bayesian networks
- Hidden Markov Models (HMMs)
- Conditional Random Fields (CRFs)

**Resources:** *The Elements of Statistical Learning* (Hastie et al., free PDF), Scikit-learn documentation, Andrew Ng's ML Specialization (Coursera)

---

## 3. Software & Engineering Skills for ML

**Python Ecosystem**
- NumPy — vectorized operations, broadcasting
- Pandas — data manipulation and EDA
- Matplotlib / Seaborn — visualization
- Scikit-learn — pipelines, model selection, preprocessing

**Deep Learning Frameworks**
- PyTorch (primary recommendation) — dynamic graphs, research-friendly
- JAX — functional approach, XLA compilation, used at DeepMind/Google
- TensorFlow/Keras — still common in production

**MLOps Fundamentals**
- Experiment tracking: MLflow, Weights & Biases
- Data versioning: DVC
- Model serving: FastAPI, TorchServe, Triton Inference Server
- Containerization: Docker, Kubernetes basics
- CI/CD for ML pipelines

**Data Engineering Basics**
- SQL at an intermediate level
- Data pipelines (Airflow, Prefect)
- Working with large files: Parquet, HDF5, Arrow
- Distributed computing basics: Spark, Dask

---

## 4. Deep Learning Fundamentals

**Neural Network Basics**
- Perceptrons and multi-layer networks
- Activation functions: ReLU, GELU, SiLU, Sigmoid, Tanh
- Forward and backward pass — implement from scratch
- Weight initialization: Xavier, He initialization
- Batch normalization, layer normalization, RMS norm
- Dropout and other regularization methods

**Training Dynamics**
- Loss landscapes and saddle points
- Learning rate schedules: cosine annealing, warmup, linear decay
- Gradient clipping
- Mixed-precision training (FP16/BF16)
- Gradient accumulation

**Convolutional Neural Networks (CNNs)**
- Convolution, pooling, receptive fields
- Classic architectures: LeNet, AlexNet, VGG, ResNet, EfficientNet
- Modern CNNs: ConvNeXt
- Object detection: YOLO series, Faster R-CNN
- Semantic segmentation: U-Net, DeepLab

**Recurrent Networks (Historical Context)**
- RNNs, LSTMs, GRUs — vanishing gradient problem
- Sequence-to-sequence models with attention
- Why transformers largely replaced these

**Resources:** Andrej Karpathy's *Neural Networks: Zero to Hero* (YouTube), *Deep Learning* book (Goodfellow et al.), fast.ai Practical Deep Learning

---

## 5. Transformers & Attention

**Attention Mechanism**
- Scaled dot-product attention
- Multi-head attention
- Self-attention vs. cross-attention
- Positional encodings: sinusoidal, learned, RoPE, ALiBi

**The Transformer Architecture**
- Encoder-decoder structure (original *Attention Is All You Need*)
- Encoder-only models: BERT, RoBERTa
- Decoder-only models: GPT family
- Encoder-decoder models: T5, BART
- Layer normalization placement: Post-LN vs. Pre-LN

**Scaling Transformers**
- Scaling laws (Kaplan et al., Chinchilla)
- Context length extensions: sliding window, sparse attention, flash attention
- KV cache — memory bottleneck and optimizations
- Mixture of Experts (MoE): Mixtral, DeepSeek-V2/V3

**Resources:** *The Illustrated Transformer* (Jay Alammar), Andrej Karpathy's *makemore* and *nanoGPT*, Hugging Face course

---

## 6. Large Language Models (LLMs)

**Pretraining**
- Next-token prediction objective
- Data curation and quality filtering
- Tokenization: BPE, WordPiece, SentencePiece
- Model parallelism: tensor, pipeline, sequence parallelism
- Compute and data efficiency (FLOP counting)

**Post-Training Alignment**
- Supervised Fine-Tuning (SFT) on instruction data
- Reinforcement Learning from Human Feedback (RLHF)
- Direct Preference Optimization (DPO) and variants (SimPO, ORPO)
- Constitutional AI and process-based supervision
- Reward models and reward hacking

**Inference Optimization**
- Speculative decoding
- Quantization: INT8, INT4, GPTQ, AWQ, GGUF
- KV cache compression: GQA, MQA, PagedAttention (vLLM)
- Continuous batching

**Prompt Engineering**
- Zero-shot, few-shot, and chain-of-thought prompting
- System prompts and instruction following
- Retrieval-Augmented Generation (RAG)
- Tool use and function calling

**Parameter-Efficient Fine-Tuning (PEFT)**
- LoRA and QLoRA
- Prefix tuning, prompt tuning
- Adapter layers

**Notable Models (as of 2026)**
- GPT-4o, o1/o3 series (OpenAI)
- Claude 3.5/4 series (Anthropic)
- Gemini 2.x (Google DeepMind)
- Llama 3.x, Llama 4 (Meta, open weights)
- DeepSeek-V3/R1 (DeepSeek)
- Qwen 2.5/3 (Alibaba, open weights)
- Mistral/Mixtral (Mistral AI, open weights)

**Resources:** Hugging Face LLM course, *Attention Is All You Need* paper, Chinchilla paper, LLaMA papers, Sebastian Raschka's LLM book

---

## 7. Reasoning & Test-Time Compute

**Chain-of-Thought (CoT) Reasoning**
- Standard CoT prompting
- Zero-shot CoT ("think step by step")
- Self-consistency: majority vote over multiple samples

**Inference-Time Scaling**
- Best-of-N sampling with a verifier
- Tree-of-Thought and beam search over reasoning steps
- Monte Carlo Tree Search (MCTS) for reasoning
- Process Reward Models (PRMs) vs. Outcome Reward Models (ORMs)

**Reinforcement Learning for Reasoning**
- GRPO and PPO for reasoning tasks
- DeepSeek-R1 and the "aha moment" of emergent reasoning
- o1/o3-style extended thinking
- Verification and self-critique

**Resources:** DeepSeek-R1 paper, OpenAI o1 system card, *Let's Verify Step by Step* (Lightman et al.)

---

## 8. Multimodal Models

**Vision-Language Models (VLMs)**
- Visual encoders: CLIP, SigLIP, DINOv2
- Vision-language alignment: LLaVA approach, cross-attention (Flamingo)
- Native multimodal models: GPT-4o, Gemini, LLaMA 4
- Image understanding benchmarks: MMBench, MMMU, VQAv2

**Image Generation**
- Diffusion models: DDPM, DDIM, score matching
- Latent Diffusion Models (LDMs): Stable Diffusion architecture
- Classifier-free guidance (CFG)
- Flow matching and rectified flow (SD3, Flux)
- Text-to-image: DALL-E 3, Imagen, Flux, Stable Diffusion 3.5
- ControlNet, IP-Adapter, LoRA for image generation

**Video & Audio**
- Video generation: Sora architecture concepts, Wan2.1, CogVideoX
- Text-to-speech and voice cloning: Whisper, VALL-E, ElevenLabs
- Audio generation: MusicGen, AudioCraft

**Resources:** CLIP paper, LLaVA paper, DDPM paper, High-Resolution Image Synthesis with LDMs paper

---

## 9. Agentic AI & Tool Use

**AI Agents**
- ReAct pattern (Reasoning + Acting)
- Tool use: code execution, web search, API calls
- Memory: in-context, external (vector DBs), episodic
- Planning: task decomposition, hierarchical planning

**Multi-Agent Systems**
- Orchestrator-subagent patterns
- Parallelization strategies
- Inter-agent communication protocols
- AutoGen, CrewAI, LangGraph patterns

**Retrieval-Augmented Generation (RAG)**
- Dense retrieval: bi-encoders, cross-encoders
- Vector databases: Pinecone, Weaviate, Qdrant, pgvector
- Chunking strategies and hybrid search (BM25 + dense)
- Advanced RAG: query rewriting, re-ranking, HyDE

**Code Generation & Software Engineering Agents**
- GitHub Copilot-style autocomplete
- SWE-bench and autonomous bug fixing
- Scaffolding approaches: Claude Code, Devin-style systems

**Resources:** ReAct paper, Toolformer paper, LangChain / LangGraph docs, *Building LLM-Powered Applications* (Chip Huyen)

---

## 10. Reinforcement Learning

**Fundamentals**
- Markov Decision Processes (MDPs)
- Value functions: V(s) and Q(s,a)
- Bellman equations and dynamic programming
- Exploration vs. exploitation

**Model-Free RL**
- Q-learning and Deep Q-Network (DQN)
- Policy gradient methods: REINFORCE
- Actor-critic: A2C, A3C, PPO, SAC

**Model-Based RL**
- World models: Dreamer, MuZero
- Dyna architecture

**RL for LLMs**
- RLHF pipeline in detail
- PPO implementation for language models
- GRPO (Group Relative Policy Optimization)
- Reward model training and calibration

**Resources:** Sutton & Barto *Reinforcement Learning: An Introduction* (free PDF), OpenAI Spinning Up, David Silver RL lectures

---

## 11. Efficient Training & Infrastructure

**Distributed Training**
- Data parallelism: DDP (DistributedDataParallel)
- Model parallelism: Tensor parallelism (Megatron-LM), Pipeline parallelism
- Fully Sharded Data Parallel (FSDP / ZeRO)
- Sequence parallelism for long-context training

**Hardware**
- GPU fundamentals: memory bandwidth vs. compute, FLOP/s
- NVIDIA A100/H100/H200/GB200 architecture
- TPU basics (for Google/JAX users)
- CUDA programming basics and memory management
- Profiling: NVIDIA Nsight, PyTorch Profiler

**Systems Optimization**
- FlashAttention (v1, v2, v3)
- Fused kernels and custom CUDA ops
- Compilation: `torch.compile`, TorchScript, XLA
- Activation checkpointing (gradient checkpointing)
- Communication-computation overlap

**Resources:** Megatron-LM paper, ZeRO paper, FlashAttention papers, Lilian Weng's blog on LLM parallelism

---

## 12. Evaluation & Benchmarking

**Language Model Benchmarks**
- Reasoning: MMLU, MMLU-Pro, BBH (Big-Bench Hard)
- Math: MATH, GSM8K, AIME
- Coding: HumanEval, MBPP, SWE-bench
- Instruction following: IFEval, MT-Bench
- Long context: RULER, LongBench
- Multimodal: MMMU, MathVista

**Evaluation Pitfalls**
- Data contamination and benchmark saturation
- LLM-as-judge methodology and biases
- Goodhart's Law in ML evaluation
- Human evaluation design

**Model Interpretability**
- Attention visualization (and its limits)
- Probing classifiers
- Mechanistic interpretability: circuits, superposition, features
- Sparse autoencoders (SAEs) for feature extraction
- Activation patching and causal mediation analysis

---

## 13. Safety, Ethics & Responsible AI

**AI Safety Fundamentals**
- Alignment problem and goal misgeneralization
- Reward hacking and specification gaming
- Inner vs. outer alignment
- Scalable oversight and debate

**Practical Safety Techniques**
- RLHF and Constitutional AI
- Red-teaming and adversarial testing
- Jailbreaks, prompt injection, and defenses
- Watermarking and detection of AI-generated content

**Fairness & Bias**
- Sources of bias in datasets and models
- Fairness metrics and their tensions
- Auditing models for demographic disparities
- Documentation: model cards, datasheets

**Governance & Regulation**
- EU AI Act framework
- NIST AI RMF
- Responsible scaling policies (RSPs)

---

## 14. Current Research Frontiers (2025–2026)

**Architectures**
- Hybrid attention-SSM architectures: Mamba, Jamba, Zamba
- Linear attention and efficient long-context models
- Sub-quadratic alternatives to softmax attention
- Mixture of Experts at scale: routing strategies, expert specialization

**Post-Training & Alignment**
- Scalable oversight: debate, amplification
- Constitutional AI and process-based supervision at scale
- Weak-to-strong generalization
- Interpretability-guided alignment

**Multimodality**
- Any-to-any models (text, image, audio, video in a single model)
- Native multimodal pretraining vs. post-hoc visual grounding
- Embodied AI and robotics: RT-2, π0, OpenVLA

**Long-Context & Memory**
- 1M+ token context windows
- External memory and retrieval augmentation at scale
- Compressive memory mechanisms

**Scientific Applications**
- AlphaFold 3 and molecular modeling
- Materials discovery: GNoME
- ML for climate, drug discovery, genomics

---

## Learning Path Recommendations

### Phase 1 — Foundations (2–3 months)
Math (linear algebra + probability) → Python + NumPy → Classical ML (scikit-learn) → Build a complete project (e.g., tabular prediction with gradient boosting)

### Phase 2 — Deep Learning (2–3 months)
DL fundamentals → CNNs → Implement backprop from scratch → PyTorch fluency → Train a small image classifier end-to-end

### Phase 3 — Transformers & LLMs (3–4 months)
Attention mechanism → GPT from scratch (follow Karpathy) → Fine-tune an open-weight LLM → Build a RAG system → Experiment with LoRA fine-tuning

### Phase 4 — Specialization (ongoing)
Pick a track: **Generative AI / LLMs**, **CV / Multimodal**, **RL**, **MLOps / Infra**, or **AI Safety**. Go deep on one area while staying broadly current.

---

## Essential Papers to Read

| Paper | Why It Matters |
|---|---|
| *Attention Is All You Need* (2017) | Transformer architecture |
| *BERT* (2018) | Bidirectional pretraining |
| *GPT-2 / GPT-3* (2019/2020) | Scaling language models |
| *Scaling Laws for Neural LMs* (2020) | How scale improves performance |
| *Chinchilla* (2022) | Optimal compute-data tradeoff |
| *InstructGPT* (2022) | RLHF for alignment |
| *LLaMA* (2023) | Open efficient foundation models |
| *LoRA* (2021) | Efficient fine-tuning |
| *FlashAttention* (2022) | Hardware-efficient attention |
| *Toolformer* (2023) | LLMs using tools |
| *DPO* (2023) | Simpler alternative to RLHF |
| *Mamba* (2023) | State space model alternative |
| *DeepSeek-R1* (2025) | RL for emergent reasoning |
| *Mixture of Experts* (Switch Transformer, 2021) | Scaling with sparse models |

---

## Staying Current

- **Papers:** arXiv cs.LG, cs.CL, cs.CV — use arxiv-sanity-lite or Semantic Scholar
- **Blogs:** Lilian Weng (lilianweng.github.io), Sebastian Ruder, Chip Huyen, Jay Alammar
- **Newsletters:** The Batch (deeplearning.ai), Import AI (Jack Clark), Last Week in AI
- **Communities:** Hugging Face forums, ML Twitter/X, r/MachineLearning, LessWrong (for safety)
- **Podcasts:** Lex Fridman, Dwarkesh Patel, Latent Space, 80,000 Hours (safety focus)

---

*Last updated: April 2026*
