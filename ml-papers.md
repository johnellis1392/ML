# Essential AI/ML Research Papers

A curated reading list spanning the history of deep learning through 2026. Organized by theme. Papers marked **[foundational]** are must-reads for anyone entering the field; **[modern]** marks papers from 2023 onward that define the current state of the art.

---

## Neural Network Foundations

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Learning Representations by Back-propagating Errors* | Rumelhart, Hinton, Williams | 1986 | Established backpropagation as a practical training algorithm |
| *Long Short-Term Memory* | Hochreiter, Schmidhuber | 1997 | Solved vanishing gradients; powered NLP for two decades **[foundational]** |
| *Gradient-Based Learning Applied to Document Recognition* (LeNet) | LeCun et al. | 1998 | First practical deep CNN; blueprint for convolutional architectures |
| *ImageNet Classification with Deep CNNs* (AlexNet) | Krizhevsky, Sutskever, Hinton | 2012 | Ignited the modern deep learning era **[foundational]** |
| *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* | Srivastava et al. | 2014 | The most widely used regularization technique |
| *Generative Adversarial Nets* (GAN) | Goodfellow et al. | 2014 | Introduced adversarial training; spawned an entire field |
| *Auto-Encoding Variational Bayes* (VAE) | Kingma, Welling | 2013 | Principled latent variable generative model |
| *Batch Normalization* | Ioffe, Szegedy | 2015 | Made training deep networks dramatically more stable |
| *Deep Residual Learning for Image Recognition* (ResNet) | He et al. | 2015 | Skip connections enabled 100+ layer networks **[foundational]** |
| *Adam: A Method for Stochastic Optimization* | Kingma, Ba | 2014 | Default optimizer for most deep learning work |

---

## Sequence Models & Attention

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Sequence to Sequence Learning with Neural Networks* | Sutskever, Vinyals, Le | 2014 | Introduced the encoder-decoder paradigm for seq2seq |
| *Neural Machine Translation by Jointly Learning to Align and Translate* | Bahdanau, Cho, Bengio | 2014 | First attention mechanism — predecessor to the transformer **[foundational]** |
| *Attention Is All You Need* | Vaswani et al. | 2017 | The transformer architecture **[foundational]** |

---

## Pretrained Language Models

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Improving Language Understanding by Generative Pre-training* (GPT) | Radford et al. | 2018 | Established autoregressive pretraining for language |
| *BERT: Pre-training of Deep Bidirectional Transformers* | Devlin et al. | 2018 | Bidirectional pretraining; dominated NLP benchmarks for years **[foundational]** |
| *Language Models are Unsupervised Multitask Learners* (GPT-2) | Radford et al. | 2019 | Showed LMs develop emergent capabilities with scale |
| *Exploring the Limits of Transfer Learning with T5* | Raffel et al. | 2019 | Unified NLP tasks as text-to-text; introduced C4 dataset |
| *Language Models are Few-Shot Learners* (GPT-3) | Brown et al. | 2020 | Demonstrated in-context learning at scale **[foundational]** |
| *RoBERTa: A Robustly Optimized BERT Approach* | Liu et al. | 2019 | Showed BERT was significantly undertrained |

---

## Scaling Laws & Efficiency

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Scaling Laws for Neural Language Models* | Kaplan et al. (OpenAI) | 2020 | Established power-law relationships between compute, data, and loss **[foundational]** |
| *Training Compute-Optimal Large Language Models* (Chinchilla) | Hoffmann et al. (DeepMind) | 2022 | Revised Kaplan's laws; showed most models were undertrained **[foundational]** |
| *LoRA: Low-Rank Adaptation of Large Language Models* | Hu et al. | 2021 | The dominant method for efficient fine-tuning **[foundational]** |
| *FlashAttention: Fast and Memory-Efficient Exact Attention* | Dao et al. | 2022 | Hardware-aware attention; 2–4x speedup, enabled longer contexts **[foundational]** |
| *FlashAttention-2* | Dao | 2023 | Further optimizations; standard in all serious training stacks |
| *FlashAttention-3* | Shah et al. | 2024 | Exploits H100-specific features; ~2x faster than FA-2 |
| *Switch Transformers: Scaling to Trillion Parameter Models* | Fedus et al. | 2021 | Demonstrated sparse MoE at scale with stable training |
| *GQA: Training Generalized Multi-Query Transformer Models* | Ainslie et al. | 2023 | Grouped-query attention; now standard for efficient inference |
| *QLoRA: Efficient Finetuning of Quantized LLMs* | Dettmers et al. | 2023 | 4-bit quantization + LoRA; made fine-tuning on consumer GPUs viable |

---

## Alignment & Instruction Following

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT) | Ouyang et al. (OpenAI) | 2022 | Introduced the RLHF pipeline for alignment **[foundational]** |
| *Constitutional AI: Harmlessness from AI Feedback* | Bai et al. (Anthropic) | 2022 | AI-generated feedback instead of human labels for alignment |
| *Direct Preference Optimization* (DPO) | Rafailov et al. | 2023 | Simpler RLHF alternative; widely adopted **[modern]** |
| *RLHF Workflow: From Reward Modeling to Online RLHF* | Dong et al. | 2024 | Practical guide to making RLHF work reliably **[modern]** |
| *Self-Play Fine-Tuning Converts Weak Language Models to Strong* (SPIN) | Chen et al. | 2024 | Iterative self-improvement without additional human data **[modern]** |
| *Weak-to-Strong Generalization* | Burns et al. (OpenAI) | 2023 | Can strong models be aligned by weaker supervisors? Scalable oversight **[modern]** |

---

## Open-Weight Foundation Models

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *LLaMA: Open and Efficient Foundation Language Models* | Touvron et al. (Meta) | 2023 | First high-quality open-weight model family **[foundational]** |
| *LLaMA 2: Open Foundation and Fine-Tuned Chat Models* | Touvron et al. (Meta) | 2023 | Added safety fine-tuning; set the open-source baseline |
| *LLaMA 3: The Llama 3 Herd of Models* | Meta AI | 2024 | Scaled data and training quality; competitive with frontier models **[modern]** |
| *Mixtral of Experts* | Jiang et al. (Mistral AI) | 2024 | Sparse MoE outperforming dense models at lower inference cost **[modern]** |
| *DeepSeek-V3 Technical Report* | DeepSeek AI | 2024 | 671B MoE trained for ~$6M; matched frontier proprietary models **[modern]** |
| *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL* | DeepSeek AI | 2025 | RL-driven emergent reasoning rivaling o1; fully open weights **[modern]** |
| *Qwen2.5 Technical Report* | Qwen Team (Alibaba) | 2024 | Dense open-weight models competitive across coding and reasoning **[modern]** |

---

## Reasoning & Chain of Thought

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* | Wei et al. (Google) | 2022 | Showed that prompting LLMs to think step-by-step unlocks reasoning **[foundational]** |
| *Large Language Models are Zero-Shot Reasoners* | Kojima et al. | 2022 | "Let's think step by step" — zero-shot CoT |
| *Self-Consistency Improves Chain of Thought Reasoning* | Wang et al. | 2022 | Majority voting over multiple CoT samples boosts accuracy |
| *Tree of Thoughts: Deliberate Problem Solving with LLMs* | Yao et al. | 2023 | Explicit tree search over reasoning steps **[modern]** |
| *Let's Verify Step by Step* | Lightman et al. (OpenAI) | 2023 | Process Reward Models (PRMs) beat outcome supervision **[modern]** |
| *Scaling LLM Test-Time Compute Optimally* | Snell et al. | 2024 | When to use best-of-N vs. iterative refinement at inference **[modern]** |
| *GRPO: Group Relative Policy Optimization* | Shao et al. (DeepSeek) | 2024 | RL algorithm used to train DeepSeek-R1's reasoning **[modern]** |

---

## Agents & Tool Use

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *ReAct: Synergizing Reasoning and Acting in Language Models* | Yao et al. | 2022 | The ReAct pattern: interleave reasoning and tool calls **[foundational]** |
| *Toolformer: Language Models Can Teach Themselves to Use Tools* | Schick et al. (Meta) | 2023 | Self-supervised learning to call APIs **[modern]** |
| *Gorilla: Large Language Model Connected with Massive APIs* | Patil et al. | 2023 | Fine-tuning for reliable API/tool invocation |
| *Cognitive Architectures for Language Agents* (CoALA) | Sumers et al. | 2023 | Taxonomy for memory and action in LLM agents **[modern]** |
| *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* | Jimenez et al. | 2023 | The standard benchmark for software engineering agents **[modern]** |
| *AgentBench: Evaluating LLMs as Agents* | Liu et al. | 2023 | Multi-domain benchmark for agentic capabilities |
| *Hyperagents* | Zhang et al. (Meta FAIR) | 2026 | Self-referential agents that improve their own improvement process; extends Darwin Gödel Machine **[modern]** |

---

## Multimodal Models

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Learning Transferable Visual Models from Natural Language Supervision* (CLIP) | Radford et al. (OpenAI) | 2021 | Contrastive vision-language pretraining; enabled zero-shot image understanding **[foundational]** |
| *DALL-E 2: Hierarchical Text-Conditional Image Generation* | Ramesh et al. (OpenAI) | 2022 | High-quality text-to-image with CLIP + diffusion |
| *High-Resolution Image Synthesis with Latent Diffusion Models* | Rombach et al. | 2022 | Stable Diffusion architecture; made image gen accessible **[foundational]** |
| *Flamingo: a Visual Language Model for Few-Shot Learning* | Alayrac et al. (DeepMind) | 2022 | Cross-attention fusion of visual and language streams |
| *LLaVA: Visual Instruction Tuning* | Liu et al. | 2023 | Simple, effective VLM by connecting CLIP to an LLM **[modern]** |
| *GPT-4 Technical Report* | OpenAI | 2023 | First frontier multimodal model; set benchmarks for VLMs |
| *Gemini: A Family of Highly Capable Multimodal Models* | Google DeepMind | 2023 | Native multimodal pretraining across text, image, audio, video |
| *InternVL: Scaling up Vision Foundation Models* | Chen et al. | 2024 | Open-weight VLM competitive with proprietary models **[modern]** |

---

## Diffusion & Generative Models

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Denoising Diffusion Probabilistic Models* (DDPM) | Ho, Jain, Abbeel | 2020 | Defined the modern diffusion model framework **[foundational]** |
| *Denoising Diffusion Implicit Models* (DDIM) | Song et al. | 2020 | Faster sampling without retraining |
| *Score-Based Generative Modeling through SDEs* | Song et al. | 2021 | Unified diffusion models under stochastic differential equations |
| *Classifier-Free Diffusion Guidance* | Ho, Salimans | 2022 | CFG — the standard way to condition diffusion models |
| *Flow Matching for Generative Modeling* | Lipman et al. (Meta) | 2022 | Simpler, more flexible alternative to diffusion; used in SD3 and Flux |
| *Scalable Diffusion Models with Transformers* (DiT) | Peebles, Xie | 2022 | Replaced U-Net backbone with transformers for diffusion **[modern]** |
| *Sora Technical Report* | OpenAI | 2024 | Video generation via spacetime patch diffusion **[modern]** |

---

## Alternative Architectures

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* | Gu, Dao | 2023 | State space model with sub-quadratic complexity; challenged transformer dominance **[modern]** |
| *Jamba: A Hybrid Transformer-Mamba Language Model* | AI21 Labs | 2024 | Hybrid attention + SSM architecture achieving best of both worlds **[modern]** |
| *xLSTM: Extended Long Short-Term Memory* | Beck et al. | 2024 | Revisiting recurrent architectures to compete with transformers |

---

## Reinforcement Learning

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Playing Atari with Deep Reinforcement Learning* (DQN) | Mnih et al. (DeepMind) | 2013 | First successful application of deep RL **[foundational]** |
| *Mastering the Game of Go with Deep Neural Networks* (AlphaGo) | Silver et al. (DeepMind) | 2016 | Surpassed human experts in Go; landmark moment for AI **[foundational]** |
| *Mastering Chess and Shogi by Self-Play with a General RL Algorithm* (AlphaZero) | Silver et al. | 2017 | Generalized AlphaGo to any two-player game via self-play |
| *Proximal Policy Optimization* (PPO) | Schulman et al. (OpenAI) | 2017 | Practical, stable policy gradient algorithm; standard in RLHF **[foundational]** |
| *Mastering Atari, Go, Chess, Shogi by Planning with a Learned Model* (MuZero) | Schrittwieser et al. | 2020 | Model-based RL without knowing the rules |

---

## Scientific Applications

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *Highly Accurate Protein Structure Prediction with AlphaFold* | Jumper et al. (DeepMind) | 2021 | Solved the 50-year-old protein folding problem **[foundational]** |
| *Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3* | Abramson et al. (Google DeepMind) | 2024 | Extended to DNA, RNA, ligands; generalized structural biology **[modern]** |
| *Scaling and evaluating sparse autoencoders* | Gao et al. (OpenAI) | 2024 | Key advance in mechanistic interpretability via SAEs **[modern]** |

---

## Interpretability & Safety

| Paper | Authors | Year | Why It Matters |
|---|---|---|---|
| *A Mathematical Framework for Transformer Circuits* | Elhage et al. (Anthropic) | 2021 | Formal foundation for mechanistic interpretability |
| *Toy Models of Superposition* | Elhage et al. (Anthropic) | 2022 | Why features are polysemantically encoded in model weights |
| *Towards Monosemanticity: Decomposing Language Models with Dictionary Learning* | Bricken et al. (Anthropic) | 2023 | Sparse autoencoders isolate interpretable features **[modern]** |
| *Representation Engineering: A Top-Down Approach to AI Transparency* | Zou et al. | 2023 | Linear representations of concepts in activation space |
| *Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training* | Hubinger et al. (Anthropic) | 2024 | Demonstrated that alignment techniques may not remove deceptive behavior **[modern]** |

---

## Reading Order Recommendation

If you're new to the field, read in roughly this order:

1. **AlexNet** → deep learning is real
2. **Attention Is All You Need** → the architecture everything runs on
3. **GPT-3** → what scale does to language models
4. **Scaling Laws** + **Chinchilla** → how to think about training compute
5. **InstructGPT** → how to turn a base model into an assistant
6. **LoRA** + **FlashAttention** → making it all practical
7. **LLaMA** → open-weight models change the landscape
8. **Chain-of-Thought** + **ReAct** → prompting as a research domain
9. **DeepSeek-R1** → RL unlocks reasoning
10. **Hyperagents** → self-improving AI systems

---

*Last updated: April 2026*
