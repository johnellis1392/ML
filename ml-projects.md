# AI/ML Projects

Hands-on projects ordered by complexity. Most are completable in a few hours to one day; a handful marked **[2–3 days]** are more involved but still scoped. Each project has a clear deliverable so you know when you're done.

---

## Fundamentals

### 1. Implement Gradient Descent from Scratch
Build a simple linear regression model using only NumPy — no ML libraries. Manually implement the loss function, compute gradients, and run the update loop. Plot the loss curve over iterations.

**Skills:** NumPy, calculus, optimization  
**Deliverable:** A script that fits a line to synthetic data and visualizes convergence.

---

### 2. Build a Neural Network from Scratch
Implement a feedforward neural network with at least one hidden layer using only NumPy. Write the forward pass, backpropagation, and weight updates by hand. Train it to classify the XOR problem or the sklearn `make_moons` dataset.

**Skills:** Backprop, activation functions, matrix ops  
**Deliverable:** A working NN class with `fit` and `predict` methods.

---

### 3. Decision Tree Classifier from Scratch
Implement a decision tree from scratch using recursive splitting, information gain (or Gini impurity), and a stopping criterion. Test it on the Iris dataset and compare against sklearn's implementation.

**Skills:** Recursion, information theory, tree structures  
**Deliverable:** A `DecisionTree` class that matches sklearn's output on toy data.

---

### 4. Classical ML Model Comparison
Use scikit-learn to benchmark 5+ models (logistic regression, random forest, SVM, XGBoost, k-NN) on a real dataset (e.g., UCI Heart Disease or Titanic). Tune hyperparameters with cross-validation and produce a comparison table with precision, recall, F1, and AUC.

**Skills:** scikit-learn pipelines, model selection, evaluation metrics  
**Deliverable:** A Jupyter notebook with a final leaderboard and interpretation.

---

### 5. K-Means Clustering Visualizer
Implement k-means from scratch and visualize each iteration step as an animation. Show centroid movement and cluster assignments converging. Add support for k-means++ initialization and compare stability vs. random init.

**Skills:** Unsupervised learning, NumPy, matplotlib animation  
**Deliverable:** An animated GIF or interactive plot showing convergence.

---

## Deep Learning

### 6. Micrograd — Scalar Autograd Engine
Follow Andrej Karpathy's *micrograd* tutorial to build a tiny autograd engine that operates on scalar values. Extend it to support at least one new operation (e.g., tanh, ReLU, or log). Train a small MLP on a toy dataset using your engine.

**Skills:** Automatic differentiation, computational graphs  
**Deliverable:** A working `Value` class with `.backward()` and a trained MLP.

---

### 7. CNN for Image Classification
Train a convolutional neural network on CIFAR-10 using PyTorch. Start with a simple 3-layer CNN, then add batch normalization, data augmentation, and a learning rate scheduler. Aim for >80% validation accuracy.

**Skills:** PyTorch, CNNs, training loops, augmentation  
**Deliverable:** A trained model checkpoint and a plot of train/val accuracy curves.

---

### 8. Transfer Learning with a Pretrained ResNet
Fine-tune a pretrained ResNet-50 (from `torchvision.models`) on a small custom dataset of your choice (e.g., a 5-class image dataset from Kaggle). Freeze early layers, replace the head, train for a few epochs. Compare against training from scratch.

**Skills:** Transfer learning, feature extraction, fine-tuning  
**Deliverable:** A comparison of accuracy vs. training time for frozen vs. unfrozen backbones.

---

### 9. Implement and Train a Character-Level Language Model
Build a bigram or small n-gram character-level language model from scratch, then extend it to a simple MLP language model (as in Karpathy's makemore series). Train on a small text corpus (names, Shakespeare excerpt) and sample new text.

**Skills:** Tokenization, embeddings, language modeling basics  
**Deliverable:** A model that generates plausible-looking names or text samples.

---

### 10. Variational Autoencoder (VAE)
Implement a VAE in PyTorch and train it on MNIST or CelebA. Visualize the 2D latent space (for MNIST), sample new images, and perform latent space interpolation between two inputs.

**Skills:** Generative models, reparameterization trick, KL divergence  
**Deliverable:** A grid of generated samples and an interpolation visualization.

---

## Transformers & Language Models

### 11. Transformer from Scratch
Implement the full transformer architecture (multi-head attention, positional encoding, feed-forward layers, encoder block) in PyTorch from the *Attention Is All You Need* paper. Train a small version on a sequence-to-sequence task (e.g., reversing a string or simple arithmetic).

**Skills:** Attention mechanism, transformer internals  
**Deliverable:** A working transformer that solves the chosen toy task with >95% accuracy.

---

### 12. GPT-2 from Scratch (nanoGPT)
Follow Karpathy's *nanoGPT* to build and train a small GPT-style model on a text corpus (Shakespeare, code, etc.). Generate samples, experiment with temperature and top-k sampling. Understand every line of the training loop.

**Skills:** Decoder-only transformers, language model training, sampling strategies  
**Deliverable:** A trained model that generates coherent continuations of prompts. **[2–3 days]**

---

### 13. Fine-Tune an LLM with LoRA
Use Hugging Face PEFT to fine-tune a small open-weight model (e.g., Qwen-2.5-1.5B or SmolLM2) on a custom instruction dataset using LoRA. Evaluate before/after on 20 hand-crafted prompts. Compare full fine-tuning cost vs. LoRA parameter count.

**Skills:** Hugging Face Transformers, PEFT, LoRA, instruction tuning  
**Deliverable:** A fine-tuned model adapter and a before/after evaluation table.

---

### 14. Build a RAG Pipeline
Build a retrieval-augmented generation system from scratch: chunk a set of documents, embed them with a sentence-transformer model, store in a vector database (FAISS or ChromaDB), retrieve relevant chunks at query time, and pass them to an LLM (API or local). Test on a small knowledge base (e.g., a few Wikipedia articles or a product manual).

**Skills:** Embeddings, vector search, prompt construction, LLM APIs  
**Deliverable:** A CLI or notebook where you can ask questions and get grounded answers with source citations.

---

### 15. Evaluate an LLM on a Custom Benchmark
Design a 50-question benchmark for a specific domain (e.g., Python debugging, medical triage, legal Q&A). Run 2–3 different models (via API or local) and score them. Build a simple LLM-as-judge scoring loop and compare against human labels for a subset.

**Skills:** Evaluation design, LLM APIs, prompt engineering, statistical analysis  
**Deliverable:** A benchmark dataset and leaderboard with analysis of failure modes.

---

## Multimodal & Generative

### 16. CLIP-Based Image Search Engine
Use a pretrained CLIP model to build a text-to-image search engine over a local image collection (100–1000 images). Embed all images once, store vectors, then retrieve the top-k most similar images for a text query. Build a simple web UI with Gradio or Streamlit.

**Skills:** CLIP, zero-shot embeddings, vector similarity, UI  
**Deliverable:** A running demo where typing "a dog at the beach" returns relevant images.

---

### 17. Fine-Tune a Diffusion Model with DreamBooth / LoRA
Fine-tune Stable Diffusion (or Flux) on 5–15 images of a specific subject (your face, a pet, a custom object) using DreamBooth or LoRA. Generate images of the subject in novel contexts. Document GPU memory and training time requirements.

**Skills:** Diffusion models, fine-tuning, PEFT for image generation  
**Deliverable:** A set of generated images showing the subject in varied styles/settings. **[2–3 days]**

---

### 18. Vision-Language Model Evaluation
Build an automated evaluation harness for a VLM (e.g., LLaVA, Qwen-VL, or InternVL via API). Run it on a slice of a visual QA benchmark (VQAv2 or MMStar). Log accuracy, error categories, and latency. Write a short analysis of where the model fails.

**Skills:** VLMs, evaluation pipelines, multimodal prompting  
**Deliverable:** A results CSV and a written error analysis.

---

## Agents & Agentic Systems

### 19. ReAct Agent with Tool Use
Build a ReAct-style agent from scratch (no framework) that reasons step-by-step and calls tools (e.g., a calculator, Wikipedia search, and a Python REPL). Feed the tool outputs back into the LLM context and iterate until it reaches a final answer. Test on multi-step math and factual questions.

**Skills:** Prompt engineering, tool use, agentic loops, parsing  
**Deliverable:** An agent that correctly solves 5+ multi-step problems requiring tool use.

---

### 20. Code-Writing and Self-Debugging Agent
Build an agent that takes a natural language problem description, writes Python code to solve it, executes the code in a sandbox, reads the error message if it fails, and retries up to N times. Evaluate on 20 LeetCode-easy or HackerRank problems.

**Skills:** Code generation, execution loops, error feedback, LLM APIs  
**Deliverable:** An agent with a pass-rate report across your test suite.

---

### 21. Multi-Agent Research Pipeline
Design a multi-agent system with at least three specialized roles: a **Planner** that decomposes a research question into subtasks, multiple **Researcher** agents that search the web and summarize sources in parallel, and a **Writer** agent that synthesizes a final report. Use LangGraph or implement the orchestration manually.

**Skills:** Multi-agent orchestration, parallelism, inter-agent communication  
**Deliverable:** A system that produces a 500-word researched report on any topic in under 2 minutes. **[2–3 days]**

---

### 22. Autonomous SWE Agent (Mini SWE-bench)
Build an agent that can read a GitHub-style issue description, navigate a codebase, write a fix, and run tests to verify the fix. Use a small, isolated test repo with 5–10 hand-crafted bugs. Measure pass rate and average number of LLM calls per fix.

**Skills:** Tool use, codebase navigation, agentic planning, testing  
**Deliverable:** A benchmark report showing fix rate and cost per issue. **[2–3 days]**

---

## Reinforcement Learning

### 23. Deep Q-Network (DQN) for CartPole
Implement DQN from scratch in PyTorch: replay buffer, target network, epsilon-greedy exploration, and the Bellman update. Train on CartPole-v1 until it solves it (average reward >475 over 100 episodes). Plot the reward curve.

**Skills:** RL fundamentals, DQN, PyTorch, gymnasium  
**Deliverable:** A trained agent that balances the pole, with a reward convergence plot.

---

### 24. RLHF Preference Model (Mini Pipeline)
Implement a simplified RLHF pipeline: (1) collect 200 pairs of LLM responses and label which is better, (2) train a small reward model (fine-tuned classifier) on the preferences, (3) use the reward model to score new responses and select the best of N. Visualize reward model calibration.

**Skills:** Preference data, reward model training, RLHF concepts  
**Deliverable:** A reward model with a calibration plot and a before/after quality comparison.

---

---

## Tips for Getting the Most Out of These Projects

- **Write before you read.** For the from-scratch projects, attempt the implementation before looking at reference code. Being stuck forces you to understand the concept rather than transcribe it.
- **Keep a lab notebook.** Document what you tried, what broke, and what you learned. This becomes invaluable during job interviews.
- **Publish your work.** Push to GitHub, write a short README, and optionally a blog post. Recruiters look at these.
- **Extend, don't just replicate.** Each project has obvious extensions — try at least one. An unexpected finding is more memorable than a clean reproduction.
- **Pick a throughline dataset.** Consider running several projects on the same domain (e.g., medical text, financial data, your own photos) so the projects compound into a portfolio story.
