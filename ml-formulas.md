# ML/AI Formula Reference

All common formulas used in machine learning and AI. Math uses standard LaTeX notation.

---

## 1. Linear Algebra

**Dot product**
$$\mathbf{a} \cdot \mathbf{b} = \sum_{i} a_i b_i = \|\mathbf{a}\|\|\mathbf{b}\|\cos\theta$$

**Matrix multiplication** — $(AB)_{ij} = \sum_k A_{ik} B_{kj}$

**Transpose** — $(AB)^\top = B^\top A^\top$

**Matrix inverse** — $AA^{-1} = I$, exists iff $\det(A) \neq 0$

**Quadratic form** — $\mathbf{x}^\top A \mathbf{x} = \sum_{i,j} x_i A_{ij} x_j$

**Frobenius norm** — $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\text{tr}(A^\top A)}$

**Eigendecomposition** — $A = Q \Lambda Q^{-1}$, where columns of $Q$ are eigenvectors, $\Lambda = \text{diag}(\lambda_1, \ldots, \lambda_n)$

**SVD** — $A = U \Sigma V^\top$, $U \in \mathbb{R}^{m \times m}$, $\Sigma \in \mathbb{R}^{m \times n}$, $V \in \mathbb{R}^{n \times n}$

**Trace** — $\text{tr}(AB) = \text{tr}(BA)$, $\text{tr}(A) = \sum_i \lambda_i$

**Determinant of 2×2** — $\det\begin{pmatrix}a&b\\c&d\end{pmatrix} = ad - bc$

**Sherman-Morrison-Woodbury** — $(A + UCV)^{-1} = A^{-1} - A^{-1}U(C^{-1} + VA^{-1}U)^{-1}VA^{-1}$

---

## 2. Calculus & Optimization

**Chain rule** — $\frac{\partial \ell}{\partial w} = \frac{\partial \ell}{\partial z}\frac{\partial z}{\partial w}$

**Gradient of quadratic** — $\nabla_\mathbf{x}(\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\mathbf{x}$; if $A$ symmetric: $2A\mathbf{x}$

**Gradient of linear** — $\nabla_\mathbf{x}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$

**Jacobian** — $J_{ij} = \frac{\partial f_i}{\partial x_j}$

**Hessian** — $H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$

**Taylor expansion (2nd order)** — $f(\mathbf{x} + \delta) \approx f(\mathbf{x}) + \nabla f^\top \delta + \frac{1}{2}\delta^\top H \delta$

**Gradient descent**
$$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)$$

**Stochastic gradient descent (SGD with momentum)**
$$v_{t+1} = \beta v_t + \nabla_\theta \mathcal{L}$$
$$\theta_{t+1} = \theta_t - \eta v_{t+1}$$

**RMSProp**
$$v_{t+1} = \beta v_t + (1-\beta)(\nabla_\theta \mathcal{L})^2$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{v_{t+1}} + \epsilon} \nabla_\theta \mathcal{L}$$

**Adam**
$$m_{t+1} = \beta_1 m_t + (1-\beta_1) g_t$$
$$v_{t+1} = \beta_2 v_t + (1-\beta_2) g_t^2$$
$$\hat{m} = \frac{m_{t+1}}{1-\beta_1^{t+1}}, \quad \hat{v} = \frac{v_{t+1}}{1-\beta_2^{t+1}}$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}} + \epsilon}\hat{m}$$

Defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$

**AdaGrad**
$$G_{t+1} = G_t + g_t^2, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_{t+1}} + \epsilon} g_t$$

**Newton's method**
$$\theta_{t+1} = \theta_t - H^{-1} \nabla_\theta \mathcal{L}$$

**Lagrangian (constrained optimization)**
$$\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x})$$

---

## 3. Probability & Statistics

**Sum rule** — $P(X) = \sum_Y P(X, Y)$

**Product rule** — $P(X, Y) = P(X \mid Y)\,P(Y)$

**Bayes' theorem**
$$P(\theta \mid \mathcal{D}) = \frac{P(\mathcal{D} \mid \theta)\,P(\theta)}{P(\mathcal{D})} = \frac{\text{likelihood} \times \text{prior}}{\text{evidence}}$$

**Law of total probability** — $P(X) = \sum_z P(X \mid Z=z)\,P(Z=z)$

**Conditional independence** — $X \perp Y \mid Z \iff P(X,Y\mid Z) = P(X\mid Z)P(Y\mid Z)$

**Expectation** — $\mathbb{E}[X] = \sum_x x\,P(x)$ or $\int x\,p(x)\,dx$

**Variance** — $\text{Var}(X) = \mathbb{E}[X^2] - \mathbb{E}[X]^2$

**Covariance** — $\text{Cov}(X,Y) = \mathbb{E}[(X-\mu_X)(Y-\mu_Y)]$

**Covariance matrix** — $\Sigma_{ij} = \text{Cov}(X_i, X_j)$

**Pearson correlation** — $\rho_{XY} = \frac{\text{Cov}(X,Y)}{\sigma_X \sigma_Y}$

**MLE**
$$\hat{\theta}_{\text{MLE}} = \arg\max_\theta \prod_{i=1}^N p(x_i \mid \theta) = \arg\max_\theta \sum_{i=1}^N \log p(x_i \mid \theta)$$

**MAP**
$$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \log p(\mathcal{D} \mid \theta) + \log p(\theta)$$

---

## 4. Probability Distributions

### 4.1 Discrete Distributions

**Bernoulli** — $X \in \{0, 1\}$
$$P(X=x \mid \mu) = \mu^x (1-\mu)^{1-x}, \quad \mathbb{E}[X] = \mu, \quad \text{Var}(X) = \mu(1-\mu)$$

**Binomial** — $X \in \{0, 1, \ldots, n\}$
$$P(X=k \mid n, p) = \binom{n}{k} p^k (1-p)^{n-k}$$
$$\mathbb{E}[X] = np, \quad \text{Var}(X) = np(1-p)$$

**Categorical** — $X \in \{1, \ldots, K\}$
$$P(X=k \mid \boldsymbol{\pi}) = \prod_{k=1}^K \pi_k^{\mathbb{1}[X=k]}, \quad \sum_{k=1}^K \pi_k = 1$$

**Multinomial** — counts $(n_1, \ldots, n_K)$ over $N$ trials
$$P(n_1,\ldots,n_K \mid N, \boldsymbol{\pi}) = \frac{N!}{n_1!\cdots n_K!}\prod_{k=1}^K \pi_k^{n_k}$$

**Poisson** — $X \in \{0, 1, 2, \ldots\}$
$$P(X=k \mid \lambda) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad \mathbb{E}[X] = \text{Var}(X) = \lambda$$

**Geometric** — number of trials until first success
$$P(X=k \mid p) = (1-p)^{k-1}p, \quad \mathbb{E}[X] = \frac{1}{p}$$

### 4.2 Continuous Distributions

**Uniform** — $X \sim \mathcal{U}(a, b)$
$$p(x) = \frac{1}{b-a} \mathbb{1}[a \le x \le b], \quad \mathbb{E}[X] = \frac{a+b}{2}, \quad \text{Var}(X) = \frac{(b-a)^2}{12}$$

**Gaussian (Normal)** — $X \sim \mathcal{N}(\mu, \sigma^2)$
$$p(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$
$$\mathbb{E}[X] = \mu, \quad \text{Var}(X) = \sigma^2$$

**Multivariate Gaussian** — $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$
$$p(\mathbf{x} \mid \boldsymbol{\mu}, \Sigma) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top \Sigma^{-1} (\mathbf{x}-\boldsymbol{\mu})\right)$$

**Exponential** — $X \sim \text{Exp}(\lambda)$
$$p(x \mid \lambda) = \lambda e^{-\lambda x}, \quad x \ge 0, \quad \mathbb{E}[X] = \frac{1}{\lambda}, \quad \text{Var}(X) = \frac{1}{\lambda^2}$$

**Gamma** — $X \sim \text{Gamma}(\alpha, \beta)$
$$p(x \mid \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha-1} e^{-\beta x}, \quad x > 0$$
$$\mathbb{E}[X] = \frac{\alpha}{\beta}, \quad \text{Var}(X) = \frac{\alpha}{\beta^2}$$

**Beta** — $X \sim \text{Beta}(\alpha, \beta)$, conjugate prior for Bernoulli/Binomial
$$p(x \mid \alpha, \beta) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}, \quad x \in [0,1]$$
$$B(\alpha,\beta) = \frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha+\beta)}, \quad \mathbb{E}[X] = \frac{\alpha}{\alpha+\beta}$$

**Dirichlet** — $\mathbf{x} \sim \text{Dir}(\boldsymbol{\alpha})$, conjugate prior for Categorical/Multinomial
$$p(\mathbf{x} \mid \boldsymbol{\alpha}) = \frac{\Gamma\!\left(\sum_k \alpha_k\right)}{\prod_k \Gamma(\alpha_k)} \prod_{k=1}^K x_k^{\alpha_k - 1}, \quad \sum_k x_k = 1$$
$$\mathbb{E}[x_k] = \frac{\alpha_k}{\sum_j \alpha_j}$$

**Student's t** — $X \sim t_\nu(\mu, \sigma^2)$
$$p(x \mid \nu, \mu, \sigma^2) = \frac{\Gamma\!\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\,\sigma\,\Gamma\!\left(\frac{\nu}{2}\right)}\left(1 + \frac{(x-\mu)^2}{\nu\sigma^2}\right)^{-\frac{\nu+1}{2}}$$

**Laplace** — $X \sim \text{Laplace}(\mu, b)$
$$p(x \mid \mu, b) = \frac{1}{2b}\exp\!\left(-\frac{|x-\mu|}{b}\right), \quad \mathbb{E}[X] = \mu, \quad \text{Var}(X) = 2b^2$$

**Log-Normal** — $\log X \sim \mathcal{N}(\mu, \sigma^2)$
$$p(x) = \frac{1}{x\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(\log x - \mu)^2}{2\sigma^2}\right), \quad \mathbb{E}[X] = e^{\mu + \sigma^2/2}$$

### 4.3 Conjugate Pairs Summary

| Likelihood | Prior | Posterior |
|---|---|---|
| Bernoulli / Binomial | Beta | Beta |
| Categorical / Multinomial | Dirichlet | Dirichlet |
| Gaussian (known $\sigma^2$) | Gaussian | Gaussian |
| Gaussian (known $\mu$) | Inverse-Gamma | Inverse-Gamma |
| Poisson | Gamma | Gamma |
| Exponential | Gamma | Gamma |

---

## 5. Information Theory

**Shannon entropy**
$$H(X) = -\sum_x P(x) \log P(x) = \mathbb{E}[-\log P(X)]$$

**Differential entropy (continuous)**
$$h(X) = -\int p(x) \log p(x)\,dx$$

**Joint entropy** — $H(X,Y) = -\sum_{x,y} P(x,y)\log P(x,y)$

**Conditional entropy** — $H(Y \mid X) = H(X,Y) - H(X)$

**Mutual information**
$$I(X;Y) = H(X) - H(X \mid Y) = \sum_{x,y} P(x,y)\log\frac{P(x,y)}{P(x)P(y)}$$

**KL divergence** (not symmetric)
$$D_{\text{KL}}(P \| Q) = \sum_x P(x)\log\frac{P(x)}{Q(x)} \ge 0$$

**Reverse KL** — $D_{\text{KL}}(Q \| P)$ (used in variational inference)

**Jensen-Shannon divergence** (symmetric)
$$D_{\text{JS}}(P \| Q) = \frac{1}{2}D_{\text{KL}}\!\left(P \Big\| \frac{P+Q}{2}\right) + \frac{1}{2}D_{\text{KL}}\!\left(Q \Big\| \frac{P+Q}{2}\right)$$

**Cross-entropy**
$$H(P, Q) = -\sum_x P(x)\log Q(x) = H(P) + D_{\text{KL}}(P \| Q)$$

**Perplexity**
$$\text{PPL} = e^{H(P,Q)} = 2^{H(P,Q)} \quad (\text{base-2 entropy})$$

For a language model over $N$ tokens: $\text{PPL} = \exp\!\left(-\frac{1}{N}\sum_{i=1}^N \log p(w_i \mid w_{<i})\right)$

**ELBO (Evidence Lower Bound)**
$$\log p(\mathbf{x}) \ge \mathbb{E}_{q(\mathbf{z}|\mathbf{x})}[\log p(\mathbf{x}|\mathbf{z})] - D_{\text{KL}}(q(\mathbf{z}|\mathbf{x}) \| p(\mathbf{z}))$$

---

## 6. Classifiers

### 6.1 Linear & Logistic Regression

**Linear regression prediction** — $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$

**MSE loss**
$$\mathcal{L} = \frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2$$

**Normal equation (closed form)**
$$\mathbf{w}^* = (X^\top X)^{-1} X^\top \mathbf{y}$$

**Ridge regression (L2)**
$$\mathbf{w}^* = (X^\top X + \lambda I)^{-1} X^\top \mathbf{y}$$

**Sigmoid function**
$$\sigma(z) = \frac{1}{1+e^{-z}}, \quad \sigma'(z) = \sigma(z)(1-\sigma(z))$$

**Logistic regression** — $P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$

**Binary cross-entropy loss**
$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^N \left[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right]$$

**Softmax (multiclass)**
$$P(y=k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^\top \mathbf{x}}}{\sum_{j=1}^K e^{\mathbf{w}_j^\top \mathbf{x}}}$$

**Categorical cross-entropy loss**
$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^N \sum_{k=1}^K y_{ik}\log \hat{p}_{ik}$$

**Log-sum-exp (numerically stable softmax)**
$$\log\sum_k e^{z_k} = m + \log\sum_k e^{z_k - m}, \quad m = \max_k z_k$$

### 6.2 Gaussian Discriminant Analysis (GDA)

Generative model: $p(y) = \text{Bernoulli}(\phi)$, $p(\mathbf{x} \mid y=k) = \mathcal{N}(\boldsymbol{\mu}_k, \Sigma)$

**Class-conditional likelihood**
$$p(\mathbf{x} \mid y=k) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_k)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol{\mu}_k)\right)$$

**Posterior (Bayes classifier)**
$$P(y=k \mid \mathbf{x}) = \frac{p(\mathbf{x} \mid y=k)\,P(y=k)}{\sum_j p(\mathbf{x} \mid y=j)\,P(y=j)}$$

**MLE parameters (LDA, shared $\Sigma$)**
$$\hat{\phi}_k = \frac{N_k}{N}, \quad \hat{\boldsymbol{\mu}}_k = \frac{1}{N_k}\sum_{i: y_i=k}\mathbf{x}_i$$
$$\hat{\Sigma} = \frac{1}{N}\sum_{k}\sum_{i: y_i=k}(\mathbf{x}_i - \hat{\boldsymbol{\mu}}_k)(\mathbf{x}_i - \hat{\boldsymbol{\mu}}_k)^\top$$

**QDA** — same but each class has its own $\Sigma_k$

**Linear decision boundary** (LDA) — the GDA posterior reduces to logistic regression when $\Sigma$ is shared:
$$\log\frac{P(y=1|\mathbf{x})}{P(y=0|\mathbf{x})} = \mathbf{w}^\top\mathbf{x} + c$$

### 6.3 Naive Bayes

Assumption: features are conditionally independent given the class.
$$P(y=k \mid \mathbf{x}) \propto P(y=k)\prod_{j=1}^d P(x_j \mid y=k)$$

**Gaussian Naive Bayes** — $P(x_j \mid y=k) = \mathcal{N}(\mu_{jk}, \sigma_{jk}^2)$

**Multinomial Naive Bayes** (text, word counts $n_j$)
$$P(\mathbf{x} \mid y=k) = \frac{(\sum_j n_j)!}{\prod_j n_j!}\prod_{j=1}^d \theta_{jk}^{n_j}$$

**Bernoulli Naive Bayes** — $P(x_j \mid y=k) = \theta_{jk}^{x_j}(1-\theta_{jk})^{1-x_j}$

**Laplace smoothing** (prevents zero probabilities)
$$\hat{\theta}_{jk} = \frac{N_{jk} + \alpha}{N_k + \alpha d}$$

### 6.4 Support Vector Machine (SVM)

**Hard-margin primal**
$$\min_{\mathbf{w},b} \frac{1}{2}\|\mathbf{w}\|^2 \quad \text{s.t.} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 \;\forall i$$

**Soft-margin primal**
$$\min_{\mathbf{w},b,\boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_i \xi_i \quad \text{s.t.} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 - \xi_i,\; \xi_i \ge 0$$

**Dual formulation**
$$\max_{\boldsymbol{\alpha}} \sum_i \alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j \mathbf{x}_i^\top \mathbf{x}_j \quad \text{s.t.} \quad 0 \le \alpha_i \le C,\; \sum_i \alpha_i y_i = 0$$

**Kernel trick** — replace $\mathbf{x}_i^\top \mathbf{x}_j$ with $k(\mathbf{x}_i, \mathbf{x}_j)$

**RBF kernel** — $k(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\frac{\|\mathbf{x}-\mathbf{x}'\|^2}{2\ell^2}\right)$

**Polynomial kernel** — $k(\mathbf{x}, \mathbf{x}') = (\mathbf{x}^\top\mathbf{x}' + c)^d$

**Hinge loss** — $\mathcal{L} = \frac{1}{N}\sum_i \max(0, 1 - y_i \hat{y}_i) + \lambda\|\mathbf{w}\|^2$

### 6.5 Decision Trees

**Information gain**
$$IG(D, f) = H(D) - \sum_{v} \frac{|D_v|}{|D|} H(D_v)$$

**Gini impurity**
$$G = 1 - \sum_{k=1}^K p_k^2$$

**Entropy of a node** — $H = -\sum_k p_k \log_2 p_k$

---

## 7. Unsupervised Learning & Hidden Variable Models

### 7.1 k-Means

**Objective**
$$\min_{\{c_k\},\{r_{ik}\}} \sum_{i=1}^N \sum_{k=1}^K r_{ik}\|\mathbf{x}_i - \mathbf{c}_k\|^2, \quad r_{ik} \in \{0,1\},\; \sum_k r_{ik}=1$$

**Assignment step** — $r_{ik} = \mathbb{1}\left[k = \arg\min_j \|\mathbf{x}_i - \mathbf{c}_j\|^2\right]$

**Update step** — $\mathbf{c}_k = \frac{\sum_i r_{ik}\mathbf{x}_i}{\sum_i r_{ik}}$

### 7.2 Gaussian Mixture Models (GMM)

**Model**
$$p(\mathbf{x}) = \sum_{k=1}^K \pi_k\,\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \Sigma_k), \quad \sum_k \pi_k = 1$$

**Complete-data log-likelihood**
$$\log p(\mathbf{X}, \mathbf{Z}) = \sum_{i=1}^N \sum_{k=1}^K z_{ik}\left[\log\pi_k + \log\mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \Sigma_k)\right]$$

**Responsibility (E-step)**
$$r_{ik} = P(z_i=k \mid \mathbf{x}_i) = \frac{\pi_k\,\mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \Sigma_k)}{\sum_j \pi_j\,\mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_j, \Sigma_j)}$$

**M-step updates**
$$N_k = \sum_i r_{ik}$$
$$\hat{\pi}_k = \frac{N_k}{N}$$
$$\hat{\boldsymbol{\mu}}_k = \frac{\sum_i r_{ik}\mathbf{x}_i}{N_k}$$
$$\hat{\Sigma}_k = \frac{\sum_i r_{ik}(\mathbf{x}_i - \hat{\boldsymbol{\mu}}_k)(\mathbf{x}_i - \hat{\boldsymbol{\mu}}_k)^\top}{N_k}$$

### 7.3 Expectation-Maximization (EM) Algorithm

General framework for latent variable models. Let $\mathbf{Z}$ be latent variables, $\boldsymbol{\theta}$ parameters.

**E-step** — compute the expected complete-data log-likelihood:
$$Q(\boldsymbol{\theta}, \boldsymbol{\theta}^{\text{old}}) = \mathbb{E}_{\mathbf{Z} \mid \mathbf{X}, \boldsymbol{\theta}^{\text{old}}}\left[\log p(\mathbf{X}, \mathbf{Z} \mid \boldsymbol{\theta})\right]$$

**M-step** — maximize:
$$\boldsymbol{\theta}^{\text{new}} = \arg\max_{\boldsymbol{\theta}} Q(\boldsymbol{\theta}, \boldsymbol{\theta}^{\text{old}})$$

**Guaranteed non-decrease**: $\log p(\mathbf{X} \mid \boldsymbol{\theta}^{\text{new}}) \ge \log p(\mathbf{X} \mid \boldsymbol{\theta}^{\text{old}})$

**ELBO decomposition**
$$\log p(\mathbf{X}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\text{KL}}(q(\mathbf{Z}) \| p(\mathbf{Z} \mid \mathbf{X}, \boldsymbol{\theta}))$$
$$\mathcal{L}(q, \boldsymbol{\theta}) = \sum_{\mathbf{Z}} q(\mathbf{Z})\log\frac{p(\mathbf{X}, \mathbf{Z} \mid \boldsymbol{\theta})}{q(\mathbf{Z})}$$

### 7.4 Hidden Markov Model (HMM)

**States** $z_t \in \{1,\ldots,K\}$, **observations** $\mathbf{x}_t$

**Initial distribution** — $\pi_k = P(z_1 = k)$

**Transition matrix** — $A_{jk} = P(z_t = k \mid z_{t-1} = j)$

**Emission** — $B_k(\mathbf{x}_t) = p(\mathbf{x}_t \mid z_t = k)$ (Gaussian or discrete)

**Joint distribution**
$$p(\mathbf{x}_{1:T}, \mathbf{z}_{1:T}) = \pi_{z_1} B_{z_1}(\mathbf{x}_1)\prod_{t=2}^T A_{z_{t-1}, z_t} B_{z_t}(\mathbf{x}_t)$$

**Forward variable** — $\alpha_t(k) = p(\mathbf{x}_{1:t}, z_t=k)$
$$\alpha_1(k) = \pi_k B_k(\mathbf{x}_1)$$
$$\alpha_t(k) = B_k(\mathbf{x}_t)\sum_j \alpha_{t-1}(j) A_{jk}$$

**Backward variable** — $\beta_t(k) = p(\mathbf{x}_{t+1:T} \mid z_t=k)$
$$\beta_T(k) = 1, \quad \beta_t(k) = \sum_j A_{kj} B_j(\mathbf{x}_{t+1})\beta_{t+1}(j)$$

**Smoothed marginal**
$$\gamma_t(k) = P(z_t=k \mid \mathbf{x}_{1:T}) = \frac{\alpha_t(k)\beta_t(k)}{\sum_j \alpha_t(j)\beta_t(j)}$$

**Pairwise marginal**
$$\xi_t(j,k) = P(z_{t-1}=j, z_t=k \mid \mathbf{x}_{1:T}) \propto \alpha_{t-1}(j)A_{jk}B_k(\mathbf{x}_t)\beta_t(k)$$

**Viterbi (most likely state sequence)**
$$\delta_t(k) = \max_{z_{1:t-1}} p(\mathbf{x}_{1:t}, z_{1:t-1}, z_t=k)$$
$$\delta_t(k) = B_k(\mathbf{x}_t)\max_j \delta_{t-1}(j) A_{jk}$$

**Baum-Welch M-step**
$$\hat{\pi}_k = \gamma_1(k), \quad \hat{A}_{jk} = \frac{\sum_{t=2}^T \xi_t(j,k)}{\sum_{t=2}^T \gamma_{t-1}(j)}, \quad \hat{\boldsymbol{\mu}}_k = \frac{\sum_t \gamma_t(k)\mathbf{x}_t}{\sum_t \gamma_t(k)}$$

### 7.5 Variational Autoencoder (VAE)

**Generative model** — $p(\mathbf{z}) = \mathcal{N}(0, I)$, $p_\theta(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\boldsymbol{\mu}_\theta(\mathbf{z}), \sigma^2 I)$

**Inference model (encoder)** — $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}), \text{diag}(\boldsymbol{\sigma}_\phi^2(\mathbf{x})))$

**ELBO (VAE objective)**
$$\mathcal{L}(\theta, \phi; \mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z}|\mathbf{x})}[\log p_\theta(\mathbf{x} \mid \mathbf{z})] - D_{\text{KL}}(q_\phi(\mathbf{z}|\mathbf{x}) \| p(\mathbf{z}))$$

**KL term (closed form for Gaussians)**
$$D_{\text{KL}}(\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2) \| \mathcal{N}(0,I)) = \frac{1}{2}\sum_j \left(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\right)$$

**Reparameterization trick**
$$\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$$

### 7.6 Principal Component Analysis (PCA)

**Covariance matrix** — $\hat{\Sigma} = \frac{1}{N}\sum_i (\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^\top$

**Eigendecomposition** — $\hat{\Sigma} = V \Lambda V^\top$

**Projection** — $\mathbf{z}_i = V_d^\top (\mathbf{x}_i - \bar{\mathbf{x}})$, where $V_d$ = top-$d$ eigenvectors

**Explained variance ratio** — $\frac{\sum_{j=1}^d \lambda_j}{\sum_{j=1}^p \lambda_j}$

**Probabilistic PCA (PPCA)**
$$\mathbf{x} = W\mathbf{z} + \boldsymbol{\mu} + \boldsymbol{\epsilon}, \quad \mathbf{z} \sim \mathcal{N}(0,I), \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0,\sigma^2 I)$$
$$p(\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu},\; WW^\top + \sigma^2 I)$$

---

## 8. Neural Networks

### 8.1 Activation Functions

**Sigmoid** — $\sigma(z) = \frac{1}{1+e^{-z}} \in (0,1)$, $\sigma'(z) = \sigma(z)(1-\sigma(z))$

**Tanh** — $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1,1)$, $\tanh'(z) = 1 - \tanh^2(z)$

**ReLU** — $\text{ReLU}(z) = \max(0, z)$, $\text{ReLU}'(z) = \mathbb{1}[z > 0]$

**Leaky ReLU** — $f(z) = \max(\alpha z, z)$, typically $\alpha = 0.01$

**ELU** — $f(z) = \begin{cases} z & z > 0 \\ \alpha(e^z - 1) & z \le 0 \end{cases}$

**GELU** — $\text{GELU}(z) = z\,\Phi(z) \approx 0.5z\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}(z + 0.044715z^3)\right)\right)$

**SiLU / Swish** — $f(z) = z \cdot \sigma(z)$

**Softplus** — $f(z) = \log(1 + e^z)$, smooth approximation of ReLU

### 8.2 Loss Functions

**Mean Squared Error (MSE)**
$$\mathcal{L} = \frac{1}{N}\sum_i (y_i - \hat{y}_i)^2$$

**Mean Absolute Error (MAE)**
$$\mathcal{L} = \frac{1}{N}\sum_i |y_i - \hat{y}_i|$$

**Huber loss** (combines MSE and MAE)
$$\mathcal{L}_\delta(y, \hat{y}) = \begin{cases} \frac{1}{2}(y-\hat{y})^2 & |y-\hat{y}| \le \delta \\ \delta\left(|y-\hat{y}| - \frac{\delta}{2}\right) & \text{otherwise} \end{cases}$$

**Binary cross-entropy**
$$\mathcal{L} = -\frac{1}{N}\sum_i \left[y_i \log\hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right]$$

**Categorical cross-entropy**
$$\mathcal{L} = -\frac{1}{N}\sum_i\sum_k y_{ik}\log\hat{p}_{ik}$$

**KL divergence loss** — $\mathcal{L} = D_{\text{KL}}(P \| Q) = \sum_x P(x)\log\frac{P(x)}{Q(x)}$

**Triplet loss**
$$\mathcal{L} = \max\!\left(0,\; \|f(a)-f(p)\|^2 - \|f(a)-f(n)\|^2 + m\right)$$
where $a$ = anchor, $p$ = positive, $n$ = negative, $m$ = margin

**Contrastive loss (SimCLR / NT-Xent)**
$$\mathcal{L}_{i,j} = -\log\frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau)}{\sum_{k \neq i}\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_k)/\tau)}$$

**Label smoothing**
$$\tilde{y}_k = (1-\epsilon)\,y_k + \frac{\epsilon}{K}$$

### 8.3 Backpropagation

For a network with layers $l = 1,\ldots,L$, pre-activation $\mathbf{z}^{(l)} = W^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}$, activation $\mathbf{a}^{(l)} = f(\mathbf{z}^{(l)})$:

**Error at output layer**
$$\boldsymbol{\delta}^{(L)} = \nabla_{\mathbf{a}^{(L)}} \mathcal{L} \odot f'(\mathbf{z}^{(L)})$$

**Backpropagation recurrence**
$$\boldsymbol{\delta}^{(l)} = \left(W^{(l+1)\top}\boldsymbol{\delta}^{(l+1)}\right) \odot f'(\mathbf{z}^{(l)})$$

**Gradients**
$$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)} \mathbf{a}^{(l-1)\top}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}$$

### 8.4 Normalization Layers

**Batch Normalization** — normalize over the batch dimension $(N)$
$$\hat{x}_i = \frac{x_i - \mu_\mathcal{B}}{\sqrt{\sigma_\mathcal{B}^2 + \epsilon}}, \quad y_i = \gamma \hat{x}_i + \beta$$
$$\mu_\mathcal{B} = \frac{1}{m}\sum_i x_i, \quad \sigma_\mathcal{B}^2 = \frac{1}{m}\sum_i (x_i - \mu_\mathcal{B})^2$$

**Layer Normalization** — normalize over feature dimension $(d)$, used in transformers
$$\hat{x} = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}}\,\gamma + \beta, \quad \mu = \frac{1}{d}\sum_j x_j,\quad \sigma^2 = \frac{1}{d}\sum_j (x_j - \mu)^2$$

**RMS Norm** — simplified layer norm without mean centering (used in LLaMA, GPT-NeoX)
$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})}\,\gamma, \quad \text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_j x_j^2 + \epsilon}$$

**Group Normalization** — normalize over groups of channels; batch-size independent

### 8.5 Regularization

**L2 (weight decay)**
$$\mathcal{L}_{\text{reg}} = \mathcal{L} + \frac{\lambda}{2}\|\mathbf{w}\|^2, \quad \nabla_\mathbf{w}\mathcal{L}_{\text{reg}} = \nabla_\mathbf{w}\mathcal{L} + \lambda\mathbf{w}$$

**L1 (Lasso)**
$$\mathcal{L}_{\text{reg}} = \mathcal{L} + \lambda\|\mathbf{w}\|_1$$

**Elastic net** — $\mathcal{L}_{\text{reg}} = \mathcal{L} + \lambda_1\|\mathbf{w}\|_1 + \lambda_2\|\mathbf{w}\|^2$

**Dropout** — during training, zero each activation independently with probability $p$; scale remaining by $\frac{1}{1-p}$ (inverted dropout)

### 8.6 Convolutional Layers

**Output size** — $\lfloor\frac{n + 2p - f}{s}\rfloor + 1$ where $n$ = input size, $f$ = filter size, $p$ = padding, $s$ = stride

**Parameter count** — $(f \times f \times C_{\text{in}} + 1) \times C_{\text{out}}$

**Receptive field** after $L$ conv layers with kernel $f$ and stride $1$: $r_L = 1 + L(f-1)$

**Depthwise separable convolution** — depthwise ($f \times f \times 1$ per channel) then pointwise ($1 \times 1 \times C$); reduces params by factor $\approx \frac{1}{C_{\text{out}}} + \frac{1}{f^2}$

---

## 9. Transformers & Attention

**Scaled dot-product attention**
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

**Multi-head attention**
$$\text{MHA}(Q,K,V) = \text{concat}(\text{head}_1,\ldots,\text{head}_h)W^O$$
$$\text{head}_i = \text{Attention}(QW_i^Q,\; KW_i^K,\; VW_i^V)$$
$$W_i^Q \in \mathbb{R}^{d_\text{model} \times d_k},\; d_k = d_\text{model}/h$$

**Sinusoidal positional encoding**
$$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \quad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

**Rotary Positional Embedding (RoPE)**
$$f_q(\mathbf{x}_m, m) = R^d_{\Theta, m}\,\mathbf{x}_m, \quad \text{where } R^d_{\Theta,m} \text{ rotates pairs of dimensions by } m\theta_i$$
$$\langle f_q(\mathbf{x}_m, m),\, f_k(\mathbf{x}_n, n)\rangle = g(\mathbf{x}_m, \mathbf{x}_n, m-n)$$

**Feed-forward block (transformer FFN)**
$$\text{FFN}(\mathbf{x}) = \max(0, \mathbf{x}W_1 + \mathbf{b}_1)W_2 + \mathbf{b}_2$$

**SwiGLU FFN** (used in LLaMA, PaLM)
$$\text{SwiGLU}(\mathbf{x}, W, V, W_2) = (\text{SiLU}(\mathbf{x}W) \odot \mathbf{x}V)W_2$$

**Attention FLOPs** — $\approx 4Nd^2 + 2N^2d$ per layer ($N$ = sequence length, $d$ = model dim)

**KV cache memory** — $2 \times N_{\text{layers}} \times N_{\text{heads}} \times d_{\text{head}} \times L \times \text{bytes}$ per token

**Causal mask** — set $A_{ij} = -\infty$ for $j > i$ before softmax

**Grouped-Query Attention (GQA)** — $G$ query heads share one KV head; reduces KV cache by factor $G$

---

## 10. Diffusion Models

**Forward process (noise schedule)**
$$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t;\, \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\, (1-\bar{\alpha}_t)I)$$
$$\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$$

**Reparameterized forward sample**
$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0,I)$$

**Reverse process**
$$p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1};\, \boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\, \sigma_t^2 I)$$

**DDPM training objective (simplified)**
$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\!\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|^2\right]$$

**Predicted mean**
$$\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}\!\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)$$

**Score function** — $\nabla_{\mathbf{x}}\log p(\mathbf{x}) \approx -\frac{\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{1-\bar{\alpha}_t}}$

**Classifier-free guidance (CFG)**
$$\tilde{\boldsymbol{\epsilon}}_\theta = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \emptyset) + w\!\left(\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \emptyset)\right)$$

**Flow matching (conditional)**
$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, p_t(\mathbf{x}|z)}\!\left[\|v_\theta(\mathbf{x}, t) - u_t(\mathbf{x} \mid z)\|^2\right]$$

**Rectified flow interpolation** — $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1$, target velocity $u_t = \mathbf{x}_1 - \mathbf{x}_0$

---

## 11. Reinforcement Learning

**Return (discounted)**
$$G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}, \quad \gamma \in [0,1)$$

**State value function**
$$V^\pi(s) = \mathbb{E}_\pi\!\left[G_t \mid S_t = s\right]$$

**Action value function**
$$Q^\pi(s, a) = \mathbb{E}_\pi\!\left[G_t \mid S_t = s, A_t = a\right]$$

**Advantage function**
$$A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$$

**Bellman expectation equation**
$$V^\pi(s) = \sum_a \pi(a|s)\sum_{s',r} p(s',r|s,a)\left[r + \gamma V^\pi(s')\right]$$

**Bellman optimality equation**
$$V^*(s) = \max_a \sum_{s',r} p(s',r|s,a)\left[r + \gamma V^*(s')\right]$$

**TD(0) update**
$$V(S_t) \leftarrow V(S_t) + \alpha\left[R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\right]$$

**Q-learning (off-policy TD)**
$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\left[R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)\right]$$

**Policy gradient theorem (REINFORCE)**
$$\nabla_\theta J(\theta) = \mathbb{E}_\pi\!\left[G_t \nabla_\theta \log \pi_\theta(A_t \mid S_t)\right]$$

**Actor-critic gradient**
$$\nabla_\theta J(\theta) = \mathbb{E}\!\left[A^\pi(s,a)\nabla_\theta \log \pi_\theta(a \mid s)\right]$$

**PPO clipped objective**
$$\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\left(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$
$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)}$$

**PPO value loss** — $\mathcal{L}^{VF} = \mathbb{E}_t\!\left[(V_\theta(s_t) - V_t^{\text{target}})^2\right]$

**KL-penalized RL (RLHF style)**
$$\mathcal{L} = \mathbb{E}\!\left[r_\phi(x,y)\right] - \beta\,D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$

**GRPO** — group relative advantage, no value model:
$$\hat{A}_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}, \quad \mathbf{r} = (r_1,\ldots,r_G) \text{ for group of } G \text{ samples}$$

**DPO objective**
$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$

---

## 12. Evaluation Metrics

**Accuracy** — $\frac{TP + TN}{TP + TN + FP + FN}$

**Precision** — $\frac{TP}{TP + FP}$

**Recall (Sensitivity)** — $\frac{TP}{TP + FN}$

**F1 score** — $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$

**F-beta** — $F_\beta = (1+\beta^2)\frac{\text{Prec} \cdot \text{Rec}}{\beta^2 \cdot \text{Prec} + \text{Rec}}$

**AUC-ROC** — area under the ROC curve (TPR vs. FPR); random = 0.5, perfect = 1.0

**Average Precision (AP)** — $\text{AP} = \sum_k (R_k - R_{k-1})P_k$

**Perplexity** — $\text{PPL} = \exp\!\left(-\frac{1}{N}\sum_{i=1}^N \log p(w_i \mid w_{<i})\right)$

**BLEU (machine translation)**
$$\text{BLEU} = BP \cdot \exp\!\left(\sum_{n=1}^N w_n \log p_n\right)$$
$$BP = \begin{cases}1 & c > r \\ e^{1 - r/c} & c \le r\end{cases}$$

**ROUGE-N**
$$\text{ROUGE-N} = \frac{\sum_{\text{ref}}\sum_{\text{gram}_n} \text{Count}_{\text{match}}(\text{gram}_n)}{\sum_{\text{ref}}\sum_{\text{gram}_n} \text{Count}(\text{gram}_n)}$$

**MSE / RMSE / MAE**
$$\text{MSE} = \frac{1}{N}\sum(y_i - \hat{y}_i)^2, \quad \text{RMSE} = \sqrt{\text{MSE}}, \quad \text{MAE} = \frac{1}{N}\sum|y_i - \hat{y}_i|$$

**R-squared (coefficient of determination)**
$$R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

**Calibration (Expected Calibration Error)**
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N}\left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$

---

*Last updated: April 2026*
