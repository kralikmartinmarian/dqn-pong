% title: Inside Two Deep Q-Networks: Training Budget, Model Selection and Overfitting to the Evaluator in a Two-Player Paddle Game
% short: Inside Two Deep Q-Networks
% authors: Martin Marian Kralik
% affil: Independent Researcher
% keywords: deep reinforcement learning; deep Q-network; double DQN; dueling network; overfitting; generalisation; model selection; self-play; interpretability; saliency; ONNX; neural processing unit

## Abstract

Deep Q-Networks (DQN) are usually judged by one number: the return against a fixed environment or opponent. We study what lies behind that number in a controlled two-player setting. Two Dueling Double-DQN agents with an identical architecture (about 18.7 k parameters) learn a Pong-like paddle game from an 8-dimensional egocentric observation. The *novice* is trained for 0.175 M environment steps against scripted opponents. The *expert* is trained for up to 4 M steps with additional self-play and is early-stopped at 2.1 M steps. Training uses domain randomisation, input noise, a diverse opponent population, weight decay and held-out validation opponents. The final model is selected by combining validation with a league round-robin between checkpoints of the same run. The expert wins 83.2 % of 1,000 points against the novice (95 % CI 80.8–85.4 %) and doubles the novice's mean win rate on seven unseen test opponents (0.51 vs 0.27). The most instructive finding comes from a pilot run. There, the checkpoint with the best validation score against scripted opponents won only 31 % of points against the novice, while later checkpoints of the same run won up to 91 %. A policy can thus overfit to its *evaluator*, and scripted validation alone is not a reliable proxy for strength against learned opponents. Inspection of the networks shows that the expert overestimates Q less (0.20 vs 0.31). It also uses a sparser code (23 % vs 60 % active units) and shifts input saliency towards the opponent's paddle, which is consistent with aiming shots away from the opponent. We also show that the skill gap cannot be attributed to the training budget alone, because a 0.1 M-step expert checkpoint already beats the final novice. Both networks are exported to ONNX and run in real time on an NVIDIA GPU, an Intel NPU, an Intel iGPU and a CPU. An interactive tool visualises activations, dueling streams and saliency frame by frame.

## Introduction {#sec:intro}

Deep Q-Networks [@mnih2015] showed that a single value-based agent can learn control policies from high-dimensional input. Double Q-learning [@vanhasselt2016], dueling architectures [@wang2016], prioritised replay [@schaul2016] and their combination in Rainbow [@hessel2018] made DQN a standard baseline. Most reports still summarise an agent by its average return against a fixed environment. This hides three practical issues that matter whenever DQN agents are compared, deployed or published.

First, deep RL results vary a lot between seeds and checkpoints [@henderson2018; @agarwal2021]. Which checkpoint is reported can therefore matter as much as the algorithm itself. Second, agents overfit: to the training levels [@zhang2018; @cobbe2019], to the simulator [@tobin2017], and in multi-agent settings to the opponents they meet [@lanctot2017; @bansal2018]. Third, value-based agents are usually treated as black boxes, although their value estimates and hidden layers can be inspected [@zahavy2016; @greydanus2018].

We study these issues in a deliberately small, fully controlled setting: a two-player paddle game written from scratch, with two agents that share an architecture but differ in training budget. The small scale lets us run every evaluation many times and expose every internal quantity. It also lets us deploy the networks on consumer accelerators. Our contributions are:

1. A complete, reproducible pipeline: a vectorised game environment, a GPU replay buffer, Dueling Double-DQN training with a set of anti-overfitting measures, ONNX export, and real-time inference on GPU, NPU and CPU.
2. Empirical evidence that model selection by validation against scripted opponents can choose a checkpoint that *loses* to a weaker learned agent, i.e. overfitting to the evaluator. We also propose a simple league-based selection rule that never uses the other agent.
3. A comparison of the two networks' internal representations: value landscapes, greedy policies, saliency, sparsity, principal components and Q overestimation.
4. An honest analysis of confounders: the expert–novice gap is not attributable to training budget alone.

## Background {#sec:background}

We model the game from the point of view of one player as a Markov decision process with states <i>s</i>, actions <i>a</i>, rewards <i>r</i> and discount factor γ, with the opponent treated as part of the environment. The optimal action-value function satisfies the Bellman optimality equation [@sutton2018; @watkins1992]

$$Q^{*}(s,a)=\mathbb{E}\left[\,r+\gamma \max_{a'} Q^{*}(s',a')\;|\; s,a\,\right].$$ {#eq:bellman}

DQN [@mnih2015] approximates <i>Q</i><super>*</super> with a neural network <i>Q</i>(<i>s</i>,<i>a</i>;θ). It trains on transitions sampled from a replay memory <i>D</i> [@lin1992] and minimises a robust regression loss towards a bootstrapped target:

$$\mathcal{L}(\theta)=\mathbb{E}_{(s,a,r,s',d)\sim\mathcal{D}}\left[\,\ell_{\mathrm{H}}\,\left(y-Q(s,a;\theta)\right)\right],$$ {#eq:loss}

where ℓ<sub>H</sub> is the Huber loss [@huber1964] and <i>d</i> marks terminal transitions. Using the max operator for both selection and evaluation biases the target upwards [@thrun1993]. Double DQN [@vanhasselt2016] removes most of this bias by selecting the next action with the online network and evaluating it with a target network θ<super>−</super>:

$$y=r+\gamma\,(1-d)\;Q\!\left(s',\,\arg\max_{a'}Q(s',a';\theta);\;\theta^{-}\right).$$ {#eq:ddqn}

The target network is a slowly moving copy of the online network. We update it by Polyak averaging:

$$\theta^{-}\leftarrow\tau\,\theta+(1-\tau)\,\theta^{-}.$$ {#eq:polyak}

The dueling architecture [@wang2016] splits the last layer into a state-value stream <i>V</i>(<i>s</i>) and an advantage stream <i>A</i>(<i>s</i>,<i>a</i>), combined as

$$Q(s,a)=V(s)+A(s,a)-\dfrac{1}{|\mathcal{A}|}\sum_{a'}A(s,a').$$ {#eq:dueling}

For our study this decomposition has a useful side-effect: <i>V</i>(<i>s</i>) gives a direct, action-independent readout of how good the network believes the current situation is.

## Environment {#sec:env}

**Game.** Two paddles defend opposite goal lines of a unit-square field ({@fig:loop}). Paddles have height 0.18 and move 0.018 per step. The ball is served from the centre line at speed 0.013 in a random direction (±0.5 rad), accelerates by 7 % on every paddle hit up to 0.034, and reflects off the side walls. Where the ball hits the paddle sets the outgoing angle (up to ±0.95 rad), so a player can aim. Collisions are detected by sweeping the ball's path within each step, so a fast ball cannot pass through a paddle between frames. The game is a generic Pong-like paddle game implemented in NumPy and vectorised over parallel matches.

**Observation and actions.** Each agent receives an 8-dimensional egocentric vector: ball position (<i>x</i>, <i>y</i>), ball velocity (<i>v<sub>x</sub></i>, <i>v<sub>y</sub></i>, normalised by the maximum speed), own paddle position, opponent paddle position, the vertical offset between ball and own paddle, and the (normalised) paddle height. The observation is mirrored for the right-hand player, so one network can play on either side. The action set is {STAY, UP, DOWN}.

**Reward and episodes.** The reward is +1 for scoring, −1 for conceding and +0.1 for each own paddle hit. An episode is one point. Rallies longer than 2,000 steps are truncated. Truncated transitions are treated as non-terminal and are bootstrapped.

**Scripted opponents.** A parametric heuristic player either follows the ball or predicts where the ball will cross its paddle line, folding the straight-line path over wall reflections. Five parameters control it: the probability of moving in a given step (speed), Gaussian aiming noise, prediction on/off, the distance at which it starts to react, and a dead-zone. Training opponents are sampled from broad ranges ({@tab:suites}).

![The reinforcement-learning loop. At each step the environment provides an 8-dimensional egocentric observation <i>s<sub>t</sub></i>, the agent answers with one of three paddle actions <i>a<sub>t</sub></i>, and the environment returns a reward <i>r<sub>t</sub></i>. The opponent is either a scripted player or a frozen snapshot of the learning agent (self-play).](figures/agent_environment.png){#fig:loop width=0.86}

## Method {#sec:method}

### Network and learning algorithm

Both agents use the same Dueling MLP ({@fig:arch}): 8 → 128 → 128 hidden units (each Linear → LayerNorm [@ba2016] → ReLU), followed by a value head (1 unit) and an advantage head (3 units) combined by {@eq:dueling}. The network has 18,692 parameters. Training uses Double-DQN targets ({@eq:ddqn}), the Huber loss ({@eq:loss}), Polyak target updates ({@eq:polyak}) and AdamW [@loshchilov2019]. The learning rate follows a cosine schedule to 10 % of its initial value over the planned training length <i>T</i>:

$$\eta_t=\eta_0\left[0.1+0.9\cdot\dfrac{1}{2}\left(1+\cos\frac{\pi t}{T}\right)\right].$$ {#eq:lr}

Experience is collected from 32 parallel matches. The replay memory (600 k transitions) is stored directly in GPU memory, so a mini-batch is sampled without any host–device copy. {@tab:hyper} lists all hyper-parameters.

![Architecture of the Dueling Double-DQN used for both agents. Eight egocentric features pass through two fully connected layers of 128 units (LayerNorm + ReLU) and split into a state-value stream <i>V</i>(<i>s</i>) and an advantage stream <i>A</i>(<i>s</i>,<i>a</i>), which are combined into <i>Q</i>(<i>s</i>,<i>a</i>) for STAY, UP and DOWN. The greedy action moves the paddle.](figures/architecture.png){#fig:arch width=1.0}

Table: Hyper-parameters shared by both agents. {#tab:hyper}

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| parallel matches | 32 | discount γ | 0.99 |
| replay capacity | 600,000 | Polyak τ | 0.005 |
| mini-batch | 512 | initial learning rate η<sub>0</sub> | 3·10<super>−4</super> (cosine to 10 %) |
| updates per vector step | 8 | weight decay (AdamW) | 10<super>−4</super> |
| learning starts | 20,000 transitions | gradient-norm clip | 10 |
| ε-greedy | 1.0 → 0.02, linear | input noise σ | 0.01 |
| hidden units | 128, 128 | domain randomisation | paddle ±15 %, serve speed ±15 % |

### Two training budgets

The two agents differ only in training budget, exploration schedule and opponents ({@tab:budget}). They are trained in separate processes with different seeds; part of the time they ran at the same time on the same laptop GPU.

Table: Training budgets of the two agents (main run). Wall-clock times are measured on an NVIDIA RTX 500 Ada laptop GPU (4 GB) and exclude model selection. {#tab:budget}

| | Novice | Expert |
|---|---|---|
| planned / executed steps | 175 k / 175 k | 4 M / 2.1 M (early stopping) |
| ε decay length | 105 k steps | 400 k steps |
| opponents | scripted only | scripted; from 1.2 M steps 50 % of matches vs. a pool of 8 frozen snapshots |
| evaluation interval | 12.5 k steps | 100 k steps |
| wall-clock training time | 7.4 min | 49.2 min |
| selected checkpoint | 150 k steps | 600 k steps |

### Measures against overfitting

In reinforcement learning, overfitting usually means that the policy is tuned to the particular environments, physics or opponents it was trained on, rather than to a fixed data set [@zhang2018; @cobbe2019]. We combine seven measures against it ({@fig:pipeline}):

1. **Domain randomisation** [@tobin2017]: paddle height and serve speed are re-sampled (±15 %) every rally.
2. **Input noise**: Gaussian noise (σ = 0.01) is added to all observations stored in the replay memory.
3. **Opponent diversity**: every rally draws a new scripted opponent from the ranges in {@tab:suites}. After 1.2 M steps the expert also plays frozen snapshots of itself (with ε = 0.05), a simple form of self-play [@silver2017; @bansal2018].
4. **Regularisation**: AdamW weight decay, LayerNorm, gradient clipping and the decaying learning rate ({@eq:lr}).
5. **Held-out validation**: three opponents whose parameters lie at or beyond the edge of the training ranges, one of them with a 20 % faster ball ({@tab:suites}). Early stopping stops training after 15 evaluations without improvement, but only once ε-decay is finished and self-play has started.
6. **League-based model selection**: up to 14 candidate checkpoints play a round-robin, each pair 2 × 32 matches of 1,500 steps with swapped sides. A candidate <i>c</i> is scored as

$$\mathrm{score}(c)=\dfrac{1}{2}\,W_{\mathrm{val}}(c)+\dfrac{1}{2}\,\dfrac{1}{|C|-1}\sum_{c'\neq c}W(c,c'),$$ {#eq:league}

where <i>W</i><sub>val</sub> is the validation win rate and <i>W</i>(<i>c</i>,<i>c′</i>) the share of points <i>c</i> wins against <i>c′</i>. Only checkpoints of the *same* run take part, so selection never sees the other agent. This is a much simplified relative of population-based evaluation [@lanctot2017; @vinyals2019].
7. **A separate test suite** of seven opponents, used once after training ({@tab:suites}).

We monitor the *generalisation gap* (training minus validation win rate). We also monitor the *Q-overestimation bias*: the mean difference between the predicted max<sub><i>a</i></sub> <i>Q</i>(<i>s<sub>t</sub></i>,<i>a</i>) and the realised discounted return <i>G<sub>t</sub></i> = Σ<sub><i>k</i></sub> γ<super><i>k</i></super> <i>r</i><sub><i>t</i>+<i>k</i></sub> in greedy evaluation rollouts.

![Training pipeline. Parallel matches feed a replay memory in GPU memory. Mini-batches update the online network towards the Double-DQN target computed with a slowly updated target network. Every evaluation interval a checkpoint is scored on held-out opponents; the final model is chosen by validation plus a league round-robin and exported to ONNX.](figures/training_pipeline.png){#fig:pipeline width=1.0}

Table: Opponent populations. <i>p</i><sub>move</sub>: probability of moving in a step; noise: s.d. of the aiming error; pred.: predicts the crossing point. Evaluation opponents react from the whole field with a dead-zone of 0.02. † marks settings outside the training distribution (OOD). {#tab:suites}

| Set | Opponent | <i>p</i><sub>move</sub> | noise | pred. | physics |
|---|---|---|---|---|---|
| training | sampled per rally | U(0.30, 0.85) | U(0, 0.08) | 30 % | randomised |
| validation | tracker_80 | 0.80 | 0 | no | standard |
| validation | predictor_60 | 0.60 | 0.05 | yes | standard |
| validation | tracker_fast_ball † | 0.70 | 0.03 | no | ball 1.2 × |
| test | tracker_75 | 0.75 | 0.02 | no | standard |
| test | predictor_65 | 0.65 | 0.03 | yes | standard |
| test | tracker_fast † | 1.00 | 0 | no | standard |
| test | predictor_perfect † | 1.00 | 0 | yes | standard |
| test | predictor_small_paddle † | 0.90 | 0.02 | yes | paddle 0.14 |
| test | predictor_fast_ball † | 0.90 | 0.02 | yes | ball 1.3 × |
| test | sluggish_noisy † | 0.50 | 0.10 | no | standard |

### Visualisation and deployment

![The interactive arena: expert (left) vs. novice, both running on the Intel NPU. The right panel inspects the expert in real time: contribution-weighted network graph, Q-values and <i>V</i>(<i>s</i>), inputs with saliency ({@eq:saliency}), activation maps of all hidden units, and a <i>V</i>(<i>s</i>) time line with hits (green), wall bounces (grey) and goals (red).](figures/gui_en.png){#fig:gui width=1.0}

Each selected network is exported to ONNX (opset 18). The exported graph has five outputs: Q-values, both hidden layers, <i>V</i> and <i>A</i>. The input batch is fixed at 1 + 8 = 9 rows. Row 0 is the current state. Row <i>i</i> is the same state with feature <i>i</i> increased by ε = 0.05. One forward pass therefore gives all activations and a finite-difference saliency [@simonyan2014; @greydanus2018]

$$S_i=\dfrac{Q(s+\varepsilon e_i,\,a^{*})-Q(s,\,a^{*})}{\varepsilon},\qquad a^{*}=\arg\max_a Q(s,a),$$ {#eq:saliency}

without any gradient support in the inference runtime. The static input shape also makes the model compatible with the Intel NPU through OpenVINO, which requires static shapes. An interactive arena ({@fig:gui}) lets the two networks play each other, or a human play either of them. It draws, frame by frame:

* the network graph, with edges weighted by their contribution (weight × activation);
* Q-values, <i>V</i>(<i>s</i>) and the decision margin;
* the saliency of every input;
* activation maps of all 256 hidden units;
* a time line of <i>V</i>(<i>s</i>) annotated with paddle hits, wall bounces and goals.

## Results {#sec:results}

### Playing strength

In 1,000 points of head-to-head play (64 parallel matches, both side assignments) the expert wins **83.2 %** of points (Wilson 95 % CI 80.8–85.4 %): 84.9 % on the left and 81.5 % on the right. On the test suite ({@tab:test}, {@fig:test}) the expert's mean win rate is 0.511 against 0.267 for the novice, and it is better against every opponent that either agent can beat. The largest gains are against the predicting opponents (0.29 → 0.91 in-distribution; 0.006 → 0.31 with a 30 % faster ball).

Neither agent scores against the perfect predictor. Against it, rallies become very long (216 paddle hits per point for the expert) and usually end in truncation, which we count as neither a win nor a loss. Rallies are also longer for the expert against the strong OOD opponents (e.g. 96 vs. 11 hits per point against predictor_fast_ball). The expert is thus better at defending as well as at attacking.

Table: Point win rate against the test opponents (32 × 4,000 evaluation steps per opponent). † out of training distribution. {#tab:test}

| Opponent | Novice | Expert |
|---|---:|---:|
| tracker_75 | 0.494 | **0.812** |
| predictor_65 | 0.290 | **0.905** |
| tracker_fast † | 0.229 | **0.477** |
| predictor_perfect † | 0.000 | 0.000 |
| predictor_small_paddle † | 0.000 | **0.108** |
| predictor_fast_ball † | 0.006 | **0.308** |
| sluggish_noisy † | 0.853 | **0.967** |
| **mean** | 0.267 | **0.511** |

![Point win rate against the seven test opponents (none seen during training); † marks out-of-distribution settings.](figures/r_test.png){#fig:test width=0.5}

### Learning dynamics

![Training dynamics of both agents (main run): (a) validation win rate, (b) training win rate, (c) Q-overestimation bias, (d) Huber TD loss, (e) mean Q on replay batches, (f) ℓ<sub>2</sub> norm of all weights. The dotted line marks the start of self-play.](figures/r_learning.png){#fig:learning width=1.0}

{@fig:learning} shows the training curves. Validation performance is strongly *non-monotonic*: after 0.5 M steps the expert's validation win rate swings between 0.34 and 0.88, even with a decaying learning rate. This is the well-known instability of DQN [@henderson2018] and the reason why checkpoint selection matters. When self-play starts (1.2 M steps), training and validation win rates against scripted opponents drop. Strength against the novice, however, keeps rising: from 0.46 at 1.2 M to 0.88 at 2.0 M steps ({@fig:selection}b). Self-play moves the policy away from the scripted population.

Q overestimation falls from 1.6 early in training to about 0.14 for the expert ({@fig:learning}c). On the test suite the final expert overestimates less than the final novice for every opponent (mean bias 0.20 vs. 0.31). The TD loss quickly reaches a low plateau, which shows that a small loss is not a useful indicator of playing strength. The ℓ<sub>2</sub> norm of the weights keeps growing (19 → 44) despite weight decay, so a coefficient of 10<super>−4</super> is too weak to bound it in this regime.

### Overfitting to the evaluator: the pilot run

Our first (pilot) run differed from the main run in a few respects: a faster paddle (0.022), a slower maximum ball speed (0.030), a constant learning rate, shorter evaluations (2,000 steps) and selection by validation only. In that run the checkpoint with the best validation score (1.1 M steps, validation 0.90) won only **31 %** of 1,640 points against the novice of the same run. Later checkpoints of the same expert run won up to **91 %** ({@fig:selection}a). Validation against a fixed population of scripted opponents was therefore *anti-correlated* with strength against a learned opponent exactly where it mattered. The policy had specialised to the opponents it was evaluated on, which is overfitting to the evaluator rather than to the training data.

In the main run ({@fig:selection}b) the league criterion ({@eq:league}) and the validation score both selected the 600 k checkpoint; the 1.5 M checkpoint was a close second (score 0.731 vs. 0.733). The selected checkpoint wins 83 % of points against the novice. Because the main run also changed the game physics (shorter rallies, so less noisy evaluations) and the learning-rate schedule, we cannot attribute the improvement to the selection rule alone. A controlled ablation is listed as future work.

![Validation score against scripted opponents (grey) and win rate against the final novice (blue) for every expert checkpoint. (a) Pilot run: the checkpoint with the best validation score (dashed) loses to the novice. (b) Main run with the decaying learning rate and league-based selection.](figures/r_selection.png){#fig:selection width=1.0}

### What the networks learned

![Value function and greedy policy. (a, b, d, e) <i>V</i>(<i>s</i>) over the ball position for an approaching and a receding ball (paddles centred, <i>v<sub>y</sub></i> > 0). (c, f) Greedy action as a function of ball height and own paddle height for an approaching ball at <i>x</i> = 0.25; the dashed line is ball height = paddle height.](figures/r_maps.png){#fig:maps width=1.0}

**Value landscapes.** When the ball approaches ({@fig:maps}a, d), both networks assign strongly negative <i>V</i>(<i>s</i>) only to a narrow band near their own goal line. This "danger zone" follows the reflection geometry: it is the part of the field from which the paddle can no longer reach the ball. When the ball recedes, the expert's value is highest when the ball is close to the *opponent's corners* ({@fig:maps}e), i.e. it has learned to value shots to the corners. The novice's receding-ball landscape is much flatter ({@fig:maps}b).

**Greedy policies.** Along the diagonal (ball height ≈ paddle height) both policies switch between UP and DOWN ({@fig:maps}c, f). Far from the diagonal neither is a simple "move towards the ball" rule. Both contain large STAY regions where the paddle is far below a high ball, and the two policies differ there. These slices of state space are rarely visited, so the policy there is largely unconstrained by training data.

**Saliency.** Averaged over 48 k states visited in play, both networks rely mostly on the ball state ({@tab:internals}, {@fig:internals}a). The difference lies in the player positions: the expert shifts sensitivity from its own paddle (0.116 → 0.084) to the *opponent's* paddle (0.101 → 0.171), which becomes its single most salient feature. This is consistent with aiming returns away from the opponent, a strategic behaviour absent in the novice.

**Representation.** The expert uses a markedly sparser code in the second hidden layer: on average 23 % of its units are active, against 60 % for the novice. Dead units are rare in both networks (at most 4.7 % in <i>h</i><sub>1</sub> and 0.8 % in <i>h</i><sub>2</sub>), probably thanks to LayerNorm. The first two principal components of <i>h</i><sub>2</sub> explain a similar share of variance in both networks (61 % vs. 60 %), but the geometry differs ({@fig:internals}b, c). In the novice, receding-ball states collapse into a compact separate cluster. In the expert they lie on a continuous manifold next to approaching-ball states, ordered by the vertical offset between ball and paddle.

Table: Internal statistics of the two networks. Saliency is |∂ max<sub><i>a</i></sub> <i>Q</i>/∂<i>x<sub>i</sub></i>|, normalised to sum to 1. {#tab:internals}

| Quantity | Novice | Expert |
|---|---:|---:|
| saliency: ball <i>x</i> / <i>y</i> | 0.155 / 0.116 | 0.162 / 0.126 |
| saliency: ball <i>v<sub>x</sub></i> / <i>v<sub>y</sub></i> | 0.134 / 0.154 | 0.135 / 0.164 |
| saliency: own paddle <i>y</i> | 0.116 | 0.084 |
| saliency: **opponent paddle <i>y</i>** | 0.101 | **0.171** |
| saliency: ball <i>y</i> − own <i>y</i> | 0.142 | 0.105 |
| saliency: paddle height | 0.082 | 0.052 |
| active units in <i>h</i><sub>2</sub> (mean) | 59.6 % | 23.5 % |
| dead units <i>h</i><sub>1</sub> / <i>h</i><sub>2</sub> | 4.7 % / 0 % | 0 % / 0.8 % |
| variance explained by PC1 + PC2 of <i>h</i><sub>2</sub> | 47.5 % + 13.1 % | 42.3 % + 17.5 % |
| mean Q-overestimation on test suite | 0.31 | 0.20 |

![(a) Relative input saliency of both networks. (b, c) Projection of the second hidden layer onto its first two principal components; coloured points are states with the ball approaching (colour = ball height − paddle height), grey points have the ball receding.](figures/r_internals.png){#fig:internals width=1.0}

### Inference on GPU, NPU and CPU

{@tab:latency} reports the latency of one decision (a batch of nine states, including saliency) for each backend. For a network of this size, the overhead of calling the accelerator dominates and the CPU is fastest. Even the slowest backend is about 30 times faster than the 16.7 ms frame budget of 60 frames per second. Accelerators pay off during training, where large batches are processed. The NPU is attractive for deployment because it runs inference at low power and leaves the GPU free.

Table: Mean latency of one decision (9-row batch, 500 repetitions after warm-up) with ONNX Runtime [@onnxruntime] and OpenVINO [@openvino]. {#tab:latency}

| Runtime | Device | ms / decision |
|---|---|---:|
| ONNX Runtime (CPU EP) | laptop CPU | 0.11 |
| ONNX Runtime (CUDA EP) | NVIDIA RTX 500 Ada laptop GPU | 0.48 |
| OpenVINO | Intel Arc integrated GPU | 0.51 |
| OpenVINO | Intel AI Boost NPU | 0.54 |

## Discussion {#sec:discussion}

**Choosing a checkpoint is part of the result.** In both runs the playing strength of DQN checkpoints oscillated by tens of percentage points between consecutive evaluations. In the pilot run, choosing a checkpoint by scripted validation reversed the comparison between the two agents. Reports that compare DQN agents should state how checkpoints were selected, and should evaluate against learned opponents, not only against scripted ones.

**Overfitting in RL is often overfitting to opponents and evaluators.** None of our measures targets a fixed data set. Domain randomisation and input noise target the physics. Opponent diversity and self-play target the training opponents. Held-out validation, the test suite and league-based selection target the evaluator. The pilot run shows that the last of these matters even when the first ones are in place.

**Small networks have readable structure.** Even an 8-input MLP develops interpretable features: a value "danger zone" shaped by the bounce geometry, corner-seeking values when attacking, and attention to the opponent's position. Seeing these quantities live, while the agent plays (or while a human plays against it), makes them much easier to understand than static plots.

## Limitations and future work {#sec:limits}

* **Budget is confounded with seed and schedules.** An expert checkpoint at only 0.1 M steps already wins 74 % of points against the final novice, and checkpoints at 0.2–0.4 M steps win about 90 % ({@fig:selection}b). Part of the gap therefore comes from the seed and from the novice's compressed ε and learning-rate schedules (its learning rate has decayed to 10 % by 175 k steps), not from the amount of experience alone. A clean budget study needs ≥ 5 seeds per budget, identical schedules truncated at different points, and interval estimates as recommended in [@agarwal2021].
* **One seed per agent and per run.** All results come from single runs.
* **Confounded pilot-to-main changes.** Physics, the learning-rate schedule and the selection rule changed together.
* **Low-dimensional, hand-designed observations.** Learning from pixels with a convolutional DQN [@mnih2015; @bellemare2013] would test whether the same internal effects appear.
* **Extensions.** Prioritised replay, multi-step returns and distributional value functions [@hessel2018], and population-based training with explicit game-theoretic opponent selection [@lanctot2017].

## Conclusion {#sec:conclusion}

We trained two Dueling Double-DQN agents with different budgets in a controlled two-player paddle game. We exported them to ONNX for real-time inference on GPU, NPU and CPU, and built tools to inspect their internals while they play. The longer-trained expert is clearly stronger, both head-to-head and against unseen opponents. It overestimates its values less, uses a sparser representation and pays more attention to its opponent. The most important lesson is methodological: a checkpoint selected by validation against scripted opponents can lose to a weaker learned agent. How a checkpoint is selected, and against whom it is evaluated, should therefore be reported as carefully as the learning algorithm.

## Data and code availability

The source code of the environment, training, evaluation and visualisation, together with the trained ONNX models, training logs and analysis scripts, is openly available under the MIT licence at <link href="https://github.com/kralikmartinmarian/dqn-pong" color="#1f3f66">https://github.com/kralikmartinmarian/dqn-pong</link>. All experiments ran on a single laptop (NVIDIA RTX 500 Ada Generation laptop GPU with 4 GB, Intel Core Ultra 7 155H with Intel AI Boost NPU and Intel Arc graphics, Windows 11) with Python 3.14, PyTorch 2.14 [@paszke2019] (CUDA 13.0), ONNX Runtime 1.32 [@onnxruntime] and OpenVINO [@openvino].
