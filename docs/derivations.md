# Derivations: architectures, parametrisations and QAT strategies

This note derives the rules used in this repository and links each one to the code that implements it.
The derivations are the standard heuristic ones (as in Tensor Programs V and the u-μP paper): what matters
is how sizes scale with width $D$, not the constants.
Measured numbers quoted at the end come from the sweeps in `results/` (README).

Contents:
1. Architectures and notation
2. The abc-parametrisation and Adam coordinate sizes
3. SP, μP, u-μP, the standard inits and depth-μP
4. QAT strategies (frozen grid, auto scales, ternary / binary, BitNet, HGQ)
5. Quantiser × parametrisation interaction (the η* drift with auto scales, HGQ's β)
6. Fixed-point / HLS arithmetic
7. Predictions vs measurements

---

## 1. Architectures and notation

**MLP** (`hpt/model.py::build_mlp`, `layer_plan`; `hpt/parametrization.py::layer_shapes`). For input $x\in\mathbb R^{16}$ and depth 3:

$$z_1 = m_1\,(x\,Q(W_1)) + Q(b_1),\qquad h_l = \phi(z_l),\qquad z_{l+1} = m_{l+1}\,(h_l\,Q(W_{l+1})) + Q(b_{l+1}),\qquad \text{logits} = z_4 .$$

- There are four dense layers: input $16\to D$, two hidden $D\to D$, and output $D\to 5$.
- $\phi$ is ReLU, or the activation quantiser of §4.4.
- $Q$ is the weight / bias quantiser (the identity in FP32).
- $m_l$ is a constant forward **multiplier** applied after the matmul (`ScaledQDense.call`): `multiplier * (x @ Q(W)) + Q(b)`.
- **Roles:** the input layer's fan_in is fixed (16), hidden layers have fan_in = fan_out = $D$, and the output layer's fan_out is fixed (5).

**Tapered family** (`scaled_hidden_dims`, `tapered_shapes`). The benchmark's 64-32-32 is scaled so that the first hidden layer has $D$ units: $[D, D/2, D/2]$.
- Each layer uses its own width, and its own base width (from the $D=64$ network), in the rules below.
- So μP equals SP exactly at $D = d_{\rm base}$, layer by layer.

**Residual MLP** (`build_resmlp`, `ResMLP.call`):

$$h_0 = W_{\rm in}x,\qquad h_{i} = h_{i-1} + a\, m\,(\phi(h_{i-1})\,Q(W_i)),\quad i=1..L,\qquad \text{logits} = W_{\rm out}\phi(h_L)$$

with branch multiplier $a = \sqrt{L_{\rm base}/L}$ (depth-μP, `--depth-scaling sqrt`, $L_{\rm base}=2$) or $a = 1$.

**Notation.**
- Width $D$ (= fan_in of hidden and output layers); base width $d_{\rm base}=64$ (`--d-base`).
- Global LR $\eta_0$, and Adam ε of $10^{-14}$, so Adam behaves like sign-SGD (the update size is independent of the gradient scale).
- For each tensor we write the stored (latent) weights as $w$, with init std $\sigma$. The effective weights are $W = m\,w$, and the kernel LR is $\eta_0 c$.
- This is the `TensorRule(init_std=σ, multiplier=m, lr_mult=c, bias_lr_mult, dist, bias_init_std)` of `hpt/parametrization.py`.
- ReLU gain $g=\sqrt2$ for tensors whose input is a ReLU output.

## 2. abc-parametrisation and Adam coordinate sizes

Take one layer $z = m\,(h\,w)$ with $h\in\mathbb R^{n}$, $n$ = fan_in, and $h$ having $\Theta(1)$ coordinates.

**At init.** The entries of $w$ are independent with std $\sigma$, so by the CLT

$$z_j = m\sum_{i=1}^{n} h_i w_{ij} \sim m\,\sigma\sqrt n .\tag{2.1}$$

**One Adam step.** With $\epsilon\to0$, Adam moves every stored entry by $\approx \eta_0 c$ in a sign-like direction. The update of a weight matrix is low-rank and *aligned* with the incoming activations (it is built from $h^\top \delta$). So the $n$ terms add coherently (law of large numbers, not CLT):

$$\Delta z_j \approx m\sum_i h_i\,\Delta w_{ij} \sim m\,\eta_0 c\, n .\tag{2.2}$$

**Desiderata** (maximal update parametrisation), for every width:

| | init | update |
|---|---|---|
| input and hidden layers | $z=\Theta(1)$: $\;m\sigma\sqrt n=\Theta(1)$ | $\Delta z=\Theta(1)$: $\;m\,c\,n=\Theta(1)$ |
| output (readout) | logits $\to 0$ or $O(1)$: $\;m\sigma\sqrt D = O(1)$ (μP: $O(D^{-1/2})$) | $\Delta z=\Theta(1)$: $\;m\,c\,D=\Theta(1)$ |

**abc-symmetry** (TP-V, J.2.1). For Adam, the map

$$m\to m\theta,\qquad \sigma\to\sigma/\theta,\qquad c\to c/\theta$$

leaves the function and the training trajectory unchanged: $W=mw$ is unchanged, and so is $\Delta W = m\,\eta_0 c\,(\dots)$.
- So only the products $m\sigma$ and $m c$ are physical.
- The individual factors decide what a *quantiser* sees, because it acts on $w$ (or on $W$ if the multiplier is folded).
- The arms `mup_u` / `umup_m` implement this shift (`get_tensor_rule`).

## 3. The parametrisations

Solving the table above, with each arm's choice of where to put the width dependence. The numbers below are generated from `get_tensor_rule` by `python -m analysis.rules_table`, and `tests/test_hpt.py` checks that they match the code.

<!-- rules-table:start -->
| arm | role | σ (stored std) D=64 / 1024 | m (multiplier) D=64 / 1024 | c (kernel LR mult) D=64 / 1024 | init |
|---|---|---|---|---|---|
| sp | input | 0.25 / 0.25 | 1 / 1 | 1 / 1 | normal |
| sp | hidden | 0.1768 / 0.04419 | 1 / 1 | 1 / 1 | normal |
| sp | output | 0.125 / 0.03125 | 1 / 1 | 1 / 1 | normal |
| sp_sqrtD | input | 0.25 / 0.25 | 1 / 1 | 1 / 0.25 | normal |
| sp_sqrtD | hidden | 0.1768 / 0.04419 | 1 / 1 | 1 / 0.25 | normal |
| sp_sqrtD | output | 0.125 / 0.03125 | 1 / 1 | 1 / 0.25 | normal |
| mup | input | 0.25 / 0.25 | 1 / 1 | 1 / 1 | normal |
| mup | hidden | 0.1768 / 0.04419 | 1 / 1 | 1 / 0.0625 | normal |
| mup | output | 0.125 / 0.125 | 1 / 0.0625 | 1 / 1 | normal |
| umup | input | 1 / 1 | 0.25 / 0.25 | 1 / 1 | normal |
| umup | hidden | 1 / 1 | 0.1768 / 0.04419 | 0.125 / 0.03125 | normal |
| umup | output | 1 / 1 | 0.01562 / 0.0009766 | 1 / 1 | normal |
| std_lecun | input | 0.25 / 0.25 | 1 / 1 | 1 / 1 | uniform |
| std_lecun | hidden | 0.125 / 0.03125 | 1 / 1 | 1 / 1 | uniform |
| std_lecun | output | 0.125 / 0.03125 | 1 / 1 | 1 / 1 | uniform |
| std_glorot | input | 0.1581 / 0.04385 | 1 / 1 | 1 / 1 | uniform |
| std_glorot | hidden | 0.125 / 0.03125 | 1 / 1 | 1 / 1 | uniform |
| std_glorot | output | 0.1703 / 0.04409 | 1 / 1 | 1 / 1 | uniform |
| std_torch | input | 0.1443 / 0.1443 | 1 / 1 | 1 / 1 | uniform, bias U |
| std_torch | hidden | 0.07217 / 0.01804 | 1 / 1 | 1 / 1 | uniform, bias U |
| std_torch | output | 0.07217 / 0.01804 | 1 / 1 | 1 / 1 | uniform, bias U |
<!-- rules-table:end -->

**SP** (`sp`). Hidden $\sigma = g/\sqrt{n}$ (He), input and output $\sigma = 1/\sqrt{n}$, $m=1$, $c=1$.
- Init is fine, but (2.2) gives $\Delta z \sim \eta_0 D$ in the hidden and output layers.
- Keeping these $\Theta(1)$ needs $\eta_0\propto D^{-1}$, while the input layer ($n=16$) wants $\eta_0=\Theta(1)$.
- **Prediction:** $\eta^*\propto D^{-\alpha}$ with $0<\alpha\le1$. Which layer limits training sets $\alpha$.

**SP-√D** (`sp_sqrtD`): SP with $\eta_0\sqrt{d_{\rm base}/D}$. This tests the empirical $\alpha\approx\tfrac12$ hypothesis.

**μP** (`mup`), written so that it equals SP at $D=d_{\rm base}$:
- input: $\sigma = 1/\sqrt{16},\ m=1,\ c=1$;
- hidden: $\sigma = g/\sqrt n,\ m=1,\ c = d_{\rm base}/n$, so $\Delta z \sim (d_{\rm base}/D)\,D = d_{\rm base}$ ✓;
- output: $\sigma = 1/\sqrt{d_{\rm base}},\ m = d_{\rm base}/D,\ c = 1$. Then logits at init $\sim (d_{\rm base}/D)\sqrt{D/d_{\rm base}} = \sqrt{d_{\rm base}/D}\to0$ ✓, and $\Delta$logits $\sim (d_{\rm base}/D)\,D = d_{\rm base}$ ✓.
  - The `mup_readout="legacy"` v1 variant used $\sigma=1/\sqrt D$, which gives effective readout weights $\propto D^{-3/2}$.
- Bias LR: $c_b=1$ in every arm except SP-√D, whose global factor also applies to biases. A bias is a fan_in = 1 weight, so (2.2) needs no width factor.
- **Prediction:** $\eta^*$ independent of $D$.

**u-μP** (`umup`, Blake et al. 2024, Table 2): unit-scale storage, width in the multiplier:
- input: $\sigma=1,\ m=1/\sqrt{16},\ c=1$ (or $c=1/\sqrt{D}$ with `--umup-input-lr fan_out`, the paper's rule);
- hidden: $\sigma=1,\ m=g/\sqrt n,\ c = 1/\sqrt n$, so $\Delta z\sim D^{-1/2}D^{-1/2}D=\Theta(1)$ ✓;
- output: $\sigma=1,\ m = 1/n,\ c=1$, so logits $\sim D^{-1}\sqrt D\to0$ ✓ and $\Delta\sim D^{-1}D$ ✓.

The width exponents of u-μP and μP are identical. One is the abc-shift of the other with $\theta\propto D^{-1/2}$ (hidden), up to width-independent constants, so $\eta^*_{\rm u\mu P}$ is also width-independent but has a different value (≈0.2 vs ≈0.008 here).

What differs is storage:
- **u-μP stores unit-scale weights at every width,** so a quantiser with a fixed grid sees the same distribution at every $D$.
- **μP stores $\sigma\propto D^{-1/2}$** in hidden layers.

**Standard framework inits** (`std_*`), with a global LR, no multipliers, and SP width scaling:

| arm | kernel | bias | remark |
|---|---|---|---|
| `std_lecun` (Keras / QKeras default) | $U(\pm\sqrt{3/n})$, std $1/\sqrt n$ | 0 | no ReLU gain: activations shrink by $\sqrt{1/2}$ per layer at init |
| `std_glorot` (Keras / HGQ default) | $U(\pm\sqrt{6/(n+n_{\rm out})})$, std $\sqrt{2/(n+n_{\rm out})}$ | 0 | the input layer's std $\sqrt{2/(16+D)}$ shrinks with $D$ |
| `std_torch` (PyTorch `nn.Linear`) | $U(\pm1/\sqrt n)$, std $1/\sqrt{3n}$ | $U(\pm1/\sqrt n)$ | activations shrink by $1/\sqrt6$ per layer at init |

The LR argument is the same as for SP, so $\eta^*$ falls with $D$. For Glorot, the shrinking input scale adds to the drift: it is the steepest arm measured.

**Depth-μP** (`--depth-scaling sqrt`). With $L$ residual blocks, each branch contributes $a\,\Theta(1)$ to $h$. The branches are independent at init, so the variance is $\sim L a^2$.
- In training, each block's update to $h$ is $a\cdot(\text{block } \Delta z)$, and its block LR is scaled by $a$ as well. That gives $\Delta h\sim L\,a^2$.
- $a=\sqrt{L_{\rm base}/L}$ makes both $L$-independent (the block LR multiplier is $\times a$ in `build_resmlp`).

## 4. QAT strategies

Everything uses the **straight-through estimator (STE)**: the forward pass uses $Q(w)$, and the backward pass uses $\partial Q/\partial w := 1$. QKeras implements this as `x + stop_gradient(Q(x) - x)`.

### 4.1 Fixed point, frozen ("latent") grid (`hpt/quant.py::WeightQuantizer`, scale_mode `latent`)

$b$-bit signed unit format (QKeras `quantized_bits(b, 0)`) with a power-of-two scale $s$:

$$Q(w) = s\,\Delta\,\mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{w}{s\Delta}\right), -2^{b-1}, 2^{b-1}-1\right),\qquad \Delta = 2^{1-b}.$$

So the grid step is $s\,2^{1-b}$ and the range is $[-s, s)$. The scale is frozen during training:
- `range_mode init` (default): $s=\arg\min_{s=2^k}\mathbb E[(Q(w)-w)^2]$ for $w\sim\mathcal N(0,\sigma_{\rm ref}^2)$ (`optimal_po2_scale`). Here $\sigma_{\rm ref}$ is the tensor's init std **at the base width** (`layer_plan` returns `ref_rule`).
  - μP / SP hidden weights have $\sigma\propto D^{-1/2}$, so at large $D$ they use only the central codes. The effective resolution drops by $\tfrac12\log_2(D/d_{\rm base})$ bits.
  - u-μP's unit storage avoids this.
  - `v2_latent_repick` re-picks $s$ per width from each width's trained FP32 model (`--range-mode calib`).
- Biases: $\max(b,8)$ bits, frozen scale for std 0.25, or covering $\max|b|$ of the calibration model.

### 4.2 QKeras auto scales (scale_mode `auto`, and the variants of study 1b)

`quantized_bits(b, 0, alpha="auto_po2")` recomputes a power-of-two scale **per output channel $j$ at every forward pass**. With $L = 2(2^{b-1}-1)$ levels:

$$s_j^{(0)} = 2^{\,\mathrm{round}\left(\log_2 \frac{2\max_i |w_{ij}|}{L}\right)},\qquad s_j^{(t+1)} = 2^{\,\mathrm{round}\log_2\frac{\sum_i w_{ij}\,q_{ij}}{\sum_i q_{ij}^2}},\ \ q_{ij}=\mathrm{round}\big(w_{ij}/s_j^{(t)}\big)\ \text{clipped},$$

for 5 iterations (`quantizers.py::_get_scale`), i.e. a least-squares fit snapped to powers of two. The grid therefore follows $|w|$: step $\propto\max_i|w_{ij}|\approx\sigma\sqrt{2\ln D}$.

Variants (`WeightQuantizer`, `AUTO_VARIANTS`):
- `auto_float`: `alpha="auto"`, the same per channel but without power-of-two snapping.
- `auto_tensor`: one power-of-two scale for the whole tensor.
- `auto_epoch`: the per-channel power-of-two scale is computed at epoch starts (`refresh`) and frozen in between, so it sits between latent and auto.

### 4.3 Ternary / binary (QKeras)

`ternary(alpha)` and `binary(alpha)` with a fixed ($\alpha=1$, latent) or auto scale.
- First and last layers use 8-bit fixed point (`EXTREME_EDGE_BITS`).
- Activations use 8 bits.

### 4.4 Activations (`ActQuantizer`)

Quantised ReLU, $h = s_a\,\mathrm{quantized\_relu}(b,0)(z/s_a)$, with a power-of-two $s_a$ MSE-optimal for $\mathrm{ReLU}(\mathcal N(0,1))$, which is fixed.
- Every arm keeps $z=\Theta(1)$, so one width-independent range is consistent.

### 4.5 BitNet (`hpt/bitnet.py`, a TF port of the benchmark's `BitLinear` / `BitLinear158b`)

$$\beta=\overline{|w|},\qquad Q_{\rm bin}(w)=\beta\,\mathrm{sign}(w-\bar w),\qquad Q_{\rm tern}(w)=\beta\,\mathrm{clip}(\mathrm{round}(w/\beta),-1,1).$$

- β and the bias are rounded to Q1.7: step $2^{-7}$, range $[-1, 1-2^{-7}]$ (`FixedPointQ`).
- Each layer's input is quantised per sample to 8 bits by absmax: $x_q = \mathrm{clip}(\mathrm{round}(x\gamma),-128,127)/\gamma$ with $\gamma = 127/\max|x|$.
- Then $z = m\,(x_q Q(w)) + Q(b)$.
- β follows $|w|$ exactly like an auto scale (§5). Under μP / SP, hidden $\beta\approx\sigma\sqrt{2/\pi}\propto D^{-1/2}$: at $D=1024$, $\beta\approx0.035$, only ≈4.5 Q1.7 steps, so β itself is coarsely rounded at large width.

### 4.6 HGQ (legacy 0.2.6, `hpt/hgq_layers.py`)

Every weight $w_{ij}$ and activation has a trainable fractional bit-width $f$, and is quantised to a $2^{-f}$ grid. $f$ is trained with HGQ's surrogate gradient. The loss is

$$\mathcal L = \mathcal L_{\rm task} + \beta_{\rm eff}\,\mathrm{BOPs},\qquad \mathrm{BOPs}\approx\sum_{\rm layers}\sum_{ij} b^{w}_{ij}\,b^{a}_{i},\qquad \beta_{\rm eff}=\beta\,(d_{\rm base}/D)^{e}$$

(`build_hgq_mlp`, `--hgq-beta`, `--hgq-beta-exp`).
- `ScaledHDense` applies the multiplier after the quantised matmul and before HGQ's pre-activation quantiser.
- Kernel and bias LRs follow the arm; the bit-width variables get $\eta_0\cdot$`--hgq-bw-lr-mult`.

## 5. Quantiser × parametrisation interaction

**Code transitions, first order.** A weight's code changes when the stored weight crosses a grid boundary. Over $T$ steps, a fraction

$$f \approx \frac{T\,|\Delta w|}{\text{grid step}}\tag{5.1}$$

of the codes of a layer has flipped, each by one step, in the direction of the update. The resulting function-space change of a unit is the coherent sum of (2.2):

$$\Delta z \approx m\,n\,f\,(\text{grid step}) = m\,n\,T\,|\Delta w| = T\,m\,\eta_0\,c\,n .$$

This is exactly the FP32 update, whatever the grid step. So **to first order no arm should drift**:
- the latent weights carry the accumulated update, and quantisation only delays it;
- this holds for the frozen grid (step constant) and for auto scales / BitNet β (step $\propto\sigma$) alike.

Per-step flip fractions in hidden layers, for reference:

| quantiser | grid step | $f/T$ under μP | under u-μP |
|---|---|---|---|
| frozen grid (μP: σ_ref at $d_{\rm base}$; u-μP: σ = 1) | constant | $\propto\eta_0D^{-1}$ | $\propto\eta_0D^{-1/2}$ |
| auto scale / BitNet β | $\propto\sigma$ | $\propto\eta_0D^{-1/2}$ | $\propto\eta_0D^{-1/2}$ |

**The measurements disagree with first order.**
- Flat as predicted: μP on a frozen grid (−0.01).
- Drifting upwards: μP with auto scale (+0.12), u-μP on a frozen grid (+0.26), u-μP with auto scale (+0.33), and μP with BitNet (+0.8–0.95).

The rows that drift are not the ones with the smallest flip rates, so a second-order effect must be responsible. Candidates, all measured by study 3 (`--diag`: `scale_rel_change`, `code_change_frac`, update sizes per layer):

1. **Grid motion.** Auto scales and β are recomputed from the weights.
   - A snap of a power-of-two channel scale re-maps all codes of that channel at once. These are large, update-independent jumps whose relative effect does not shrink with $D$.
   - Quantisers that follow $|w|$ are also *scale-invariant*: an update that rescales a channel ($w\to\lambda w$) changes no code. Binary BitNet is the extreme case: $\beta\,\mathrm{sign}(w-\bar w)$ only changes when a weight crosses the channel mean.
   - So part of every update is invisible to the forward pass, and that part grows when $|\Delta w|/|w|$ is small.
2. **Per-step granularity.** With $\epsilon\to0$, Adam moves each stored weight by $\approx\eta_0c$ per step. When this is far below the grid step, a weight needs many consistent steps to flip, and sign noise in the per-step direction cancels before it does. Then the effective (quantised) LR is lower than the latent one, by a factor that depends on $\eta_0c/\text{step}$.
   - μP frozen: $\eta_0 d_{\rm base}/(D\,s)$.
   - u-μP: $\eta_0D^{-1/2}/s$.
   - Why μP-frozen is nevertheless flat while u-μP-frozen drifts is not explained by this ratio alone; study 3 measures the actual flip statistics.
3. **Clipping / saturation** of weights or activations, which changes with how the stored scale relates to the grid range.

**The γ rule** (`--hidden-lr-exp γ`, hidden $c=(d_{\rm base}/D)^{\gamma}$) is the hypothesis that the per-step ratio $|\Delta w|/\text{step}$ (item 2) is what matters. For auto scales ($\text{step}\propto D^{-1/2}$), $\gamma=\tfrac12$ makes it width-independent, at the price of FP32 μP ($\Delta z\propto D^{1/2}$ at first order). Study 1a measures which effect wins.

**HGQ's β.** One more bit on weight $ij$ changes the task loss by $\partial\mathcal L/\partial b_{ij}$. The total sensitivity is spread over the $\sim D^2$ weights of a hidden layer, so the per-weight sensitivity is $\propto D^{-2}$, while the penalty per bit is $\beta b^{a}$, independent of $D$.
- **Fixed β:** the marginal balance moves to fewer bits as $D$ grows, and the trained BOPs stay roughly constant (a fixed hardware budget).
- **$\beta\propto D^{-2}$** (`--hgq-beta-exp 2`) keeps the per-weight balance, so bit-widths stay constant and BOPs grow $\propto D^2$.

## 6. Fixed-point / HLS arithmetic

In hls4ml, every tensor is `ap_fixed<W,I>` ($I$ integer bits including sign, $W-I$ fractional bits). A dense layer computes products of weight and input types and sums them in an accumulator type.

- **Range (integer bits):** $|z_j|\le\sum_i|w_{ij}||h_i|$. Worst case $\le n\max|w|\max|h|$; random weights give typically $\sim\sigma\sqrt n\,h_{\rm rms}$ (2.1); trained, aligned weights give up to $\sim n|w||h|$ (2.2). Hence
  $$I_{\rm acc}\gtrsim\lceil\log_2\max|z|\rceil+1 .$$
  Under μP / u-μP, $z=\Theta(1)$ coordinate-wise by construction, so the required $I$ is width-independent (up to $\sqrt{\ln D}$ for extremes). SP is $\Theta(1)$ only if $\eta$ is retuned; at a transferred LR, (2.2) grows $\propto D$.
- **Resolution (fractional bits):** the product LSB is (weight LSB) × (input LSB).
  - frozen grid: the weight LSB is the constant $s2^{1-b}$;
  - auto scale / BitNet β: $\propto D^{-1/2}$;
  - u-μP folded: $m\,s\,2^{1-b}\propto D^{-1/2}$.

  Exact accumulation needs $\log_2(1/\text{LSB})$ fractional bits. Too few bits truncate small contributions, which adds up over $n$ terms.
- **Multipliers:** $m$ must be realised in hardware.
  - Powers of two (μP's $d_{\rm base}/D$ for power-of-two $D$, and all auto_po2 scales) fold exactly into the type (a shift).
  - u-μP's input multiplier $1/\sqrt{16}=1/4$ and readout multiplier $1/n$ are powers of two. The hidden multiplier carries the ReLU gain, $\sqrt{2/n}$ (`get_tensor_rule`), and is a power of two only for $n = 2\cdot4^k$ (32, 128, 512, 2048); for $n = 4^k$ (64, 256, 1024) it is irrational. Those widths, and float auto scales (`auto_float`), need a constant multiply (QKeras / hls4ml insert `ApplyAlpha`) or rounding of the folded weights: an extra, parametrisation-dependent source of Python-vs-HLS mismatch (study 6 exports both, `fixed` and `float` weight modes).
- **Inputs:** hls4ml's default `ap_fixed<16,6>` covers $\pm32$. Standardised inputs exceed this rarely, but the benchmark found BitNet pre-activations up to ~$10^5$ that needed re-sized accumulators.

Study 6 (Python vs HLS) tests the resulting hypotheses:
- **H1:** μP / u-μP keep ranges width-independent, so fixed accumulators overflow less at large $D$.
- **H2:** u-μP's non-power-of-two multipliers cost accuracy unless they are exported in wide types.

## 7. Predictions vs measurements (FP32 and quantised; README for the details)

| arm / setting | predicted $d\log\eta^*/d\log D$ | measured |
|---|---|---|
| SP, FP32 | $-1<\cdot<0$ | −0.41 |
| std LeCun / PyTorch / Glorot, FP32 | like SP, Glorot steeper | −0.53 / −0.64 / −0.76 |
| μP / u-μP, FP32 | 0 | −0.06 / −0.01 |
| μP, fixed4 auto scale | 0 at first order; > 0 if grid motion / granularity matter (§5) | +0.12 |
| u-μP, fixed4 frozen grid / auto | 0 at first order | +0.26 / +0.33 |
| μP, BitNet binary / ternary | 0 at first order; scale-invariant quantiser (§5, item 1) | +0.95 / +0.78 |
| μP, fixed4 frozen grid | 0 | −0.01 |
| HGQ, fixed β | BOPs ≈ const, bits ∝ D⁻¹–D⁻² | BOPs 10k → 5.8k, bits 0.75 → 0.01 (D = 32 → 1024) |
| HGQ, β ∝ D⁻² | bits ≈ const | bits 0.3–0.4, LR transfers within 0.001–0.01 |
| μP with γ = ½ + auto scale | flat if per-step granularity dominates; falling (∝ D^-1/2) if first order holds | study 1a (`auto_lrexp`) |
