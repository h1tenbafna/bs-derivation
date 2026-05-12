# Black-Scholes: A First-Principles Derivation

## 1. Introduction

The Black-Scholes model is one of the most celebrated results in mathematical finance, yet it is frequently treated as a formula to be memorised rather than a theorem to be understood. This document works through the derivation from first principles — starting with a stochastic model of the stock price, applying Itô's calculus, constructing a self-financing replicating portfolio, and arriving at the Black-Scholes PDE. We then solve that PDE via a change of variables to the classical heat equation, yielding the familiar closed-form expressions for European option prices.

The purpose is not to recite steps but to motivate each one: why GBM, why Itô's lemma, why does the drift vanish, and what does $N(d_2)$ actually mean? These are the questions that separate a practitioner from someone who has merely seen the formula.

---

## 2. Geometric Brownian Motion

We model the stock price $S_t$ under the real-world measure $\mathbb{P}$ as a **geometric Brownian motion (GBM)**:

$$dS_t = \mu S_t \, dt + \sigma S_t \, dW_t$$

where:
- $\mu \in \mathbb{R}$ is the drift (expected return under $\mathbb{P}$)
- $\sigma > 0$ is the volatility (annualised, constant)
- $W_t$ is a standard Brownian motion on a filtered probability space $(\Omega, \mathcal{F}, \{\mathcal{F}_t\}, \mathbb{P})$

The choice of GBM is motivated by two properties: (1) $S_t > 0$ almost surely (stock prices cannot go negative), and (2) log-returns $\ln(S_t/S_0)$ are normally distributed — a reasonable first approximation to observed equity returns.

Applying Itô's lemma to $f(S_t) = \ln S_t$:

$$d(\ln S_t) = \frac{1}{S_t} dS_t - \frac{1}{2} \frac{1}{S_t^2} (dS_t)^2 = \left(\mu - \frac{\sigma^2}{2}\right) dt + \sigma \, dW_t$$

where we used $(dW_t)^2 = dt$ (the quadratic variation of Brownian motion). Integrating:

$$S_T = S_0 \exp\!\left[\left(\mu - \frac{\sigma^2}{2}\right)T + \sigma W_T\right]$$

The $-\frac{\sigma^2}{2}$ correction is not a technicality — it is the Itô correction that keeps the expectation $\mathbb{E}[S_T] = S_0 e^{\mu T}$ consistent with the SDE. Without it, Jensen's inequality applied to the convex exponential would give the wrong answer.

---

## 3. Itô's Lemma

Let $V(S, t)$ be a twice continuously differentiable function of $S$ and $t$, representing the price of a derivative. Since $S$ is a semi-martingale, we cannot apply the classical chain rule — Brownian paths are nowhere differentiable and have non-zero quadratic variation. **Itô's lemma** is the stochastic calculus analogue of the chain rule:

$$dV = \frac{\partial V}{\partial t} dt + \frac{\partial V}{\partial S} dS + \frac{1}{2} \frac{\partial^2 V}{\partial S^2} (dS)^2$$

Substituting $dS = \mu S \, dt + \sigma S \, dW$ and $(dS)^2 = \sigma^2 S^2 \, dt$:

$$dV = \left(\frac{\partial V}{\partial t} + \mu S \frac{\partial V}{\partial S} + \frac{1}{2} \sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right) dt + \sigma S \frac{\partial V}{\partial S} \, dW_t$$

The extra term $\frac{1}{2} \sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}$ — absent in classical calculus — arises because Brownian motion accumulates quadratic variation at rate 1 per unit time. This term is the mathematical origin of **Gamma** in derivatives pricing.

---

## 4. The Replicating Portfolio

Consider a portfolio $\Pi_t$ consisting of:
- $\Delta$ units of the stock (the **delta hedge**)
- A position in the option: short one unit of $V$

$$\Pi_t = -V + \Delta \cdot S$$

The portfolio is **self-financing** — no cash is injected or withdrawn; changes in portfolio value come only from price movements, not external flows. The change in portfolio value over $dt$ is:

$$d\Pi = -dV + \Delta \, dS$$

Substituting Itô's lemma for $dV$:

$$d\Pi = -\left(\frac{\partial V}{\partial t} + \mu S \frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right)dt - \sigma S \frac{\partial V}{\partial S} \, dW + \Delta(\mu S \, dt + \sigma S \, dW)$$

**Key step:** Choose $\Delta = \frac{\partial V}{\partial S}$ — the **delta of the option**. This eliminates the stochastic $dW$ terms:

$$d\Pi = -\left(\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right)dt$$

The portfolio is now **locally riskless** over $[t, t+dt]$. The drift $\mu$ has disappeared entirely — this is the profound insight of Black-Scholes: the option price does not depend on the investor's view of expected returns.

> In practice, this continuous rebalancing is approximated by delta-hedging at discrete intervals — the source of **hedging error** (also called **P&L noise**) in real derivatives books. The residual risk from discrete rebalancing scales as $\frac{1}{2}\Gamma \sigma^2 S^2 (\delta t)^2$ and is a primary cost in running a derivatives trading desk.

---

## 5. Deriving the Black-Scholes PDE

By no-arbitrage, a riskless portfolio must earn the risk-free rate $r$:

$$d\Pi = r \Pi \, dt = r(-V + \Delta S) \, dt$$

Setting the two expressions for $d\Pi$ equal:

$$-\left(\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right)dt = r\left(-V + \frac{\partial V}{\partial S} \cdot S\right)dt$$

Rearranging:

$$\boxed{\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + r S \frac{\partial V}{\partial S} - rV = 0}$$

This is the **Black-Scholes PDE**. It holds for any European derivative on $S$ (call, put, digital, barrier) subject to the appropriate terminal and boundary conditions. The PDE is deterministic — the randomness has been hedged away. Crucially, $\mu$ does not appear; only the risk-free rate $r$ does.

Terminal condition for a European call with strike $K$:

$$V(S, T) = \max(S - K, 0)$$

Boundary conditions:

$$V(0, t) = 0, \qquad V(S, t) \sim S - Ke^{-r(T-t)} \text{ as } S \to \infty$$

---

## 6. Solving the PDE: Change of Variables to the Heat Equation

The Black-Scholes PDE is a **degenerate parabolic PDE** — it resembles the heat equation but with variable coefficients. We transform it to the classical heat equation:

$$\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial x^2}$$

which has a well-known fundamental solution.

**Substitutions** (in sequence):

**Step 1:** Let $x = \ln(S/K)$, $\tau = \frac{1}{2}\sigma^2(T - t)$, and $k = 2r/\sigma^2$.

**Step 2:** Write $V(S,t) = K \cdot v(x, \tau)$. The PDE becomes:

$$\frac{\partial v}{\partial \tau} = \frac{\partial^2 v}{\partial x^2} + (k-1)\frac{\partial v}{\partial x} - kv$$

**Step 3:** Remove the first-order and zeroth-order terms via:

$$v(x, \tau) = e^{\alpha x + \beta \tau} u(x, \tau)$$

with $\alpha = -\frac{1}{2}(k-1)$ and $\beta = -\frac{1}{4}(k+1)^2$. After substitution, $u$ satisfies the pure heat equation:

$$\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial x^2}$$

**Step 4:** The initial condition (from the terminal payoff of the call) becomes:

$$u(x, 0) = \max\!\left(e^{\frac{1}{2}(k+1)x} - e^{\frac{1}{2}(k-1)x}, 0\right)$$

**Step 5:** The fundamental solution of the heat equation on $\mathbb{R}$ is:

$$u(x, \tau) = \frac{1}{2\sqrt{\pi\tau}} \int_{-\infty}^{\infty} u(s, 0) \, e^{-(x-s)^2/(4\tau)} \, ds$$

Evaluating this integral — completing the square in the exponent twice — yields two Gaussian integrals of the form $\int_{-a}^{\infty} e^{-\frac{1}{2}z^2} dz = \sqrt{2\pi}\, N(a)$, where $N$ is the standard normal CDF.

---

## 7. The Closed-Form Solution

Reversing all substitutions, the European call price is:

$$\boxed{C(S, K, T, r, \sigma) = S \cdot N(d_1) - K e^{-rT} \cdot N(d_2)}$$

where:

$$d_1 = \frac{\ln(S/K) + \left(r + \frac{\sigma^2}{2}\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

The European put price follows from **put-call parity**:

$$P = C - S + Ke^{-rT} = Ke^{-rT} N(-d_2) - S \cdot N(-d_1)$$

Put-call parity is a model-free relationship derivable purely from no-arbitrage — it holds for any model, not just Black-Scholes, and is the first identity tested in any derivatives pricing system.

---

## 8. Risk-Neutral Pricing Interpretation

The Black-Scholes formula has an elegant probabilistic interpretation under the **risk-neutral measure** $\mathbb{Q}$, obtained by Girsanov's theorem with Radon-Nikodým derivative:

$$\frac{d\mathbb{Q}}{d\mathbb{P}} = \exp\!\left(-\frac{\mu - r}{\sigma} W_T - \frac{1}{2}\left(\frac{\mu - r}{\sigma}\right)^2 T\right)$$

Under $\mathbb{Q}$, the stock price follows:

$$dS_t = r S_t \, dt + \sigma S_t \, d\tilde{W}_t$$

where $\tilde{W}_t = W_t + \frac{\mu - r}{\sigma} t$ is a $\mathbb{Q}$-Brownian motion (the **market price of risk** $\lambda = (\mu - r)/\sigma$ is absorbed into the measure change).

The option price is the **discounted expectation under $\mathbb{Q}$**:

$$C = e^{-rT} \mathbb{E}^{\mathbb{Q}}\!\left[\max(S_T - K, 0)\right]$$

Evaluating this expectation directly:

$$C = e^{-rT} \mathbb{E}^{\mathbb{Q}}[S_T \mathbf{1}_{S_T > K}] - e^{-rT} K \, \mathbb{Q}(S_T > K)$$

- $\mathbb{Q}(S_T > K) = N(d_2)$ — the **risk-neutral probability** the call expires in the money.
- $\mathbb{E}^{\mathbb{Q}}[S_T \mathbf{1}_{S_T > K}] = S_0 e^{rT} N(d_1)$, via a change to the **stock measure** (using $S_T e^{-rT}$ as the new numeraire).

Therefore $N(d_2)$ is the risk-neutral probability of exercise, and $N(d_1)$ is the delta of the option under the stock measure. This is why $\Delta = N(d_1)$, not $N(d_2)$ — the delta incorporates the numeraire change.

> In a live trading context, $N(d_2)$ is directly related to the expected cost of the hedge at expiry and appears explicitly in the **theta** and **rho** of the option. Traders often monitor $N(d_2)$ as a quick proxy for the probability that a near-expiry option will be exercised.

---

## 9. The Greeks: Sensitivities of the Price

The Greeks measure how the option price responds to small changes in model inputs. They are the primary risk management tools on any derivatives desk.

| Greek | Definition | Closed Form |
|-------|-----------|-------------|
| $\Delta$ (Delta) | $\partial C / \partial S$ | $N(d_1)$ |
| $\Gamma$ (Gamma) | $\partial^2 C / \partial S^2$ | $N'(d_1) / (S\sigma\sqrt{T})$ |
| $\mathcal{V}$ (Vega) | $\partial C / \partial \sigma$ | $S N'(d_1) \sqrt{T}$ |
| $\Theta$ (Theta) | $\partial C / \partial t$ | $-\frac{S N'(d_1) \sigma}{2\sqrt{T}} - rKe^{-rT}N(d_2)$ |
| $\rho$ (Rho) | $\partial C / \partial r$ | $KTe^{-rT}N(d_2)$ |

where $N'(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}$ is the standard normal PDF.

The **Black-Scholes PDE** itself can be rewritten in terms of Greeks as:

$$\Theta + \frac{1}{2}\sigma^2 S^2 \Gamma + rS\Delta - rV = 0$$

This is the fundamental **P&L identity** of a delta-hedged book: time decay (Theta) is funded by the convexity profit (Gamma) earned from the stock's realised volatility.

---

## 10. Limitations of the Model

The Black-Scholes model is a foundational benchmark, not a description of reality. Its key assumptions break down in practice:

1. **Constant volatility.** Implied volatility extracted from option markets exhibits a **volatility smile/skew** — contradicting the flat surface assumed by Black-Scholes. Stochastic volatility models (Heston, SABR) and local volatility models (Dupire) address this.

2. **Log-normality.** Equity returns exhibit **fat tails** (excess kurtosis) and **negative skew** — particularly important for crash risk pricing. Jump-diffusion models (Merton 1976) add a Poisson jump process to capture this.

3. **Continuous trading.** Perfect hedging requires continuous rebalancing. In practice, hedging is discrete, transaction costs are non-zero, and bid-ask spreads create a hedging band. This introduces **hedging error** that is not captured by the model.

4. **No dividends.** The base model assumes a non-dividend-paying stock. The extension to continuous dividends replaces $r$ with $r - q$ (where $q$ is the dividend yield) and is standard in equity derivatives.

5. **Constant risk-free rate.** For longer-dated options or in interest rate derivatives, the assumption of a constant discount rate is untenable. Full term-structure models (Hull-White, LMM) are required.

Despite these limitations, Black-Scholes remains the universal **quoting convention** in option markets. Traders quote prices in terms of **implied volatility** — the $\sigma$ that equates the Black-Scholes formula to the observed market price — precisely because it isolates the model-dependent component.

---

## References

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities*. Journal of Political Economy, 81(3), 637–654.
- Merton, R. C. (1973). *Theory of Rational Option Pricing*. Bell Journal of Economics and Management Science, 4(1), 141–183.
- Shreve, S. E. (2004). *Stochastic Calculus for Finance II: Continuous-Time Models*. Springer.
- Hull, J. C. (2022). *Options, Futures, and Other Derivatives* (11th ed.). Pearson.
- Wilmott, P., Howison, S., & Dewynne, J. (1995). *The Mathematics of Financial Derivatives*. Cambridge University Press.
