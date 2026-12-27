---
title: "Unifying theory of Linear Dynamical Systems"
date: 2026-12-14
tags: ["control theory", "system identification", "behavioral systems theory", "stochastic differential equations"]
categories: ["control theory"]
author: "Daniel López Montero"
showToc: true
draft: true
description: "A linear system can be written using three equivalent representations."
ShowWordCount: false
ShowReadingTime: true
comments: true
TocOpen: true
UseHugoToc: true
editPost:
    URL: "https://github.com/dani2442/dani2442.github.io/blob/main/content"
    Text: "Suggest Changes" # edit text
    appendFilePath: true # to append file path to Edit link
---

Dynamical systems are everywhere in statistics and probability (time series, state-space models, Markov chains), in control theory (linear systems, ODEs, PDEs, SDEs) and in machine learning (Gaussian processes, recurrent neural networks, diffusion models). 

In the 1990s, Jan Willems introduced the Behavioral theory, which offers a way to study linear dynamical systems using the same tools as in standard linear algebra.

For instance, in linear algebra, we may consider a system of equations
$$ Ax=b, $$
where the entries of $A$ and $b$ are real numbers and the unknown $x$ is a vector. 
Now consider the following dynamical system
$$ \ddot x+3\dot x+x=b, $$
where the unknown $x$ is a function of time. We can interpret this as a system of differential equations written as
$$ A(D)\,x=b,\qquad A(D)=D^2+3D+1\in\mathbb{R}[D]. $$
where $D$ is the differentiation operator. And again, this is a linear equation and the solutions form a vector space. The only difference is that the entries of the matrix are now polynomials in $D$ instead of real numbers. 

A very useful application of this analogy is to describe the solutions. As in linear algebra, there are two ways:
- **Implicitly**, by the equations they satisfy: this is the natural form for system identification, where we observe trajectories and fit the coefficients of the equations.
- **explicitly**, when the system is underdetermined, we express the solutions in terms of a free signal: this is the natural form for generating trajectories, since every choice of the signal gives a valid one. 
<!-- The implicit form always exists, but the explicit one exists only for *controllable* systems (§2). -->

The following table shows a list of popular linear dynamical systems: finite and inifnite-dimensional and stochastic and deterministic, fully and partially observed systems, discrete and continuous-time systems.


[![Table of linear models in four representations, state-space, input/output, regression and image: OU, AR, ARX, ARMA, ARMAX, ARIMA, Markov chain, OE and LTI systems, the stochastic heat, Schrödinger, advection–diffusion–reaction and plate equations, the boundary-controlled wave, transport and heat equations, and the Matérn field](io_image_models.png)](io_image_models.png)

<!-- In this post I want to give a unified view of linear dynamical systems. Every linear dynamical system with constant coefficients can be described in three equivalent ways:
1. As a state-space model.
2. As a polynomial differential equation between input and output.
3. As a linear regression of the highest derivative of the output on the lower ones.

Each representation has its own advantages. The state-space model is easy to interpret and fast to simulate, but it contains the state, which is not observed. The regression is linear in the unknown coefficients and can be fitted to data.

The table below shows the three representations on the usual model classes, from linear systems in finite dimensions to stochastic PDEs in infinite dimensions. I use continuous time, but everything here applies to discrete time as well, with the shift in the place of the derivative. -->

<!-- 

The table reads Theorem 1 on the usual model classes. The names are those of
discrete-time system identification [7], where the shift takes the place of
$D$; the first rows in continuous time are the CARMA processes [8]. In the
finite-dimensional rows the state has dimension $n$ (and $1$ for OU); the
symbol $\infty$ marks an infinite-dimensional state. -->


<!-- 
The three representations inform each other. For a state-space model with a state of dimension $n$, if $(A,C)$ is observable, the input/output equation has order $n$, and $(A,B)$ is controllable if and only if the polynomials $P$ and $Q$ of the input/output equation are coprime. The rest of the post explains why, with the behavioral approach of Willems, in which a system is a set of trajectories and the representations are different ways of describing it. §1 introduces behaviors and their kernel, image and latent variable representations, §2 states the main theorem, and §3 goes back to state space. The proofs are in [Appendix A](#appendix-a-proofs). -->


## 1. Behaviors and their representations

In the behavioral approach of Willems [1, 2], a system is not a set of
equations but the set of trajectories that the equations allow, its
*behavior*, and the equations are only one way of representing it. There are
no inputs and outputs to begin with: all the variables that the model is about
are stacked in one signal $w$. For a model with input $u$ and output $y$,
$w=(y,u)$.

To cover ODEs and PDEs at once, let the signals be smooth functions of $N$
independent variables $\zeta=(\zeta_1,\dots,\zeta_N)$, and let $\mathcal{A}$ be
the ring of real polynomials in $N$ indeterminates:
$$
\mathcal{E}:=C^\infty(\mathbb{R}^N),
\qquad
\mathcal{A}:=\mathbb{R}[s_1,\dots,s_N].
$$
For $N=1$, $\zeta$ is time and $\mathcal{A}=\mathbb{R}[s]$; for a field on
time and $d$ space variables, $N=1+d$. Replacing each $s_j$ by
$\partial_j:=\partial/\partial\zeta_j$ turns a polynomial $a$ into a
differential operator $a(\partial)$ with constant coefficients (for $N=1$,
$\partial_1=D$), and a $g\times k$ *polynomial matrix* $R$ into an operator
$R(\partial):\mathcal{E}^k\to\mathcal{E}^g$, with
$(R(\partial)w)_i=\sum_jr_{ij}(\partial)\,w_j$. For instance,
$R=[\,s^2+3s+1\ \ {-(s+2)}\,]$ gives $R(D)(y,u)=\ddot y+3\dot y+y-\dot u-2u$,
and the solutions of $R(D)w=0$ form the behavior $\ker R(D)$.


In general, a *behavior* is any subset $\mathcal{B}\subseteq\mathcal{E}^k$:
the model is the set of trajectories it allows, and nothing more is required
of it [1]. The behaviors of this post are the solution sets of linear PDEs
with constant coefficients, and they can be represented in three ways.

> **Definition (representations).** A behavior $\mathcal{B}\subseteq\mathcal{E}^k$ has
>
> - a *kernel representation* if $\mathcal{B}=\{w:\ R(\partial)\,w=0\}$,
> - an *image representation* if $\mathcal{B}=\{w:\ w=M(\partial)\,\ell\ \text{ for some }\ell\in\mathcal{E}^q\}$,
> - a *latent variable representation* if $\mathcal{B}={\{w:\ R(\partial)\,w=M(\partial)\,\ell\ \text{ for some }\ell\in\mathcal{E}^q\}}$,
>
> for polynomial matrices $R$ with $k$ columns and $M$ with $q$ columns, with the same number of rows in the last case.

The signals $\ell$ are *latent variables*, such as the state of a state-space
model. In an image representation they are free and parametrize the behavior.
Kernel and image representations are the latent variable representations with
$M=0$ and with $R=I$.

In these terms, the state-space column of the table, without noise, is a
latent variable representation of $w=(y,u)$, with the state as latent
variable:
$$ \begin{bmatrix}0&B\\1&0\end{bmatrix}\begin{bmatrix}y\\u\end{bmatrix}=\begin{bmatrix}DI-A\\C\end{bmatrix}x . $$
The input/output column $P(D)\,y=Q(D)\,u$ is a kernel representation with the
single row $R=[\,P\ \ {-Q}\,]$, and the regression is the same row, normalized
so that the coefficient of $D^ny$ is $1$. Eliminating the state gives this row
when $(A,C)$ is observable (§3). The image column is empty in the rows without
an input, because an image representation exists only for controllable systems
(§2). The noise is left out of this classification: a white noise is one more
latent variable, and a free noise can produce any pair $(y,u)$, so as a set of trajectories the
noisy model says nothing; what it constrains is the law of $\epsilon$.


## 2. Controllability

Which behaviors have which representations? The answer involves
controllability, which in this setting is a property of the trajectories
alone.

> **Definition (controllability).** A behavior $\mathcal{B}$ is *controllable* if any two of its trajectories can be patched together: for all $w_1,w_2\in\mathcal{B}$ and all open sets $O_1,O_2\subset\mathbb{R}^N$ with disjoint closures, there is a $w\in\mathcal{B}$ that equals $w_1$ on $O_1$ and $w_2$ on $O_2$.

For $N=1$, take $O_1=(-\infty,0)$ and $O_2=(t_1,\infty)$: whatever the system
did in the past, it can still be steered, after a transition of length $t_1$,
onto any other of its trajectories. No state, input or output is mentioned.

The criterion for controllability is algebraic. For $\mathcal{B}=\ker R(\partial)$,
let $\mathbf{R}\subseteq\mathcal{A}^k$ be the module generated by the rows
$r_i$ of $R$: the combinations $\sum_ic_ir_i$ with $c_i\in\mathcal{A}$, which
are the equations that follow from $R(\partial)w=0$ by differentiating and
adding. The quotient $\mathcal{A}^k/\mathbf{R}$ is *torsion-free* if
$$
a\,p\in\mathbf{R}\ \text{ with }\ a\in\mathcal{A},\ a\neq0,\ p\in\mathcal{A}^k
\quad\Longrightarrow\quad
p\in\mathbf{R}.
$$
If $ap\in\mathbf{R}$, then for every $w\in\mathcal{B}$ the signal
$z:=p(\partial)w$ satisfies $a(\partial)z=0$: it evolves on its own, and
nothing in the system can steer it. Torsion-free says that such a $z$ is zero on the whole behavior.

> **Theorem (kernel, image, latent variables).** Let $\mathcal{B}\subseteq\mathcal{E}^k$ be a behavior.
>
> **(a) Elimination.** If $\mathcal{B}$ has a latent variable representation, it has a kernel representation.
>
> **(b)** If $\mathcal{B}$ has an image representation, it has a kernel representation, and it is controllable.
>
> **(c)** If $\mathcal{B}=\ker R(\partial)$, the following are equivalent: $\mathcal{B}$ has an image representation; $\mathcal{B}$ is controllable; $\mathcal{A}^k/\mathbf{R}$ is torsion-free.

In short, as classes of behaviors,
$$
\text{image}\;=\;\text{controllable kernel}\;\subsetneq\;\text{kernel}\;=\;\text{latent variable}.
$$
For $N=1$ the theorem is due to Willems [1], and for general $N$ to Pillai and
Shankar [3]; the proofs are in [Appendix A](#appendix-a-proofs). Two examples:

- **A system that is not controllable.** The behavior of $\dot y=-y$ is
  $\ker(D+1)=\{ce^{-t}:c\in\mathbb{R}\}$. The past of a trajectory determines
  its future, so there is nothing to patch, and indeed $\mathcal{A}/(s+1)$ is
  not torsion-free: take $p=1$ and $a=s+1$. This behavior has no image
  representation, so the inclusion above is strict.
- **Vector calculus.** For $N=3$, a smooth field on $\mathbb{R}^3$ has zero
  curl if and only if it is a gradient, and zero divergence if and only if it
  is a curl: $\ker(\operatorname{curl})=\operatorname{im}(\operatorname{grad})$
  and $\ker(\operatorname{div})=\operatorname{im}(\operatorname{curl})$. These
  are instances of (c), and the potentials are the latent variables.

The proofs of (a) and (b) are constructive. The proof of (a) multiplies the
equations $R(\partial)w=M(\partial)\ell$ by every combination that removes the
latent variables. These combinations are the rows $\eta$ with $\eta M=0$, the
*relations* between the rows of $M$. They form a module with finitely many
generators, and stacking the generators in a matrix $S$ gives the kernel
representation $\mathcal{B}=\ker\,(SR)(\partial)$. The proof of (b) cuts and
pastes the latent variables of an image representation with a smooth step.
They are free, so the constraints on $w$ take care of themselves.


## 3. Back to state space

For ODEs, $N=1$, the theorem can be read on a state-space model
$\dot x=Ax+Bu$, $y=Cx$, with state $x\in\mathbb{R}^n$, input
$u\in\mathbb{R}^m$ and one output $y\in\mathbb{R}$. First, the input/output
equation is what elimination produces.

> **Proposition (eliminating the state).** Let $(A,C)$ be observable, and let
> $$ P(s):=\det(sI-A),\qquad Q(s):=C\operatorname{adj}(sI-A)\,B. $$
> Then the behavior of $(y,u)$ is $\ker\,[\,P(D)\ \ {-Q(D)}\,]$: a smooth pair $(y,u)$ satisfies $P(D)\,y=Q(D)\,u$ if and only if $y=Cx$ for a solution $x$ of $\dot x=Ax+Bu$.

Here $\operatorname{adj}$ is the adjugate matrix, so that
$Q/P=C(sI-A)^{-1}B$ is the transfer function.

For ODEs, the torsion-free criterion of (c) becomes a rank test.

> **Corollary (rank test).** Let $N=1$. The behavior $\ker R(D)$ is controllable if and only if the rank of the complex matrix $R(\lambda)$ is the same for all $\lambda\in\mathbb{C}$.

**Kalman controllability.** For $\dot x=Ax+Bu$ take $w=(x,u)$ and
$R=[\,sI-A\ \ {-B}\,]$. Patching a trajectory on $(-\infty,0)$ with another one
on $(t_1,\infty)$ steers one state to another, so a controllable behavior is
controllable in the sense of Kalman; the converse holds as well [2, Ch. 5].
The corollary then gives the Hautus test:
$$
\operatorname{rank}\,[\,\lambda I-A\ \ \ B\,]=n\qquad\text{for all }\lambda\in\mathbb{C}.
$$
The torsion is visible when the test fails: there is a row $v^\top\neq0$ with
$v^\top A=\lambda v^\top$ and $v^\top B=0$, and then $z=v^\top x$ satisfies
$\dot z=\lambda z$ whatever the input does (if $\lambda$ is not real, $z$ is
complex, and its real and imaginary parts obey a real equation of order two).

**Input/output.** The same test on the single row $[\,P\ \ {-Q}\,]$ of the
proposition gives the claim of the introduction.

> **Corollary (coprimeness).** Let $(A,C)$ be observable. Then $(A,B)$ is controllable if and only if $P$ and the entries of $Q$ have no common root. In that case the behavior of $(y,u)$ has an image representation; with one input, it is
> $$ y=Q(D)\,\ell,\qquad u=P(D)\,\ell . $$

This explains the two assumptions under the table. Observability makes the
order of the input/output equation equal to $n$. Controllability makes $P$ and
$Q$ coprime, so that the transfer function $Q/P$ has no cancellations and the
system has an image representation.

<!-- 
## 4. Beyond finite dimensions

In the last rows of the table the signals depend on a space variable $\xi$.
Four different things happen there.

**Fields: SHE, ADR, Plate.** The whole field $y(t,\xi)$ is observed, and the
equation is a polynomial in $D$ and in the space derivatives; for the
stochastic heat equation, $P=s+a-\kappa\Delta$. Without noise, this is the
setting of §1 with $N=1+d$ and
$\mathcal{A}=\mathbb{R}[s_0,s_1,\dots,s_d]$, with $s_0$ for $\partial_t$ and $s_i$ for $\partial_{\xi_i}$,
and the theorem of §2 applies as it stands. The window now contains space derivatives
such as $\Delta y$, and it is still finite. A hidden part of the state can be
eliminated as well. If the entries of $A$, $B$ and $C$ are polynomials in the space
derivatives, the identity
$\operatorname{adj}(sI-A)\,(sI-A)=\det(sI-A)\,I$ still holds over
$\mathcal{A}$, and the proof of the proposition of §3 can be repeated: on the whole space, the
behavior of $(y,u)$ is the kernel of $[\,P\ \ {-Q}\,]$ with $P=\det(sI-A)$ and
$Q=C\operatorname{adj}(sI-A)\,B$, provided that $P$ and the entries of
$C\operatorname{adj}(sI-A)$ have no common factor. This condition takes the
place of observability.

**Boundary observation: Wave, Delay.** Only a boundary value of the field is
measured, and eliminating the field no longer gives a polynomial:
$P(s)=s\sinh s$ for the wave equation and $P(s)=e^{\tau s}$ for the transport
equation. These are entire functions, not elements of $\mathcal{A}$, so the
theory above does not cover them, and no finite window of derivatives exists.
But waves travel at finite speed. Since $2e^{-s}\,s\sinh s=s\,(1-e^{-2s})$ and
$e^{-\tau D}$ is the shift by $\tau$, the equation $P(D)\,y=u$ of the wave row
is the same as
$$
Dy(t)=Dy(t-2)+2\,u(t-1).
$$
The window is finite once shifts are allowed next to derivatives: what arrives
at $\xi=0$ is the wave sent from $\xi=1$ one unit of time ago, plus what was
there two units ago and has come back after a round trip.

**Heat.** Here $P(s)=\sqrt{s}\,\sinh\sqrt{s}=\sum_{j\ge0}s^{j+1}/(2j+1)!$.
Heat propagates at infinite speed, and there is no finite window, with or
without shifts, so the regression column is empty. A finite window would make
$P$ a ratio of two finite sums of terms $s^je^{-\tau s}$, and such a ratio
grows like $s^je^{\alpha s}$ along the positive real axis, whereas
$P(s)\sim\tfrac12\sqrt{s}\,e^{\sqrt{s}}$. The underlying reason is that the derivatives of the output
are the Taylor coefficients of the hidden profile, formally
$x(t,\xi)=\sum_{j\ge0}D^jy(t)\,\xi^{2j}/(2j)!$, and all of them are needed.

**Matérn.** This field has no time variable: it solves
$(\Delta-\kappa^2)\,y=\sigma\dot W$ in $\xi\in\mathbb{R}^d$ alone. It has a
kernel representation and a regression, of $\Delta y$ on $y$. For $d\ge2$ it
has no well-posed state-space form: the operator is elliptic, so the Cauchy
problem is ill-posed in every direction, and no variable can play the role of
time. For $d=1$ the equation is an ODE in $\xi$: it is the AR row with $n=2$
and $P(s)=s^2-\kappa^2$, with $\xi$ in the place of time.
 -->

## References

[1] J. C. Willems. Paradigms and puzzles in the theory of dynamical systems. *IEEE Transactions on Automatic Control* **36** (1991) 259–294.

[2] J. W. Polderman and J. C. Willems. *Introduction to Mathematical Systems Theory: A Behavioral Approach*. Springer, 1998.

[3] H. K. Pillai and S. Shankar. A behavioral approach to control of distributed systems. *SIAM Journal on Control and Optimization* **37** (1999) 388–408.

[4] U. Oberst. Multidimensional constant linear systems. *Acta Applicandae Mathematicae* **20** (1990) 1–175.

[5] L. Hörmander. *An Introduction to Complex Analysis in Several Variables*. 3rd ed., North-Holland, 1990.

[6] T. Kailath. *Linear Systems*. Prentice-Hall, 1980.

[7] L. Ljung. *System Identification: Theory for the User*. 2nd ed., Prentice Hall, 1999.

[8] P. J. Brockwell. Continuous-time ARMA processes. In *Stochastic Processes: Theory and Methods*, Handbook of Statistics **19**, Elsevier, 2001, 249–276.

[9] R. Guidorzi. Canonical structures in the identification of multivariable systems. *Automatica* **11** (1975) 361–374.


## Appendix A: Proofs {#appendix-a-proofs}

The proofs follow Pillai and Shankar [3]: (a) is their Corollary 1, the
controllability in (b) is their Proposition 2, and (c) combines it with their
Theorems 2 and 3. The analysis is concentrated in three facts about the signal
space $\mathcal{E}$. Everything else is algebra over $\mathcal{A}$.

### A.1 Three facts about smooth signals {#a1-three-facts}

> **Fact 1 (solvability).** Let $M$ be a matrix over $\mathcal{A}$ with $g$ rows, and let $f\in\mathcal{E}^g$. The equation $M(\partial)\,\ell=f$ has a solution $\ell$ if and only if $\eta(\partial)f=0$ for every row $\eta\in\mathcal{A}^g$ with $\eta M=0$.

> **Fact 2 (the behavior determines the equations).** Let $\mathcal{B}=\ker R(\partial)$ and $p\in\mathcal{A}^k$. If $p(\partial)w=0$ for every $w\in\mathcal{B}$, then $p\in\mathbf{R}$.

> **Fact 3 (no compactly supported solutions).** If $a\in\mathcal{A}$ is not zero and a compactly supported $f\in\mathcal{E}$ satisfies $a(\partial)f=0$, then $f=0$.

In Facts 1 and 2 the converse is immediate: if $M(\partial)\ell=f$ and
$\eta M=0$, then $\eta(\partial)f=(\eta M)(\partial)\ell=0$, and every
$p\in\mathbf{R}$ vanishes on $\mathcal{B}$. Fact 1 says that these obvious
compatibility conditions on $f$ are the only ones, and Fact 2 that the only
equations satisfied by the whole behavior are consequences of the ones that
define it.

For $N=1$, Facts 1 and 2 follow from the Smith normal form of a polynomial
matrix, and they are proved in [§A.2](#a2-facts-1-and-2-for-odes).
For $N\ge2$ they are deep theorems, which we take for granted, as Pillai and
Shankar do: Fact 1 is the fundamental principle of Ehrenpreis and Palamodov
[5, Theorem 7.6.13] and Fact 2 is due to Oberst [4]. Fact 3 is elementary for
every $N$.

*Proof of Fact 3.* The Fourier transform
$\hat f(\omega)=\int_{\mathbb{R}^N}f(\zeta)\,e^{-i\langle\omega,\zeta\rangle}\,d\zeta$
is a continuous function of $\omega\in\mathbb{R}^N$, and it turns
$a(\partial)f=0$ into $a(i\omega)\,\hat f(\omega)=0$. The polynomial
$\omega\mapsto a(i\omega)$ is not zero, so it cannot vanish on an open set.
Hence $\hat f$ vanishes on a dense set, so everywhere, and $f=0$.
$\blacksquare$

The signal space matters. Among compactly supported smooth functions on
$\mathbb{R}$, the image of $D$ is the set of functions with zero integral, and
this is not the kernel of any differential operator: by Fact 3, a nonzero
operator has kernel $\{0\}$ there. So (a) and the first half of (b) fail for
compactly supported signals. They do hold for distributions in place of smooth
functions [3].

### A.2 Facts 1 and 2 for ODEs {#a2-facts-1-and-2-for-odes}

Let $N=1$, so that $\mathcal{A}=\mathbb{R}[s]$ and $\mathcal{E}=C^\infty(\mathbb{R})$.
Every matrix $M$ over $\mathbb{R}[s]$ has a *Smith form* [6, Ch. 6]:
$$
M=U\begin{bmatrix}\Gamma&0\\0&0\end{bmatrix}Z,
\qquad
\Gamma=\operatorname{diag}(d_1,\dots,d_r),
$$
where the $d_i$ are nonzero polynomials and the square matrices $U$ and $Z$
are *unimodular*: their inverses are again polynomial matrices. It is Gaussian
elimination with the Euclidean algorithm in the place of division: row and
column operations bring an entry of least degree to the corner and clear its
row and its column. We use it together with two elementary facts.

- A unimodular $U$ gives a bijection $U(D)$ of $\mathcal{E}^g$, with inverse
  $U^{-1}(D)$.
- For a nonzero polynomial $d$ and a smooth $h$, the scalar equation
  $d(D)\,v=h$ has a smooth solution on $\mathbb{R}$, by variation of
  constants, and the kernel of $d(D)$ has dimension $\deg d$.

*Proof of Fact 1 for $N=1$.* Put $h:=U^{-1}(D)f$ and $v:=Z(D)\ell$. Then
$M(D)\ell=f$ is equivalent to
$$
d_i(D)\,v_i=h_i\quad(i\le r),
\qquad
0=h_i\quad(i>r).
$$
The first $r$ equations can always be solved for $v$, and then
$\ell=Z^{-1}(D)v$. So $M(D)\ell=f$ has a solution if and only if $h_i=0$ for
$i>r$, that is, $\eta_i(D)f=0$, where $\eta_i$ is row $i$ of $U^{-1}$.
These rows satisfy $\eta_iM=0$, because row $i$ of
$U^{-1}M=\begin{bmatrix}\Gamma&0\\0&0\end{bmatrix}Z$ is zero for $i>r$. Hence
if $\eta(D)f=0$ for every $\eta$ with $\eta M=0$, the equation has a
solution. $\blacksquare$

*Proof of Fact 2 for $N=1$.* Let $R$ have $g$ rows and write
$R=U\begin{bmatrix}\Gamma&0\\0&0\end{bmatrix}Z$. Then $w\in\ker R(D)$ if and
only if $v:=Z(D)w$ satisfies $d_i(D)v_i=0$ for $i\le r$, with no condition on
$v_i$ for $i>r$. Let $p(D)$ vanish on $\ker R(D)$ and put
$\tilde p:=pZ^{-1}$, so that $\tilde p(D)v=p(D)w=0$ for all such $v$.

For $i>r$, take $v$ with $v_i=e^{\lambda t}$ and all other components zero:
then $\tilde p_i(\lambda)=0$ for every $\lambda$, so $\tilde p_i=0$.

For $i\le r$, take $v$ with $v_i\in\ker d_i(D)$ and all other components zero:
$\tilde p_i(D)$ vanishes on $\ker d_i(D)$. Divide,
$\tilde p_i=c_id_i+\rho_i$ with $\deg\rho_i<\deg d_i$. Then $\rho_i(D)$
vanishes on $\ker d_i(D)$ too. If $\rho_i$ were not zero, its kernel would
have dimension $\deg\rho_i$ and contain a space of dimension $\deg d_i$, which
is larger. So $\rho_i=0$.

Therefore $\tilde p=(c_1d_1,\dots,c_rd_r,0,\dots,0)$, and with
$c:=(c_1,\dots,c_r,0,\dots,0)\in\mathcal{A}^g$,
$$
p=\tilde p\,Z=c\begin{bmatrix}\Gamma&0\\0&0\end{bmatrix}Z=c\,U^{-1}R\in\mathbf{R}.
\qquad\blacksquare
$$

### A.3 Proof of the theorem {#a3-proof-of-the-theorem}

*Proof of (a).* Let
$\mathcal{B}=\{w:\ R(\partial)w=M(\partial)\ell\ \text{for some }\ell\}$,
where $R$ and $M$ have $g$ rows, and let
$$
\mathbf{S}:=\{\eta\in\mathcal{A}^g:\ \eta M=0\}
$$
be the module of relations between the rows of $M$. By Fact 1 with
$f=R(\partial)w$,
$$
w\in\mathcal{B}
\iff
\eta(\partial)\,R(\partial)\,w=0\ \text{ for all }\eta\in\mathbf{S}.
$$
The ring $\mathcal{A}$ is Noetherian by Hilbert's basis theorem, so
$\mathbf{S}$ is generated by finitely many rows. Stacking them in a matrix $S$
gives $\mathcal{B}=\ker\,(SR)(\partial)$. $\blacksquare$

*Proof of (b).* An image representation $w=M(\partial)\ell$ is a latent
variable representation with $R=I$, so (a) gives a kernel representation. For
controllability, let $w_1=M(\partial)\ell_1$ and $w_2=M(\partial)\ell_2$, and
let $O_1,O_2$ be open sets with disjoint closures. Choose a smooth function
$\chi$ that equals $1$ on $O_1$ and $0$ on $O_2$, and put
$$
w:=M(\partial)\big(\chi\,\ell_1+(1-\chi)\,\ell_2\big)\in\mathcal{B}.
$$
A differential operator is local. On the open set $O_1$ the latent variable
equals $\ell_1$, so $w=M(\partial)\ell_1=w_1$ there, and in the same way
$w=w_2$ on $O_2$. $\blacksquare$

*Proof of (c).* An image representation implies controllability by (b). The
other two implications close the circle.

**Controllable ⇒ torsion-free.** Let $\mathcal{B}=\ker R(\partial)$ be
controllable, and let $ap\in\mathbf{R}$ with $a\neq0$. Fix $w\in\mathcal{B}$
and a point $\zeta_0\in\mathbb{R}^N$. Patch $w$ on the ball
$O_1=\{\zeta:|\zeta-\zeta_0|<1\}$ with the zero trajectory on
$O_2=\{\zeta:|\zeta-\zeta_0|>2\}$: there is a $w_c\in\mathcal{B}$ that equals $w$
on $O_1$ and $0$ on $O_2$. Then $f:=p(\partial)w_c$ has compact support, and
$$
a(\partial)f=(ap)(\partial)\,w_c=0,
$$
because $ap\in\mathbf{R}$ and $w_c\in\mathcal{B}$. By Fact 3, $f=0$. On $O_1$
this reads $p(\partial)w=0$, and $\zeta_0$ was arbitrary, so $p(\partial)$
vanishes on all of $\mathcal{B}$. By Fact 2, $p\in\mathbf{R}$.

**Torsion-free ⇒ image.** We first build the candidate image. Let $K$ be the
field of fractions of $\mathcal{A}$, and let $r$ be the rank of $R$ over $K$.
The solutions $c\in K^k$ of $Rc=0$ form a space of dimension $k-r$. Choose a
basis of it, multiply by a common denominator, and stack the resulting
polynomial vectors as the columns of a matrix $M_0$ over $\mathcal{A}$. Then
$RM_0=0$, so $\operatorname{im}M_0(\partial)\subseteq\ker R(\partial)$. Let
$$
\mathbf{R}_0:=\{p\in\mathcal{A}^k:\ pM_0=0\}.
$$
By Fact 1, as in the proof of (a), $\operatorname{im}M_0(\partial)$ is the set
of all $w$ with $p(\partial)w=0$ for every $p\in\mathbf{R}_0$. We claim that
$$
\mathbf{R}_0=\{p\in\mathcal{A}^k:\ ap\in\mathbf{R}\ \text{ for some }a\neq0\}.
$$
Indeed, $pM_0=0$ says that $p$ annihilates the null space of $R$ over $K$. By
linear algebra over the field $K$, the rows that annihilate the null space of
a matrix are the combinations of its rows, so $p=\sum_i\kappa_ir_i$ with
$\kappa_i\in K$, and multiplying by a common denominator $a$ of the $\kappa_i$
gives $ap\in\mathbf{R}$. Conversely, if $ap\in\mathbf{R}$ then $a\,pM_0=0$,
and so $pM_0=0$.

If $\mathcal{A}^k/\mathbf{R}$ is torsion-free, the claim says that
$\mathbf{R}_0=\mathbf{R}$. A signal $w$ is annihilated by all of $\mathbf{R}$
exactly when $R(\partial)w=0$, hence
$$
\ker R(\partial)=\operatorname{im}M_0(\partial).
\qquad\blacksquare
$$

In general, $\operatorname{im}M_0(\partial)$ is the largest part of
$\mathcal{B}$ with an image representation, its controllable part, and the
quotient $\mathbf{R}_0/\mathbf{R}$, which is the torsion of
$\mathcal{A}^k/\mathbf{R}$, measures what is left.

### A.4 Proofs for state space {#a4-proofs-for-state-space}

*Proof of the proposition (eliminating the state).* The state-space model is
the latent variable representation of §1 with
$R=\begin{bmatrix}0&B\\1&0\end{bmatrix}$ and
$M=\begin{bmatrix}sI-A\\C\end{bmatrix}$. A relation $(\eta_1,\eta_2)$ between
the rows of $M$ consists of a row $\eta_1\in\mathcal{A}^n$ and a polynomial
$\eta_2$ with $\eta_1(sI-A)+\eta_2C=0$. By the identity
$\operatorname{adj}(sI-A)\,(sI-A)=\det(sI-A)\,I$, one such relation is
$$
S=\big[\,{-C\operatorname{adj}(sI-A)}\quad \det(sI-A)\,\big].
$$
If $(A,C)$ is observable, every other relation is a polynomial multiple of $S$.
Indeed, $M$ has rank $n$ over the field of fractions of $\mathcal{A}$, so its
relations form a space of dimension one over that field, and every relation is
$\tfrac{a}{b}\,S$ with coprime polynomials $a,b$; then $b$ divides every entry
of $S$. These entries are, up to sign, the $n\times n$ minors of $M$, and
observability means that $M(\lambda)$ has rank $n$ for every
$\lambda\in\mathbb{C}$ (the Hautus test). So they have no common root, and $b$
is constant. By the proof of (a), the behavior of $(y,u)$ is the kernel of
$$
SR=\big[\,P\quad {-Q}\,\big].
\qquad\blacksquare
$$

*Proof of the rank test.* By the Smith form (§A.2),
$R=U\begin{bmatrix}\Gamma&0\\0&0\end{bmatrix}Z$ with $U,Z$ unimodular and
$\Gamma=\operatorname{diag}(d_1,\dots,d_r)$. The map $p\mapsto pZ^{-1}$ is an
isomorphism of $\mathcal{A}^k$ that sends $\mathbf{R}$ to the module generated
by the rows $d_ie_i^\top$, so
$$
\mathcal{A}^k/\mathbf{R}\;\cong\;\mathcal{A}/(d_1)\oplus\dots\oplus\mathcal{A}/(d_r)\oplus\mathcal{A}^{k-r},
$$
which is torsion-free if and only if every $d_i$ is constant. On the other
hand, $U(\lambda)$ and $Z(\lambda)$ are invertible for every $\lambda$, so the
rank of $R(\lambda)$ is the number of $d_i$ with $d_i(\lambda)\neq0$. It is
constant if and only if no $d_i$ has a root. $\blacksquare$

*Proof of the coprimeness corollary.* The row $[\,P(\lambda)\ \ {-Q(\lambda)}\,]$
has rank $1$ unless $\lambda$ is a common root of $P$ and the entries of $Q$.
By the rank test and (c), the behavior of $(y,u)$ is controllable, and has an
image representation, exactly when there is no common root. With one input,
the null space of $[\,P\ \ {-Q}\,]$ is spanned by $(Q,P)$, so the construction
in the proof of (c) gives $M_0=\operatorname{col}(Q,P)$.

It remains to compare with $(A,B)$. By the proposition, the map
$(x,u)\mapsto(Cx,u)$ sends the behavior of $(x,u)$ onto that of $(y,u)$. Its
inverse is also a differential operator: differentiating $y=Cx$ along
$\dot x=Ax+Bu$ gives
$$
D^jy=CA^jx+\sum_{i<j}CA^{j-1-i}B\,D^iu,\qquad j\ge0,
$$
and for $j<n$ these equations determine $x$ from
$\operatorname{col}(y,\dots,D^{n-1}y)$ and the derivatives of $u$, because
$\mathcal{O}=\operatorname{col}(C,CA,\dots,CA^{n-1})$ is invertible by
observability. Differential operators are local, so both maps carry patched
trajectories to patched trajectories. Hence the behavior of $(y,u)$ is
controllable if and only if that of $(x,u)$ is, that is, if and only if
$(A,B)$ is controllable. $\blacksquare$


## Appendix B: AR, MA and ARMA {#appendix-ar-ma-arma}

Willems [1] calls the three representations of §1 *autoregressive* (AR),
*moving average* (MA) and *autoregressive moving average* (ARMA): a kernel
representation $R(\partial)w=0$ is AR, an image representation
$w=M(\partial)\ell$ is MA, and a latent variable representation
$R(\partial)w=M(\partial)\ell$ is ARMA. The names come from time series, with
$\ell$ in the role of the driving noise. In these terms the theorem of §2 reads
$$
\text{MA}\;=\;\text{controllable AR}\;\subsetneq\;\text{AR}\;=\;\text{ARMA}.
$$
These are not the names of the rows of the table in the introduction, which
are the time-series ones. The AR row there is driven by noise, a latent
variable, so in Willems' sense it is ARMA. And the equality
$\text{AR}=\text{ARMA}$ is about sets of trajectories, not about the laws of
stochastic processes.
