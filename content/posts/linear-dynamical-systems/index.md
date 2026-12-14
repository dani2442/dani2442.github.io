---
title: "Linear Dynamical Systems: Kernel, State-Space and Regression Representations"
date: 2026-12-14
tags: ["control theory", "system identification", "behavioral systems theory", "stochastic differential equations"]
categories: ["control theory"]
author: "Daniel López Montero"
showToc: true
draft: true
description: "A linear system can be written as a state-space model, as a polynomial equation between input and output, or as a regression. The three are equivalent, and behavioral theory says when a system also has an image representation: exactly when it is controllable."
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

A linear dynamical system is usually introduced through a state-space model: a
state $x$ that evolves as $\dot x=Ax+Bu$ under an input $u$, and an output
$y=Cx$ that we measure. The state, however, is a modeling device. What an
experiment records is the pair $(u,y)$, and many triples $(A,B,C)$ produce the
same record: every change of coordinates in the state gives another one.

This post is about the descriptions of a linear system that do not depend on
that choice, and about the theorems that say that they describe the same
object. It has two parts.

1. **Three representations (§1–3).** A state-space model, a polynomial
   differential equation between $u$ and $y$, and a regression of the highest
   derivative of $y$ on the lower ones describe the same input–output pairs.
   This remains true with process and measurement noise, and the noise that
   comes out of the elimination of the state is explicit.
2. **Kernel, image and latent variables (§4–6).** In the behavioral theory of
   Willems, a system *is* its set of trajectories, and this set can be given as
   the kernel of a differential operator, as its image, or with the help of
   latent variables. Kernel and latent-variable representations describe the
   same systems; image representations describe exactly the controllable ones.

The first part is finite-dimensional. The second is written for systems of
PDEs as well, following Pillai and Shankar [3]; this is what the last rows of
the table in §2 need, and §7 comes back to them.


## 1. Three representations

Consider the linear system
$$
\begin{cases}
dx=(Ax+Bu)\,dt+G_1\,dW,\\
y=Cx+G_2\,\dot V,
\end{cases}
\qquad t\in(0,T),
\tag{1}
$$
with state $x\in\mathbb{R}^n$, input $u\in\mathbb{R}^m$ and one output
$y\in\mathbb{R}$, driven by two independent standard Brownian motions of any
dimensions: $W$ is the process noise and $V$ the measurement noise. The
constant matrices $A,B,C,G_1,G_2$ have the fitting sizes; in particular $C$
and $G_2$ are rows. With $G_1=0$ and $G_2=0$ it is the deterministic system
$\dot x=Ax+Bu$, $y=Cx$.

Let $D$ denote the derivative in $t$ in the sense of distributions, so that
$\dot W=DW$ and $\dot V=DV$ are white noises. Since the noise is additive, (1)
can be read path by path: a *solution* is a continuous function $x$ with
$$
x(t)=x(0)+\int_0^t\big(Ax(s)+Bu(s)\big)\,ds+G_1W(t),
$$
and its *output* is the distribution $y=Cx+G_2\,DV$ on $(0,T)$. Equivalently,
$Dx=Ax+Bu+G_1\dot W$ and $y=Cx+G_2\dot V$ hold as equations between
distributions. When $G_2\neq0$ the output is not a function: it can only be
observed through averages $\langle y,\varphi\rangle$ against test functions
$\varphi$.

The same system can be written in three ways.

**State-space representation.** The system (1) itself. It is the form in which
models are derived and simulated, but it contains the state, which is not
observed, and the matrices $(A,B,C)$ depend on the coordinates chosen for it.

**Input/output representation.** A polynomial differential equation between
the input and the output,
$$
P(D)\,y=Q(D)\,u+\epsilon,
\tag{2}
$$
where $P$ is a monic polynomial of degree $n$, $Q$ is a row of $m$ polynomials
of degree below $n$, and $\epsilon$ is a noise term. Without noise, (2) says
that the pair $(y,u)$ lies in the kernel of the differential operator
$[\,P(D)\ \ {-Q(D)}\,]$, which is why it is also called a *kernel
representation*.

**Regression representation.** The same equation, solved for the highest
derivative of the output:
$$
D^ny=\Theta\,\mathcal{W}(u,y)+\epsilon,
\tag{3}
$$
where the *window*
$$
\mathcal{W}(u,y):=\operatorname{col}\big(u,Du,\dots,D^{n-1}u,\ y,Dy,\dots,D^{n-1}y\big)
$$
stacks the derivatives of the record and $\Theta$ is a row of $n(m+1)$ real
coefficients. Equation (3) is linear in the unknown $\Theta$, and this is the
form in which a model is fitted to data.

> **Theorem 1 (three representations).** Let $(A,C)$ be observable, and define
> $$ \begin{aligned} P(s)&:=\det(sI-A)=s^n+a_1s^{n-1}+\dots+a_n,\\ Q(s)&:=C\operatorname{adj}(sI-A)\,B=b_0+b_1s+\dots+b_{n-1}s^{n-1},\\ \Theta&:=\big[\,b_0\ \cdots\ b_{n-1}\ \ {-a_n}\ \cdots\ {-a_1}\,\big],\\ \epsilon&:=C\operatorname{adj}(DI-A)\,G_1\dot W+P(D)\,G_2\dot V. \end{aligned} $$
> For an input $u\in L^2(0,T;\mathbb{R}^m)$ and a distribution $y$ on $(0,T)$, the following are equivalent:
>
> **(i)** $y$ is the output of a solution of (1), for some initial state $x(0)$;
>
> **(ii)** $P(D)\,y=Q(D)\,u+\epsilon$;
>
> **(iii)** $D^ny=\Theta\,\mathcal{W}(u,y)+\epsilon$.
>
> Moreover, $P$ and $Q$ are the only polynomials, with $P$ monic of degree $n$ and $Q$ of degree below $n$, such that every output of the system without noise satisfies $P(D)\,y=Q(D)\,u$.

Here $\operatorname{adj}$ is the adjugate matrix, the transpose of the matrix
of cofactors, so that $(sI-A)^{-1}=\operatorname{adj}(sI-A)/\det(sI-A)$ and
$Q/P=C(sI-A)^{-1}B$ is the transfer function. The coefficients $b_j$ are rows
of length $m$.

Three things are worth noticing. First, the state has disappeared, and with it
the choice of coordinates: $P$ and $Q$ do not change under an invertible
linear change of coordinates of the state. Second, observability is what makes the order of the input/output
equation equal to the dimension of the state; without it the output satisfies
an equation of lower order and uniqueness is lost. Third, the two noises come
out differently: the process noise is filtered by $C\operatorname{adj}(DI-A)$,
of degree below $n$, while the measurement noise is differentiated $n$ times by
$P(D)$. Without noise, the elimination of the state is classical [2, Ch. 6].

> **Example (one state).** Let $n=m=1$, so that (1) reads $dx=(-ax+bu)\,dt+g_1\,dW$ and $y=x+g_2\dot V$. Substituting $x=y-g_2\dot V$ into the state equation gives
> $$ (D+a)\,y=b\,u+\epsilon,\qquad \epsilon=g_1\dot W+g_2\,(D+a)\,\dot V, $$
> so $P(s)=s+a$, $Q(s)=b$, $\mathcal{W}(u,y)=\operatorname{col}(u,y)$ and $\Theta=[\,b\ \ {-a}\,]$.

**The noise.** The term $\epsilon$ is a centered Gaussian random distribution.
Pairing it with a test function moves the derivatives onto the test function
and leaves Wiener integrals, so the Itô isometry and Parseval's identity give
its covariance: for real test functions $\varphi,\psi$ with Fourier transforms
$\hat\varphi(\omega)=\int e^{-i\omega t}\varphi(t)\,dt$ and $\hat\psi$,
$$
\mathbb{E}\,\langle\epsilon,\varphi\rangle\langle\epsilon,\psi\rangle
=\frac1{2\pi}\int_{\mathbb{R}}\overline{\hat\varphi(\omega)}\,\Phi_\epsilon(\omega)\,\hat\psi(\omega)\,d\omega,
$$
where the *spectral density* of the noise is
$$
\Phi_\epsilon(\omega)=F(i\omega)\,G_1G_1^\top F(i\omega)^*+|P(i\omega)|^2\,G_2G_2^\top
$$
and $F(s):=C\operatorname{adj}(sI-A)$. In the example,
$\Phi_\epsilon(\omega)=g_1^2+g_2^2\,(a^2+\omega^2)$. With measurement noise,
$G_2\neq0$, the spectral density $\Phi_\epsilon$ is a polynomial of degree $2n$
in $\omega$: the noise in (3) is not white, and it grows at high frequencies.
Moreover, the regressors $D^jy$ then contain the same noise as the residual.
So with measurement noise (3) is a regression in form, but ordinary least
squares on it is not consistent; the theorem says what has to be estimated,
not yet how.


## 2. A table of models

The table reads Theorem 1 on the usual model classes. The names are those of
discrete-time system identification [7], where the shift takes the place of
$D$; the first rows in continuous time are the CARMA processes [8]. In the
finite-dimensional rows the state has dimension $n$ (and $1$ for OU); the
symbol $\infty$ marks an infinite-dimensional state.

[![Table of linear models in three representations, state-space, input/output and regression: OU, AR, ARMA, ARIMA, ARX, ARMAX, OE and LTI systems, the stochastic heat, advection–diffusion–reaction and plate equations, the boundary-controlled wave, transport and heat equations, and the Matérn field](io_models.png)](io_models.png)

*Click the table to open it at full size.*

- **OU, AR, ARMA, ARIMA** have no input: the state is driven by the noise
  alone. In ARMA the output $c^\top x$ mixes the components of the state, which
  puts a moving average $c_0+c_1D+\dots+c_rD^r$ on the noise; in ARIMA the
  polynomial $P$ has the root $0$ with multiplicity $d$, that is, $d$
  integrators.
- **ARX, ARMAX, OE** share the deterministic part $(P,Q)$ and differ in where
  the noise enters: in the state equation (ARX, where $\epsilon$ is white),
  through a moving average (ARMAX), or at the output (OE, where
  $\epsilon=\sigma P(D)\dot V$).
- **LTI** is the general case, and its row is Theorem 1.

The assumptions in the footnote are observability, used in Theorem 1, and
controllability, which Theorem 1 does not need; its role is explained in §6.
The remaining rows are infinite-dimensional and are discussed in §7.


## 3. Proof of Theorem 1

Write $F(s):=C\operatorname{adj}(sI-A)$, a row of $n$ polynomials, so that
$Q=FB$ and $\epsilon=F(D)\,G_1\dot W+P(D)\,G_2\dot V$. The proof rests on the
identity $\operatorname{adj}(sI-A)\,(sI-A)=\det(sI-A)\,I$. It is an identity
between polynomial matrices, so it remains true when $s$ is replaced by $D$:
$$
F(D)\,(DI-A)=P(D)\,C.
\tag{4}
$$

**(ii) ⇔ (iii).** They are the same equation, since by the definitions of
$\Theta$ and $\mathcal{W}$ we have
$\Theta\,\mathcal{W}(u,y)=Q(D)\,u-\big(P(D)-D^n\big)\,y$.

**(i) ⇒ (ii).** Let $x$ be a solution of (1), so that
$(DI-A)\,x=Bu+G_1\dot W$ in the sense of distributions. Applying $F(D)$ and
using (4),
$$
P(D)\,Cx=Q(D)\,u+F(D)\,G_1\dot W .
$$
Substituting $Cx=y-G_2\dot V$ gives (ii). This step uses neither observability
nor any regularity of the paths, because all derivatives are taken in the sense
of distributions.

**(ii) ⇒ (i).** Let $y$ satisfy (ii). Let $\tilde x$ be the solution of (1)
with $\tilde x(0)=0$ and the same $u$, $W$ and $V$, and let
$\tilde y:=C\tilde x+G_2\dot V$ be its output. By the previous step $\tilde y$
satisfies (ii) as well, so the difference $z:=y-\tilde y$ satisfies
$$
P(D)\,z=0 .
$$
This is a scalar differential equation of order $n$ with constant
coefficients. Its solutions in the sense of distributions are smooth functions
and form a space of dimension $n$ [2, §3.2]: with
$\mathbf{z}:=\operatorname{col}(z,Dz,\dots,D^{n-1}z)$ and $A_P$ the companion
matrix of $P$, the equation reads $D\mathbf{z}=A_P\mathbf{z}$, so
$D\big(e^{-tA_P}\mathbf{z}\big)=0$ and $e^{-tA_P}\mathbf{z}$ is a constant
vector. The free responses
$t\mapsto Ce^{tA}x_0$, with $x_0\in\mathbb{R}^n$, belong to this space by (4):
$$
P(D)\,Ce^{tA}x_0=F(D)\,(DI-A)\,e^{tA}x_0=0 .
$$
They form a subspace of dimension $n$: if $Ce^{tA}x_0=0$ on $(0,T)$, then
differentiating $j$ times and letting $t\to0$ gives $CA^jx_0=0$ for every $j$,
and so $x_0=0$ by observability. A subspace of dimension $n$ of a space of
dimension $n$ is the whole space. Hence $z=Ce^{tA}x_0$ for some $x_0$, and
$$
y=C\big(\tilde x+e^{tA}x_0\big)+G_2\dot V
$$
is the output of the solution of (1) that starts at $x(0)=x_0$. This is where
observability enters the equivalence: without it, the free responses span a
smaller space than the kernel of $P(D)$, and (ii) admits outputs that the
system cannot produce. Note that $x_0$ is found path by path. For a random
output it is a random vector, recovered linearly from finitely many pairings
of $z$ with test functions, and in general it depends on the noise on all of
$(0,T)$.

**Uniqueness.** Take no noise and a smooth input. Differentiating $y=Cx$ along
$\dot x=Ax+Bu$ gives
$$
D^jy=CA^jx+\sum_{i<j}CA^{j-1-i}B\,D^iu,\qquad j\ge0 .
$$
For $j<n$ these equations say that $\operatorname{col}(y,Dy,\dots,D^{n-1}y)$
equals $\mathcal{O}x$ plus a linear function of $u,\dots,D^{n-2}u$, where
$\mathcal{O}=\operatorname{col}(C,CA,\dots,CA^{n-1})$ is invertible by
observability. At a fixed time $t$, the state $x(t)$ and the derivatives
$u(t),\dots,D^{n-1}u(t)$ can be prescribed freely, so the window
$\mathcal{W}(u,y)(t)$ takes every value in $\mathbb{R}^{n(m+1)}$. If two rows
$\Theta$ and $\Theta'$ satisfy (iii) on all these trajectories, then
$(\Theta-\Theta')\,\mathcal{W}(u,y)(t)=0$ for every value of the window, and
$\Theta=\Theta'$. $\blacksquare$

> **Several outputs.** With several outputs, $P$ becomes a square polynomial matrix whose determinant has degree $n$, and the role of $n$ is played by the observability indices $\nu_j$ of the outputs [6]: one regresses $D^{\nu_j}y_j$ on the derivatives of each $y_i$ of order below $\nu_i$ and on the derivatives of $u$ of order below $\max_j\nu_j$. Since the indices add up to $n$, the window still contains $n$ derivatives of the output. In discrete time this is the canonical form of Guidorzi [9].

% TODO: cite the optimal experiment design paper for the multi-output statement and its proof once it is public.


## 4. Kernel, image and latent variables

Theorem 1 starts from a state-space model and removes the state. The
behavioral approach of Willems [1, 2] starts from the other end. A system is
not a set of equations but the set of trajectories that the equations allow,
its *behavior*, and the equations are only one way of representing it. There
are no inputs and outputs to begin with: all the variables that the model is
about are stacked in one signal $w$. For the system of §1, $w=(y,u)$.

To cover ODEs and PDEs at once, let the signals be smooth functions of $N$
independent variables, and let $\mathcal{A}$ be the ring of linear differential
operators with constant coefficients, that is, polynomials in the partial
derivatives:
$$
\mathcal{E}:=C^\infty(\mathbb{R}^N),
\qquad
\mathcal{A}:=\mathbb{R}[\partial_1,\dots,\partial_N].
$$
For $N=1$ this is the ring $\mathbb{R}[s]$ of §1, with $s$ standing for $D$.
For a field that depends on time and on a point $\xi\in\mathbb{R}^d$, $N=1+d$.
A matrix $R$ with entries in $\mathcal{A}$ acts on vectors of signals, and we
write $R(\partial)$ for the operator.

A linear system with $k$ signals, $w\in\mathcal{E}^k$, can be represented in
three ways.

| Representation | Behavior $\mathcal{B}\subseteq\mathcal{E}^k$ | Short name |
|---|---|---|
| Kernel | $\{w:\ R(\partial)\,w=0\}$ | AR |
| Image | $\{w:\ w=M(\partial)\,\ell\ \text{ for some }\ell\}$ | MA |
| Latent variable | $\{w:\ R(\partial)\,w=M(\partial)\,\ell\ \text{ for some }\ell\}$ | ARMA |

Here $R$ and $M$ are matrices over $\mathcal{A}$ of fitting sizes, and $\ell$
is a vector of *latent variables*: auxiliary smooth signals that appear in the
equations but are not part of $w$. The short names come from time series, with
$\ell$ in the role of the driving noise. A kernel representation has no latent
variables. An image representation parametrizes the behavior by latent
variables that are free. Both are special cases of the third, with $M=0$ and
with $R=I$.

> **Example (state space).** The deterministic system $\dot x=Ax+Bu$, $y=Cx$ is a latent variable representation of the behavior of $w=(y,u)$, with the state as latent variable:
> $$ \begin{bmatrix}0&B\\1&0\end{bmatrix}\begin{bmatrix}y\\u\end{bmatrix}=\begin{bmatrix}DI-A\\C\end{bmatrix}x . $$
> If $(A,C)$ is observable, the same behavior has the kernel representation $[\,P(D)\ \ {-Q(D)}\,]\,w=0$ of Theorem 1; the example in §5.1 derives it again.

In these terms, the three columns of the table in §2 are of two kinds.

| Column of the table | Kind | With |
|---|---|---|
| State-space | Latent variable | the state $x$ as latent variable |
| Input/output, $P(D)\,y=Q(D)\,u$ | Kernel | $R=[\,P\ \ {-Q}\,]$, a single row, and $k=1+m$ |
| Regression | Kernel | the same row, solved for $D^ny$ |

So the equation $P(D)\,y=Q(D)\,u$ of the table is a kernel representation, and
the regression is not a fourth kind: it is the same row, normalized so that the
coefficient of $D^ny$ is $1$. The table has no column for image
representations, because not every row has one: by Theorem 2 below it exists
exactly when the system is controllable, and §6 writes it down.

With noise, $P(D)\,y=Q(D)\,u+\epsilon$ is a latent variable representation
whose latent variables are the white noises $\dot W$ and $\dot V$; this is
where the names AR, MA and ARMA come from. As a set of trajectories it says
nothing, though: a free noise can produce any pair $(y,u)$. What the noisy
model constrains is the law of $\epsilon$, so the classification of this
section concerns the noise-free part.

Two questions arise. Can latent variables always be eliminated, as the state
was? And which behaviors have an image representation? The answer to the
second involves controllability, which in this setting is a property of the
trajectories alone.

> **Definition (controllability).** A behavior $\mathcal{B}$ is *controllable* if any two of its trajectories can be patched together: for all $w_1,w_2\in\mathcal{B}$ and all open sets $O_1,O_2\subset\mathbb{R}^N$ with disjoint closures, there is a $w\in\mathcal{B}$ that equals $w_1$ on $O_1$ and $w_2$ on $O_2$.

For $N=1$, take $O_1=(-\infty,0)$ and $O_2=(t_1,\infty)$: whatever the system
did in the past, it can still be steered, after a transition of length $t_1$,
onto any other of its trajectories. No state, input or output is mentioned.

The criterion for controllability is algebraic. The rows of $R$ are row
vectors with $k$ entries in $\mathcal{A}$, that is, elements of
$\mathcal{A}^k$. Let $\mathbf{R}\subseteq\mathcal{A}^k$ be the module that
they generate: all combinations $\sum_ic_ir_i$ of the rows $r_i$ with
coefficients $c_i\in\mathcal{A}$. These are the equations that follow from
$R(\partial)w=0$ by differentiating and adding. The quotient
$\mathcal{A}^k/\mathbf{R}$ is *torsion-free* if
$$
a\,p\in\mathbf{R}\ \text{ with }\ a\in\mathcal{A},\ a\neq0,\ p\in\mathcal{A}^k
\quad\Longrightarrow\quad
p\in\mathbf{R}.
$$
To see what this means, let $w\in\mathcal{B}$ and consider the scalar signal
$z:=p(\partial)w$. If $ap\in\mathbf{R}$, then $a(\partial)z=0$: an equation in
$z$ alone, so $z$ evolves on its own and nothing in the system can steer it.
Torsion-free says that this happens only if $z$ is zero on the whole behavior.

> **Theorem 2 (kernel, image, latent variables).** For behaviors in $\mathcal{E}=C^\infty(\mathbb{R}^N)$:
>
> **(a) Elimination.** Every behavior with a latent variable representation has a kernel representation.
>
> **(b)** Every behavior with an image representation has a kernel representation, and it is controllable.
>
> **(c)** For a kernel behavior $\mathcal{B}=\ker R(\partial)$, the following are equivalent: $\mathcal{B}$ has an image representation; $\mathcal{B}$ is controllable; $\mathcal{A}^k/\mathbf{R}$ is torsion-free.

In short,
$$
\text{MA}\;=\;\text{controllable AR}\;\subsetneq\;\text{AR}\;=\;\text{ARMA}.
$$
For $N=1$ the theorem is due to Willems [1]. For general $N$ it is in Pillai
and Shankar [3]: (a) is their Corollary 1, the controllability in (b) is their
Proposition 2, and (c) combines it with their Theorems 2 and 3. The proofs in
§5 follow theirs. Three examples show
what the theorem says and where it stops.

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
- **The signal space matters.** Among compactly supported smooth functions on
  $\mathbb{R}$, the image of $D$ is the set of functions with zero integral,
  and this is not the kernel of any differential operator: by Fact 3 below, a
  nonzero operator has kernel $\{0\}$ there. So (a) and the first half of (b)
  fail for compactly supported signals. They do hold for distributions in place of smooth
  functions [3].


## 5. Proof of Theorem 2

The analysis is concentrated in three facts about the signal space
$\mathcal{E}$. Everything else is algebra over $\mathcal{A}$.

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
matrix, and they are proved in the [appendix](#appendix-facts-1-and-2-for-odes).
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

### 5.1 Elimination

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

The recipe is therefore: multiply the equations by every combination that
removes the latent variables.

> **Example (eliminating the state).** In the state-space example of §4, a relation $(\eta_1,\eta_2)$ between the rows of $M=\begin{bmatrix}sI-A\\C\end{bmatrix}$ consists of a row $\eta_1\in\mathcal{A}^n$ and a polynomial $\eta_2$ with $\eta_1(sI-A)+\eta_2C=0$. One such relation is
> $$ S=\big[\,{-C\operatorname{adj}(sI-A)}\quad \det(sI-A)\,\big]. $$
> If $(A,C)$ is observable, every other relation is a polynomial multiple of $S$. Indeed, $M$ has rank $n$ over the field of fractions of $\mathcal{A}$, so its relations form a space of dimension one over that field, and every relation is $\tfrac{a}{b}\,S$ with coprime polynomials $a,b$; then $b$ divides every entry of $S$. These entries are, up to sign, the $n\times n$ minors of $M$, and observability means that $M(\lambda)$ has rank $n$ for every $\lambda\in\mathbb{C}$ (the Hautus test). So they have no common root, and $b$ is constant. Then
> $$ S\begin{bmatrix}0&B\\1&0\end{bmatrix}=\big[\,P\quad {-Q}\,\big], $$
> which is Theorem 1 without noise, for smooth signals on $\mathbb{R}$.
>
> The noise does not change this computation. Keep $\dot W$ and $\dot V$ as two more signals, $w=(y,u,\dot W,\dot V)$, which are now distributions. The system (1) is again a latent variable representation with the same $M$, and with $F=C\operatorname{adj}(sI-A)$ as in §3,
> $$ S\begin{bmatrix}0&B&G_1&0\\1&0&0&-G_2\end{bmatrix}=\big[\,P\quad {-Q}\quad {-FG_1}\quad {-PG_2}\,\big], $$
> which is (ii) of Theorem 1. So, path by path, Theorem 1 is the elimination of the state with the noise carried along as two more inputs, in the space of distributions. What the noise adds is not in the set of trajectories but in the law of $\epsilon$.

### 5.2 Image representations are controllable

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

The latent variables of an image representation are free, so they can be cut
and pasted, and the constraints on $w$ take care of themselves.

### 5.3 Controllable, torsion-free, image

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


## 6. Back to state space

For ODEs the criterion in (c) becomes a rank test.

> **Corollary (rank test).** Let $N=1$. The behavior $\ker R(D)$ is controllable if and only if the rank of the complex matrix $R(\lambda)$ is the same for all $\lambda\in\mathbb{C}$.

*Proof.* By the Smith form (see the
[appendix](#appendix-facts-1-and-2-for-odes)),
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

**Input/output.** The kernel representation of Theorem 1 has a single row,
$R=[\,P\ \ {-Q}\,]$, whose rank is constant if and only if $P$ and the entries
of $Q$ have no common root. So the input/output behavior is controllable
exactly when $P$ and $Q$ are coprime, and then it has an image representation;
with one input, it is
$$
y=Q(D)\,\ell,\qquad u=P(D)\,\ell .
$$
This is the same condition as before. If $(A,C)$ is observable, the map
$(x,u)\mapsto(Cx,u)$ sends the behavior of $(x,u)$ onto that of $(y,u)$, by
the example of §5.1. It has an inverse, which is also a differential operator: the state
is recovered from $\operatorname{col}(y,\dots,D^{n-1}y)$ and the derivatives
of $u$ through the inverse of $\mathcal{O}$, as in the proof of uniqueness.
Differential operators are local, so both maps carry patched trajectories to
patched trajectories. Therefore $P$ and $Q$ are coprime if and only if $(A,B)$
is controllable.

This explains the two assumptions under the table. Observability makes the
order of the input/output equation equal to $n$. Controllability makes $P$ and
$Q$ coprime, so that the transfer function $Q/P$ has no cancellations and the
system has an image representation.


## 7. Beyond finite dimensions

In the last rows of the table the signals depend on a space variable $\xi$.
Four different things happen there.

**Fields: SHE, ADR, Plate.** The whole field $y(t,\xi)$ is observed, and the
equation is a polynomial in $D$ and in the space derivatives; for the
stochastic heat equation, $P=s+a-\kappa\Delta$. Without noise, this is the
setting of §4 with $N=1+d$ and
$\mathcal{A}=\mathbb{R}[\partial_t,\partial_{\xi_1},\dots,\partial_{\xi_d}]$,
and Theorem 2 applies as it stands. The window now contains space derivatives
such as $\Delta y$, and it is still finite. A hidden part of the state can be
eliminated as well. If the entries of $A$, $B$ and $C$ are polynomials in the space
derivatives, the identity
$\operatorname{adj}(sI-A)\,(sI-A)=\det(sI-A)\,I$ still holds over
$\mathcal{A}$, and the example of §5.1 can be repeated: on the whole space, the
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


## Appendix: Facts 1 and 2 for ODEs {#appendix-facts-1-and-2-for-odes}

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
