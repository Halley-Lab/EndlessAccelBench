# Batch smoothing for linear dynamical systems with missing observations

## Problem Background

Consider repeated instrumented runs of a robot following the same nominal motion.
A linearized error model and a multi-rate sensor schedule can be reused, but each
run starts from a different prior mean and receives a different subset of packets.
We need the full smoothed trajectories, including an interval where all sensors
go offline. A forward filter alone cannot use readings that arrive after the gap.

This task uses synthetic, coupled damped modes. One timing group drops
isolated readings and the other drops packets of consecutive readings. Each
mask is distinct, so fitting every run to a single common observation schedule
changes the statistical problem.

Public cases cover three sizes per group and a single shared blackout.
Out-of-distribution cases use longer, seed-dependent time horizons, larger
state and sensor dimensions, and two separated blackouts. The scattered group
has more independently received packets and the burst group also has longer
packets. This tests whether a solver can handle changes in both matrix size
and the number of measurements that differ between runs.

[Aravkin, Bell, Burke and Pillonetto, Eq. (II.3)](https://arxiv.org/pdf/1303.5237#page=2)
minimize a sum of precision-weighted measurement and process errors.
Here the initial innovation is measured from a run-specific prior mean.
The sensor matrix is shared and each measurement precision is diagonal.
Dropping a packet removes its residual from the sum, or equivalently sets
that entry of the precision to zero. The benchmark batches independent
copies with shared transitions and sensors but different masks and data.
These masks usually produce different normal matrices.

## Mathematical Certificate

For one run, stack the states by time. Let $D$ be block lower bidiagonal with
identity diagonal and subdiagonal $-A_t$. Let $P$ collect the diagonal prior and
process precisions, $H=I_T\otimes C$ and $W$ contain the observed sensor
precisions, with zeros for missing readings. Write $a=(\mu,0,\ldots,0)$.

The sole KKT condition is stationarity. The verifier reconstructs the gradient
directly from innovations and masked observation residuals, independently of
the baseline's packed matrix and without using the reference output.

$$
g(x)=D^\top P(Dx-a)+H^\top W(Hx-y).
$$

It checks the shape, float64 dtype and finiteness, then requires
$\|g(x)\|_2\le 2\times10^{-10}$ **for every run**, including larger
holdouts. There is no batch averaging or length normalization. This checks the
first and last time steps and the propagation of information across a gap.

The block shift $I-D$ has spectral norm at most $0.96$, since its nonzero
blocks act on disjoint state vectors and each transition is contractive.
Thus $\|Dz\|_2\ge 0.04\|z\|_2$. With $P\succeq 4I$ and $W\succeq 0$ the
Hessian $K=D^\top PD+H^\top WH$ satisfies $K\succeq 0.0064I$ even during
complete observation loss. Hence the minimizer $x^\star$ is unique. In exact
arithmetic the certificate implies

$$
\|x-x^\star\|_2\le \|g(x)\|_2/0.0064 \le 3.125\times10^{-8}.
$$

## Baseline & Algorithmic Headroom

The baseline forms the common diagonal and off-diagonal blocks once. It batches
the right-hand sides and the changes to diagonal blocks, then solves each
distinct positive definite band system with LAPACK via `scipy.linalg.solveh_banded`.
The scalar half-bandwidth is $2d-1$. Factorization work is $O(BTd^3)$ with
$O(Td^2)$ band workspace per active solve. No dense trajectory matrix is formed.

The number of time-channel pairs whose availability varies across runs is
small compared with $Td$. Each such observation modifies a single diagonal
block by a rank-one term. A solver can exploit shared information across runs
and batch the remaining corrections. It must retain time correlations across
the blackout and account for each received packet. Separate timing groups
test whether the speedup survives the larger corrections needed for bursts.
