# Exact hypergeometric cutoffs with bounded integers

The Python wrapper exports the same function and integer tuple as
[priority/search.py](../priority/search.py). Each table entry is the smallest
nonnegative count $x$ such that

$$
\Pr(X_k\ge x)\le p/1000,\qquad X_k\sim\operatorname{Hypergeom}(M,k,n).
$$

Here $k$ is the error count clipped at population size $M$, $n$ is the draw
count, and $p$ is an integer in $[0,1000]$. Use $n+1$ when rejection is
impossible. No tolerance enters a decision. The native library either certifies
the whole table through the last distinct $k$ or discards the entire attempt.
The wrapper delegates unresolved tables to the original Python implementation.

## Build and check

Run from the repository root in an environment with Python and NumPy. Use GCC
or Clang with unsigned 128-bit integer support on a 64-bit target. The output
goes into a temporary directory outside the source tree.

~~~sh
build_dir="$(mktemp -d)"
export SECONDLOOK_CUTOFF_LIB="$build_dir/libsecondlook_cutoff.so"
c++ -std=c++17 -O3 -Wall -Wextra -Wconversion -Werror -fPIC -shared \
    synthesis/fast/cutoff.cpp -o "$SECONDLOOK_CUTOFF_LIB"
PYTHONPATH=synthesis/fast python -B -c 'import cutoff; assert cutoff.native_available()'
python -B synthesis/fast/test_cutoff.py -v
python -B synthesis/fast/test_cutoff.py --benchmark
env -u SECONDLOOK_CUTOFF_LIB python -B synthesis/fast/test_cutoff.py -v
~~~

Set the environment variable to the absolute path of a trusted, locally
compiled library before importing the wrapper. A missing, unreadable or
relative path selects the Python fallback. The wrapper does not compile code,
write a table cache, or change the published collector. Record the compiler,
flags, source hash, library hash, and backend status for a timed experiment.
Charge both native attempts and any exact fallback to the arm using them.

The exhaustive smoke test checks all 91,091 triples $0\le n\le M\le12$ and
$0\le p\le1000$, including two extra entries beyond $M$ per table. It computes
each tail by summing binomial products directly. Other tests compare larger
synthetic tables with the reference, exercise an ambiguous exact equality and
check invalid inputs and fallback. The optional benchmark alternates order and
reports median elapsed time across seven batches of three synthetic tables per
backend, including Python tuple conversion. It excludes library loading.
Training, ranking, panel packing and prediction require separate measurements.

## Probability recurrence

Couple the $k$- and $(k+1)$-error populations by adding a uniformly chosen
error to one of the $M-k$ nonerrors while keeping the sample fixed.
Then $X_k\le X_{k+1}\le X_k+1$. For $0<p<1000$, suppose $x$ is the current
smallest valid threshold. The new threshold cannot decrease by stochastic
order. It is at most $x+1$ since the new tail there is bounded by the old
tail at $x$. Initially $x=1$ at $k=0$.

Write $h=\Pr(X_k\ge x)$, $b=\Pr(X_k=x-1)$, $r=M-k$ and $d=n+1-x$.
Only the boundary event can move into the upper tail. The new tail at the
old threshold is $t=h+bd/r$. With the next threshold denoted by $x'$ the
new boundary mass and tail obey

$$
\begin{array}{c|c|c|c}
\text{condition}&x'&b'&h'\\ \hline
t\le p/1000&x&b(r-d)(k+1)/[r(k+2-x)]&t\\
t>p/1000&x+1&bd(k+1)/(rx)&t-b'
\end{array}
$$

The mass ratios follow by dividing the new and old probabilities
$\binom{n}{j}\binom{M-n}{k-j}/\binom{M}{k}$ at their respective boundary
counts. The old boundary $x-1$ belongs to the support because $p/1000<1$
and $x$ is minimal. Hence $0\le d\le r$ and $1\le x\le k+1$.
Every denominator is positive for $k<M$. The two extreme risks have direct
answers $x=\min(n,k)+1$ for $p=0$ and $x=0$ for $p=1000$.

## Enclosures, error bounds and arithmetic safety

Represent a probability $z$ by integer endpoints $L\le Sz\le U$ with
$S=1000\cdot2^{52}$. The scaled threshold $p\,2^{52}$ is exact. Initialization
uses singleton intervals for $h=0$ and $b=1$. For a nonnegative multiplier
$a/c$, compute

$$
L'=\lfloor La/c\rfloor,\qquad
U'=\min(S,\lfloor(Ua+c-1)/c\rfloor).
$$

Each product here is a probability, so clipping at $S$ preserves containment.
The width in probability units satisfies
$w'\le (a/c)w+2/S$, where $w=(U-L)/S$. Addition uses like endpoints and
subtraction uses opposite endpoints. Both widths are bounded by the sum of
input widths. Intersecting with $[0,S]$ never enlarges an interval.
Thus the computed widths bound all accumulated rounding errors by induction,
including cancellation in $t-b'$. No assumption about small final widths is
needed. If the upper endpoint of $t$ is at most the scaled threshold, retain
$x$. If its lower endpoint is strictly larger, advance $x$. All other cases
trigger exact Python recomputation, including unresolved ties.

The native precondition $M<2^{31}$ bounds each ratio numerator and denominator
by $M^2<2^{62}$. All scaled endpoints are at most $S<2^{62}$. Their pairwise
sums fit unsigned 64-bit arithmetic. The largest rounded product numerator is
less than $2^{124}+2^{62}$, which fits unsigned 128-bit arithmetic. Division
occurs before narrowing. A lower endpoint is at most the scaled true
probability and an upper endpoint is clipped before narrowing. Subtraction
saturates at zero. A threshold of $n+1$ fits the unsigned 32-bit output.
Larger populations are handled by Python before any argument conversion to C.

Successful native construction uses constant auxiliary working space and one
pass through $\min(M,\text{max_errors})$ updates. Returning the full tuple
also costs time and space proportional to its length. Ambiguity can cost the
native prefix plus the full reference computation.
