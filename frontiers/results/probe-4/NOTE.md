# Sparse checks at measured decision prices

Exploratory fixed-path projections. These calculations give no credit for skipping a successful check. They omit setup, fit, recovery and any change in optimizer time. The price model does not establish timing gains. See [design](../../../late/SPARSE.md).

## noisy100

- At 100% of the packed price, development selected thirds. Projected monitoring savings against full late over all 16 starts are 178.544 ms. One look gives 189.512 ms. Expected first misses for the selection are 0.02950. Strict improvement over both controls is False.
- At 50% of the packed price, development selected thirds. Projected monitoring savings against full late over all 16 starts are 275.344 ms. One look gives 241.803 ms. Expected first misses for the selection are 0.02950. Strict improvement over both controls is True.
- At 0% of the packed price, development selected many. Projected monitoring savings against full late over all 16 starts are 459.448 ms. One look gives 294.094 ms. Expected first misses for the selection are 0.02770. Strict improvement over both controls is True.

## tiny200

- At 100% of the packed price, development selected thirds. Projected monitoring savings against full late over all 16 starts are 806.053 ms. One look gives 791.230 ms. Expected first misses for the selection are 0.04134. Strict improvement over both controls is True.
- At 50% of the packed price, development selected quarters. Projected monitoring savings against full late over all 16 starts are 1006.725 ms. One look gives 891.626 ms. Expected first misses for the selection are 0.04183. Strict improvement over both controls is True.
- At 0% of the packed price, development selected many. Projected monitoring savings against full late over all 16 starts are 1481.926 ms. One look gives 992.023 ms. Expected first misses for the selection are 0.03867. Strict improvement over both controls is True.

**Joint primary price criterion — fail.**

This reuses the same paths and measured prices. The half-frequency alternative permits delays and is outside this fixed-grid comparison.
