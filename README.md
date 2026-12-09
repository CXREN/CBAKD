# CBAKD

[![CI](https://github.com/CXREN/CBAKD/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CXREN/CBAKD/actions/workflows/ci.yml)

Dense numerical linear algebra in pure MoonBit — `Matrix` and `Vector` value
types, LU / Cholesky / QR factorizations, linear and least-squares solvers, a
symmetric eigensolver, the singular value decomposition, and principal
component analysis. No native code and no FFI; the whole library compiles to
WASM.

## Install

CBAKD is a single flat package with no dependencies. Build and test it from a
checkout:

```sh
git clone https://github.com/CXREN/CBAKD.git
cd CBAKD
moon check && moon test     # 52 tests
```

To use it from your own package, depend on that directory and import it under
an explicit alias — the demo uses `@cbakd`:

```moonbit
import {
  "CXREN/CBAKD" @cbakd,
}
```

Every solver raises `LinAlgError` (dimension mismatch, singular matrix, or a
matrix that is not positive definite), so the calls below sit in a `raise`
context.

## Quick start

Solve a square system, then fit a line in the least-squares sense:

```moonbit
let a = @cbakd.Matrix::new(2, 2, [3.0, 1.0, 1.0, 2.0])
let b = @cbakd.Vector::new([5.0, 5.0])
let x = @cbakd.solve(a, b)               // x = [1, 2]

// Fit y = 2 + 3x from four noisy-free points (intercept column + x column).
let design = @cbakd.Matrix::new(4, 2, [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0])
let y = @cbakd.Vector::new([2.0, 5.0, 8.0, 11.0])
let fit = @cbakd.lstsq(design, y)        // fit = [2, 3]
```

## What's inside

### Core types

- **`Matrix`** — dense row-major doubles: `new`, `zeros`, `filled`,
  `identity`, `get`/`set`, `copy`, `transpose`, `column`, `swap_rows`,
  `mul`, `mul_vec`, `add`, `sub`, `scale`, and the Frobenius / 1 / ∞ norms.
- **`Vector`** — dense doubles: `new`, `zeros`, `filled`, `get`/`set`, `dot`,
  `norm`, `scale`, `add`, `sub`, `axpy`, `to_string`.
- **`LinAlgError`** — `DimensionMismatch`, `Singular`, `NotPositiveDefinite`.

### Solvers

- `solve(a, b)` — square system `A·x = b` via LU with partial pivoting.
- `lstsq(a, b)` — least-squares `min ‖A·x − b‖₂` through the SVD
  pseudoinverse. Full-rank systems get the classical answer; rank-deficient
  and wide (`m < n`) systems get the minimum-norm solution instead of a
  division by zero.

### Factorizations

- `lu(a)` → `LU`, with `LU::solve`, `LU::det`, `LU::inverse`.
- `cholesky(a)` → lower `L` with `A = L·Lᵀ`; also `cholesky_solve(a, b)`.
- `qr(a)` → `QR`, an orthogonal `Q` and upper-triangular `R`; `QR::solve`
  raises `Singular` when `R` has a (near-)zero diagonal entry — use `lstsq`
  for those systems.

### Decompositions & analysis

- `eig_sym(a)` → `(values, vectors)` — a symmetric eigendecomposition.
- `svd(a)` → `(U, s, Vᵀ)` — `A = U·diag(s)·Vᵀ`, singular values descending.
- `pca(x)` → `PCA` — feature means, orthonormal components, per-component
  variance, plus `PCA::transform` for centering and projecting new data.

## Run the demo

```sh
moon run example
```

## Notes on the numerics

- LU uses partial pivoting; a zero pivot raises `Singular`.
- `qr` and `svd` expect a tall matrix (`m ≥ n`); `pca` needs at least two
  samples. `lstsq` accepts either shape.
- The eigensolver and SVD are Jacobi methods: unconditionally convergent for
  symmetric matrices, and accurate even for very small singular values. Their
  stopping rule is relative to the matrix, so a problem scaled by 1e6
  converges on the same criterion as one scaled by 1.
- A rank-deficient matrix is a legal input to `svd`. Singular values at the
  rounding level are reported as exactly zero, and the corresponding columns
  of `U` are completed from the standard basis, so `UᵀU = I` and `VᵀV = I`
  hold for every input — not only for full-rank ones. `A = U·diag(s)·Vᵀ` is
  preserved by the completion because those singular values are zero.
- `lstsq` drops singular values at the same rounding level `svd` does
  (1e-13 of the largest, loosened for very large matrices), which is what
  makes a rank-deficient fit return a finite minimum-norm answer instead of
  `Inf`/`NaN`. A matrix of all zeros is not an error there: its solution is
  `x = 0`.
- `moon test` passes on all three backends — `wasm`, `wasm-gc` and `js` —
  52 / 52 each.

## License

Apache-2.0.
