/// Convenience solvers built on the factorizations in `factor` and `svd`.
///
/// These are the entry points most callers want: solve a square linear
/// system directly, or fit a possibly rank-deficient system in the
/// least-squares sense.

///|
/// Solve the square system `A·x = b` using LU with partial pivoting.
pub fn solve(a : Matrix, b : Vector) -> Vector raise LinAlgError {
  lu(a).solve(b)
}

///|
/// The cutoff below which a singular value counts as zero.
///
/// It scales with the largest singular value and with the larger dimension,
/// which is the standard choice: anything smaller is at the level of the
/// rounding error that produced it, and keeping its reciprocal would only
/// amplify that error.
fn svd_rank_tolerance(s : Vector, m : Int32, n : Int32) -> Double {
  if s.length() == 0 {
    return 0.0
  }
  s.get(0) * rank_relative_cutoff(m, n)
}

///|
/// Solve the least-squares problem `min ‖A·x − b‖₂`.
///
/// The answer is the minimum-norm solution `x = A⁺·b` computed from the
/// singular value decomposition, with singular values at or below the
/// rounding level dropped. A full-rank tall system therefore gets the
/// classical least-squares solution, while a rank-deficient one gets the
/// shortest vector among all minimizers instead of a division by zero.
/// A zero matrix is not an error: its minimum-norm solution is `x = 0`.
/// Wide systems (`m < n`) are handled through the SVD of `Aᵀ`, so they too
/// return the minimum-norm solution rather than raising.
pub fn lstsq(a : Matrix, b : Vector) -> Vector raise LinAlgError {
  let m = a.rows()
  let n = a.cols()
  if b.length() != m {
    raise DimensionMismatch
  }
  if m >= n {
    let (u, s, vt) = svd(a)
    let tol = svd_rank_tolerance(s, m, n)
    // y = S⁺·Uᵀ·b, keeping only the singular values that survived.
    let y = Vector::zeros(n)
    for i in 0..<n {
      let mut acc = 0.0
      for k in 0..<m {
        acc = acc + u.get(k, i) * b.get(k)
      }
      y.set(i, if s.get(i) > tol { acc / s.get(i) } else { 0.0 })
    }
    // x = V·y, where V = (Vᵀ)ᵀ.
    let x = Vector::zeros(n)
    for j in 0..<n {
      let mut acc = 0.0
      for i in 0..<n {
        acc = acc + vt.get(i, j) * y.get(i)
      }
      x.set(j, acc)
    }
    x
  } else {
    // A is wide, so Aᵀ is tall: svd(Aᵀ) = (u2, s, v2t) gives A = v2·s·u2ᵀ
    // and A⁺ = u2·s⁺·v2ᵀ.
    let (u2, s, v2t) = svd(a.transpose())
    let tol = svd_rank_tolerance(s, n, m)
    let c = Vector::zeros(m)
    for i in 0..<m {
      let mut acc = 0.0
      for k in 0..<m {
        acc = acc + v2t.get(i, k) * b.get(k)
      }
      c.set(i, if s.get(i) > tol { acc / s.get(i) } else { 0.0 })
    }
    let x = Vector::zeros(n)
    for j in 0..<n {
      let mut acc = 0.0
      for i in 0..<m {
        acc = acc + u2.get(j, i) * c.get(i)
      }
      x.set(j, acc)
    }
    x
  }
}
