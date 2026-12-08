///|
/// Singular value decomposition via one-sided Jacobi orthogonalization.
///
/// `svd(a)` factors a tall (`m ≥ n`) matrix as `A = U·diag(s)·Vᵀ`, where `U`
/// (`m × n`) has orthonormal columns, `s` holds the singular values in
/// descending order, and `Vᵀ` (`n × n`) is orthogonal. The one-sided Jacobi
/// method drives the columns of `A` to mutual orthogonality with Givens
/// rotations, so the singular values are the resulting column norms — a
/// scheme that is accurate even when singular values are tiny. Raises
/// `DimensionMismatch` when the matrix has more columns than rows.
///
/// A rank-deficient input is a legal input. When a column of the rotated
/// matrix is exactly zero its norm carries no information and no direction
/// can be read off it; that column of `U` is therefore completed from the
/// standard basis by modified Gram–Schmidt against the columns already
/// fixed. The factorization is unchanged (`s_j = 0` there, so `A = U·S·Vᵀ`
/// still holds), but `UᵀU = I` now holds for every input, not only for
/// full-rank ones.

///|
/// The relative level below which a singular value is rounding residue.
///
/// One decade above the 1e-14 the Jacobi sweeps converge to. A column that
/// small would normalize into a unit vector whose dot products with the real
/// columns are of order 1e-14 / 1e-13 = 0.1 — no longer a direction the
/// factorization can vouch for. Very large matrices get a looser bound,
/// since their rounding error grows with the dimension. `lstsq` uses the same
/// cutoff, so "numerically zero" means one thing across the library.
fn rank_relative_cutoff(m : Int32, n : Int32) -> Double {
  let dim = if m > n { m } else { n }
  let rounding = dim.to_double() * 2.2204460492503131e-16
  if rounding > 1.0e-13 {
    rounding
  } else {
    1.0e-13
  }
}

///|
pub fn svd(a : Matrix) -> (Matrix, Vector, Matrix) raise LinAlgError {
  let m = a.rows()
  let n = a.cols()
  if m < n {
    raise DimensionMismatch
  }
  let u = a.copy()
  let v = Matrix::identity(n)
  let tol = 1.0e-14
  let max_iter = n * n * 50
  let mut iter = 0
  let mut done = false
  while !done && iter < max_iter {
    done = true
    for p in 0..<n {
      for q in (p + 1)..<n {
        // Gram entries for columns p and q.
        let mut alpha = 0.0
        let mut beta = 0.0
        let mut gamma = 0.0
        for i in 0..<m {
          let ap = u.get(i, p)
          let aq = u.get(i, q)
          alpha = alpha + ap * ap
          beta = beta + aq * aq
          gamma = gamma + ap * aq
        }
        let scale = alpha.sqrt() * beta.sqrt()
        if scale > 0.0 && gamma.abs() > tol * scale {
          done = false
          let zeta = (beta - alpha) / (2.0 * gamma)
          let t = if zeta >= 0.0 {
            1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
          } else {
            -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
          }
          let c = 1.0 / (1.0 + t * t).sqrt()
          let s = t * c
          // Rotate columns p and q of the working matrix.
          for i in 0..<m {
            let up = u.get(i, p)
            let uq = u.get(i, q)
            u.set(i, p, c * up - s * uq)
            u.set(i, q, s * up + c * uq)
          }
          // Accumulate the right rotations into V.
          for i in 0..<n {
            let vp = v.get(i, p)
            let vq = v.get(i, q)
            v.set(i, p, c * vp - s * vq)
            v.set(i, q, s * vp + c * vq)
          }
        }
      }
    }
    iter = iter + 1
  }
  // Singular values are the column norms; normalize the columns into U.
  let s = Vector::zeros(n)
  let mut smax = 0.0
  for j in 0..<n {
    let mut norm = 0.0
    for i in 0..<m {
      norm = norm + u.get(i, j) * u.get(i, j)
    }
    s.set(j, norm.sqrt())
    if s.get(j) > smax {
      smax = s.get(j)
    }
  }
  // A column whose norm fell to rounding level carries no direction: what is
  // left there is the residue of the rotations, and dividing by it would turn
  // noise into a unit vector that is not orthogonal to anything.
  let rank_tol = smax * rank_relative_cutoff(m, n)
  let um = Matrix::zeros(m, n)
  let filled = Array::make(n, false)
  // Pass one: every column that carries a direction of its own.
  for j in 0..<n {
    if s.get(j) > rank_tol {
      for i in 0..<m {
        um.set(i, j, u.get(i, j) / s.get(j))
      }
      filled[j] = true
    } else {
      s.set(j, 0.0)
    }
  }
  // Pass two: the columns pinned to zero. Their direction is arbitrary in the
  // factorization, so any orthonormal completion keeps A = U·S·Vᵀ intact.
  // Completing only against pass-one columns (and each other) is what makes
  // UᵀU = I hold; completing against the zero columns themselves would have
  // no direction to work with.
  let cand = Array::make(m, 0.0)
  for j in 0..<n {
    if !filled[j] {
      let mut placed = false
      let mut e = 0
      while !placed && e < m {
        for i in 0..<m {
          cand[i] = if i == e { 1.0 } else { 0.0 }
        }
        // Two passes: the columns in `um` are orthogonal only to working
        // precision, and one pass would leave that error in the completion.
        for _pass in 0..<2 {
          for k in 0..<n {
            if filled[k] {
              let mut d = 0.0
              for i in 0..<m {
                d = d + cand[i] * um.get(i, k)
              }
              for i in 0..<m {
                cand[i] = cand[i] - d * um.get(i, k)
              }
            }
          }
        }
        let mut nv = 0.0
        for i in 0..<m {
          nv = nv + cand[i] * cand[i]
        }
        nv = nv.sqrt()
        if nv > 0.5 {
          for i in 0..<m {
            um.set(i, j, cand[i] / nv)
          }
          placed = true
          filled[j] = true
        }
        e = e + 1
      }
    }
  }
  // Sort singular values descending, permuting U and V columns to match.
  let idx = Array::make(n, 0)
  for i in 0..<n {
    idx[i] = i
  }
  for i in 0..<n {
    let mut best = i
    for k in (i + 1)..<n {
      if s.get(idx[k]) > s.get(idx[best]) {
        best = k
      }
    }
    let t = idx[i]
    idx[i] = idx[best]
    idx[best] = t
  }
  let ss = Vector::zeros(n)
  let us = Matrix::zeros(m, n)
  let vs = Matrix::zeros(n, n)
  for j in 0..<n {
    let src = idx[j]
    ss.set(j, s.get(src))
    for i in 0..<m {
      us.set(i, j, um.get(i, src))
    }
    for i in 0..<n {
      vs.set(i, j, v.get(i, src))
    }
  }
  (us, ss, vs.transpose())
}
