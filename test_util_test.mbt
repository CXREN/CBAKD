// Shared floating-point comparison helpers for the test suite.

///|
fn close(a : Double, b : Double) -> Bool {
  (a - b).abs() < 1.0e-9
}

///|
fn mat_close(a : @CBAKD.Matrix, b : @CBAKD.Matrix) -> Bool {
  if a.rows() != b.rows() || a.cols() != b.cols() {
    false
  } else {
    let mut ok = true
    for i in 0..<a.rows() {
      for j in 0..<a.cols() {
        if !close(a.get(i, j), b.get(i, j)) {
          ok = false
        }
      }
    }
    ok
  }
}

///|
/// `U·diag(s)`, the first half of an SVD reconstruction.
fn scaled_columns(u : @CBAKD.Matrix, s : @CBAKD.Vector) -> @CBAKD.Matrix {
  let m = @CBAKD.Matrix::zeros(u.rows(), u.cols())
  for i in 0..<u.rows() {
    for j in 0..<u.cols() {
      m.set(i, j, u.get(i, j) * s.get(j))
    }
  }
  m
}

///|
/// Entry-wise closeness relative to the larger Frobenius norm, so the same
/// tolerance works for matrices scaled by 1e6 and by 1.
fn mat_rel_close(a : @CBAKD.Matrix, b : @CBAKD.Matrix, tol : Double) -> Bool {
  if a.rows() != b.rows() || a.cols() != b.cols() {
    return false
  }
  let na = a.norm_fro()
  let nb = b.norm_fro()
  let bigger = if na > nb { na } else { nb }
  let scale = if bigger > 1.0 { bigger } else { 1.0 }
  let mut ok = true
  for i in 0..<a.rows() {
    for j in 0..<a.cols() {
      if (a.get(i, j) - b.get(i, j)).abs() > tol * scale {
        ok = false
      }
    }
  }
  ok
}

///|
/// A deterministic matrix with entries in [-1, 1], so a test can sweep over
/// shapes without carrying a table of literal values.
fn pseudo_random(m : Int32, n : Int32, seed : Int32) -> @CBAKD.Matrix {
  let a = @CBAKD.Matrix::zeros(m, n)
  let mut x = seed
  for i in 0..<m {
    for j in 0..<n {
      x = (x * 1103515245 + 12345) % 2147483647
      a.set(i, j, (x % 2001).to_double() / 1000.0 - 1.0)
    }
  }
  a
}
