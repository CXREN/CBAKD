///|
test "svd reconstructs A = U*diag(s)*Vᵀ" {
  let a = @CBAKD.Matrix::new(4, 3, [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
  ])
  let (uu, s, vt) = @CBAKD.svd(a)
  // U·diag(s)
  let us = @CBAKD.Matrix::zeros(4, 3)
  for j in 0..<3 {
    for i in 0..<4 {
      us.set(i, j, uu.get(i, j) * s.get(j))
    }
  }
  assert_true(mat_close(us.mul(vt), a))
  // U has orthonormal columns.
  assert_true(mat_close(uu.transpose().mul(uu), @CBAKD.Matrix::identity(3)))
  // Vᵀ is orthogonal.
  assert_true(mat_close(vt.mul(vt.transpose()), @CBAKD.Matrix::identity(3)))
}

///|
test "svd returns singular values in descending order" {
  let a = @CBAKD.Matrix::new(3, 3, [3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0])
  let (_, s, _) = @CBAKD.svd(a)
  assert_true(close(s.get(0), 3.0))
  assert_true(close(s.get(1), 2.0))
  assert_true(close(s.get(2), 1.0))
}

///|
test "svd of a rank-one matrix has one non-zero singular value" {
  // Outer product [1,2,3,4]ᵀ · [1,1,1] scaled.
  let a = @CBAKD.Matrix::new(4, 3, [
    1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0,
  ])
  let (_, s, _) = @CBAKD.svd(a)
  // Singular value = ||[1,2,3,4]|| * ||[1,1,1]|| = sqrt(30) * sqrt(3).
  let expected = 30.0.sqrt() * 3.0.sqrt()
  assert_true(close(s.get(0), expected))
  assert_true(close(s.get(1), 0.0))
  assert_true(close(s.get(2), 0.0))
}

///|
test "svd raises DimensionMismatch when m < n" {
  let a = @CBAKD.Matrix::zeros(2, 3)
  let is_dim = try {
    let _ = @CBAKD.svd(a)
    false
  } catch {
    DimensionMismatch => true
    _ => false
  }
  assert_true(is_dim)
}

///|
test "svd keeps U orthonormal when the matrix is rank deficient" {
  // Rank one: every column is a multiple of [1, 2, 3, 4].
  let a = @CBAKD.Matrix::new(4, 3, [
    1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0, 4.0, 8.0, 12.0,
  ])
  let (u, s, vt) = @CBAKD.svd(a)
  // Two singular values are zero, but a zero singular value leaves its
  // direction free rather than undefined: U must still be a basis.
  assert_true(close(s.get(1), 0.0))
  assert_true(close(s.get(2), 0.0))
  assert_true(mat_close(u.transpose().mul(u), @CBAKD.Matrix::identity(3)))
  assert_true(mat_close(vt.mul(vt.transpose()), @CBAKD.Matrix::identity(3)))
  assert_true(mat_close(scaled_columns(u, s).mul(vt), a))
}

///|
test "svd keeps U orthonormal when a column is exactly zero" {
  let a = @CBAKD.Matrix::new(3, 3, [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0])
  let (u, s, vt) = @CBAKD.svd(a)
  assert_true(close(s.get(2), 0.0))
  assert_true(mat_close(u.transpose().mul(u), @CBAKD.Matrix::identity(3)))
  assert_true(mat_close(vt.mul(vt.transpose()), @CBAKD.Matrix::identity(3)))
  assert_true(mat_close(scaled_columns(u, s).mul(vt), a))
}

///|
test "svd of a square singular matrix stays orthonormal" {
  let a = @CBAKD.Matrix::filled(4, 4, 1.0)
  let (u, s, vt) = @CBAKD.svd(a)
  assert_true(close(s.get(0), 4.0))
  assert_true(close(s.get(1), 0.0))
  assert_true(close(s.get(2), 0.0))
  assert_true(close(s.get(3), 0.0))
  assert_true(mat_close(u.transpose().mul(u), @CBAKD.Matrix::identity(4)))
  assert_true(mat_close(vt.mul(vt.transpose()), @CBAKD.Matrix::identity(4)))
  assert_true(mat_close(scaled_columns(u, s).mul(vt), a))
}

///|
test "svd of the zero matrix is an orthonormal U with zero singular values" {
  let zero = @CBAKD.Matrix::zeros(3, 2)
  let (u, s, vt) = @CBAKD.svd(zero)
  assert_true(close(s.get(0), 0.0))
  assert_true(close(s.get(1), 0.0))
  assert_true(mat_close(u.transpose().mul(u), @CBAKD.Matrix::identity(2)))
  assert_true(mat_close(vt.mul(vt.transpose()), @CBAKD.Matrix::identity(2)))
  assert_true(mat_close(scaled_columns(u, s).mul(vt), zero))
}

///|
test "svd of a single column normalizes it" {
  let a = @CBAKD.Matrix::new(3, 1, [3.0, 0.0, 4.0])
  let (u, s, vt) = @CBAKD.svd(a)
  assert_true(close(s.get(0), 5.0))
  assert_true(close(u.get(0, 0), 0.6))
  assert_true(close(u.get(2, 0), 0.8))
  assert_true(close(vt.get(0, 0).abs(), 1.0))
}

///|
test "svd is scale invariant" {
  let small = @CBAKD.Matrix::new(4, 2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.5])
  let big = small.scale(1.0e6)
  let (u1, s1, _vt1) = @CBAKD.svd(small)
  let (u2, s2, vt2) = @CBAKD.svd(big)
  // Singular values scale, and the reconstruction stays exact for the
  // magnitude at hand.
  for i in 0..<2 {
    assert_true((s2.get(i) - 1.0e6 * s1.get(i)).abs() <= 1.0e-9 * s2.get(i))
  }
  assert_true(mat_rel_close(scaled_columns(u2, s2).mul(vt2), big, 1.0e-12))
  assert_true(mat_close(u1.transpose().mul(u1), @CBAKD.Matrix::identity(2)))
  assert_true(mat_close(u2.transpose().mul(u2), @CBAKD.Matrix::identity(2)))
}

///|
test "svd stays orthonormal across shapes" {
  let shapes : Array[(Int32, Int32)] = [
    (2, 2),
    (3, 3),
    (4, 2),
    (5, 3),
    (7, 5),
    (9, 6),
  ]
  let mut k = 0
  for shape in shapes {
    let (m, n) = shape
    let a = pseudo_random(m, n, 17 + k)
    let (u, s, vt) = @CBAKD.svd(a)
    assert_true(mat_close(u.transpose().mul(u), @CBAKD.Matrix::identity(n)))
    assert_true(mat_close(vt.mul(vt.transpose()), @CBAKD.Matrix::identity(n)))
    assert_true(mat_rel_close(scaled_columns(u, s).mul(vt), a, 1.0e-12))
    k = k + 1
  }
}
