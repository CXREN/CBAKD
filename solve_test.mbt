///|
test "solve solves a square system" {
  let a = @CBAKD.Matrix::new(2, 2, [3.0, 1.0, 1.0, 2.0])
  let b = @CBAKD.Vector::new([5.0, 5.0])
  let x = @CBAKD.solve(a, b)
  assert_true(close(x.get(0), 1.0))
  assert_true(close(x.get(1), 2.0))
}

///|
test "lstsq fits an overdetermined system" {
  let a = @CBAKD.Matrix::new(3, 1, [1.0, 1.0, 1.0])
  let b = @CBAKD.Vector::new([2.0, 3.0, 4.0])
  let x = @CBAKD.lstsq(a, b)
  // Least-squares fit of a constant is the mean.
  assert_true(close(x.get(0), 3.0))
}

///|
test "lstsq stays finite on a rank-deficient system" {
  // Columns 0 and 1 are identical: rank 2, and a QR back-substitution would
  // divide by a zero diagonal entry.
  let a = @CBAKD.Matrix::new(4, 3, [
    1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 1.0, 1.0, 4.0,
  ])
  let b = @CBAKD.Vector::new([1.0, 2.0, 3.0, 4.0])
  let x = @CBAKD.lstsq(a, b)
  for i in 0..<3 {
    assert_true(!x.get(i).is_nan())
    assert_true(x.get(i).abs() < 1.0e12)
  }
  // b lies in the column space, so the fit is exact.
  let residual = a.mul_vec(x)
  for i in 0..<4 {
    assert_true(close(residual.get(i), b.get(i)))
  }
  // Minimum norm: the duplicated columns carry no weight at all, and the
  // third column reproduces b on its own.
  assert_true(close(x.get(0), 0.0))
  assert_true(close(x.get(1), 0.0))
  assert_true(close(x.get(2), 1.0))
}

///|
test "lstsq of a zero matrix is the zero vector" {
  let x = @CBAKD.lstsq(
    @CBAKD.Matrix::zeros(3, 2),
    @CBAKD.Vector::new([1.0, 2.0, 3.0]),
  )
  assert_true(x.length() == 2)
  assert_true(close(x.get(0), 0.0))
  assert_true(close(x.get(1), 0.0))
}

///|
test "lstsq returns the minimum-norm solution for a wide system" {
  let a = @CBAKD.Matrix::new(2, 4, [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
  let b = @CBAKD.Vector::new([3.0, 4.0])
  let x = @CBAKD.lstsq(a, b)
  // Each pair of columns is identical, so the load splits evenly.
  assert_true(close(x.get(0), 1.5))
  assert_true(close(x.get(1), 2.0))
  assert_true(close(x.get(2), 1.5))
  assert_true(close(x.get(3), 2.0))
  let ax = a.mul_vec(x)
  assert_true(close(ax.get(0), 3.0))
  assert_true(close(ax.get(1), 4.0))
  // ||x||² = 12.5 is the smallest among all solutions of A·x = b.
  assert_true(close(x.norm() * x.norm(), 12.5))
}

///|
test "lstsq agrees with the normal equations on a full-rank system" {
  let a = @CBAKD.Matrix::new(4, 2, [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0])
  let b = @CBAKD.Vector::new([2.0, 5.0, 8.0, 11.0])
  let x = @CBAKD.lstsq(a, b)
  assert_true(close(x.get(0), 2.0))
  assert_true(close(x.get(1), 3.0))
}

///|
test "lstsq of a rank-deficient matrix is a pseudoinverse" {
  // Third column is 1.5·col0 − 0.5·col1, so the rank is 2.
  let a = @CBAKD.Matrix::new(5, 3, [
    1.0, 2.0, 0.5, 2.0, -1.0, 3.5, 3.0, 0.0, 4.5, 4.0, 1.0, 5.5, 5.0, 3.0, 6.0,
  ])
  // Solve for each unit vector to assemble A⁺ column by column.
  let ap = @CBAKD.Matrix::zeros(3, 5)
  for j in 0..<5 {
    let e = @CBAKD.Vector::zeros(5)
    e.set(j, 1.0)
    let col = @CBAKD.lstsq(a, e)
    for i in 0..<3 {
      ap.set(i, j, col.get(i))
    }
  }
  // A·A⁺·A = A is the defining property of the pseudoinverse, and it fails
  // loudly (NaN or huge entries) if any singular value was divided by zero.
  assert_true(mat_rel_close(a.mul(ap).mul(a), a, 1.0e-12))
}
