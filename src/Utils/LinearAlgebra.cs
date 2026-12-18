namespace GPSR.Utils {
  public static class LinearAlgebra {

    // Eigendecomposition of a small symmetric matrix by cyclic Jacobi rotations: a = V diag(values) V^T.
    // Column j of vectors is the eigenvector of values[j]. a is not modified.
    public static (double[] Values, double[,] Vectors) SymmetricEigen(double[,] a, int maxSweeps = 100) {
      int n = a.GetLength(0);
      if (a.GetLength(1) != n) throw new ArgumentException("The matrix must be square.", nameof(a));

      var m = (double[,])a.Clone();
      var v = new double[n, n];
      for (int i = 0; i < n; i++) v[i, i] = 1.0;

      for (int sweep = 0; sweep < maxSweeps; sweep++) {
        double off = 0, diag = 0;
        for (int i = 0; i < n; i++) {
          diag += m[i, i] * m[i, i];
          for (int j = i + 1; j < n; j++) off += m[i, j] * m[i, j];
        }
        if (off <= 1e-30 * diag || off == 0) break;

        for (int p = 0; p < n - 1; p++) {
          for (int q = p + 1; q < n; q++) {
            if (m[p, q] == 0) continue;
            // Rotation angle that zeroes m[p, q] (Golub & Van Loan, Algorithm 8.4.1).
            double theta = (m[q, q] - m[p, p]) / (2 * m[p, q]);
            double t = Math.Sign(theta == 0 ? 1 : theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1));
            double c = 1 / Math.Sqrt(t * t + 1), s = t * c;

            for (int k = 0; k < n; k++) { // m = m J
              double mkp = m[k, p], mkq = m[k, q];
              m[k, p] = c * mkp - s * mkq;
              m[k, q] = s * mkp + c * mkq;
            }
            for (int k = 0; k < n; k++) { // m = J^T m
              double mpk = m[p, k], mqk = m[q, k];
              m[p, k] = c * mpk - s * mqk;
              m[q, k] = s * mpk + c * mqk;
            }
            for (int k = 0; k < n; k++) { // v = v J
              double vkp = v[k, p], vkq = v[k, q];
              v[k, p] = c * vkp - s * vkq;
              v[k, q] = s * vkp + c * vkq;
            }
          }
        }
      }

      var values = new double[n];
      for (int i = 0; i < n; i++) values[i] = m[i, i];
      return (values, v);
    }
  }
}
