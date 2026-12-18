using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Utils;

namespace GPSR.Core.Metrics {

  // Description length (codelength in nats) as defined by Kronberger, de França, Bartlett, Desmond
  // and Ferreira (2026), "Guiding Multi-Objective Genetic Programming with Description Length
  // Improves Symbolic Regression Solutions", arXiv:2605.22374, Eq. (7), which builds on Bartlett,
  // Desmond and Ferreira (2022), "Exhaustive Symbolic Regression", arXiv:2211.11461:
  //
  //   DL = -log L(y | theta, sigma2)                                          negative log-likelihood
  //      + k log n + sum_j log(|c_j| + 1)                                     function complexity
  //      + p log 2 + sum_i max(0, 1/2 log S_ii + log|rot_i| - 1/2 log 12)     parameter complexity
  //
  // - Likelihood: i.i.d. Gaussian errors. The noise variance is not known; it is profiled per model,
  //   sigma2 = MSE (bounded below by (SigmaMinFactor * rms(y))^2 so that exact fits stay finite).
  // - k: nodes that are operators or variables. Constants and parameters are not nodes, but the
  //   multiplication hidden in a variable with a coefficient (theta * x) is one. n: distinct symbols
  //   among these nodes; every variable is a symbol of its own.
  // - c_j: integer-valued constants and coefficients (e.g. 2 in x * 2). They are not parameters.
  // - Parameters: the non-integer constants and coefficients (theta) and sigma2, so p = p_theta + 1.
  //   FIM = U S V^T is the observed Fisher information of (theta, sigma2) and rot = V^T (theta, sigma2):
  //   every direction costs a sign bit plus its magnitude on a lattice of spacing sqrt(12 / S_ii).
  //
  // Deviations from the paper:
  // - The theta-theta block of the Fisher information uses the Gauss-Newton approximation
  //   J^T J / sigma2 (Jacobian by central differences) instead of the exact Hessian; the terms with
  //   sigma2 are exact. Both agree at the maximum-likelihood estimate of a well-fitting model.
  // - The parameters are not re-fitted here (the paper runs Levenberg-Marquardt first): DL uses the
  //   values the run produced, so configure a constant optimizer to get parameters near the optimum.
  public class DL : IMetric {
    public string Name { get => "DL"; }
    public EvaluationMetric Metric { get => EvaluationMetric.DL; }
    public OptimizationDirection Direction { get => OptimizationDirection.Minimize; }

    // Lower bound of the noise standard deviation, relative to the root mean square of the target.
    public const double SigmaMinFactor = 1e-8;
    // Fisher information entries above this (or non-finite ones) make the parameter cost maximal (as in the paper).
    public const double MaxFisherEntry = 1e30;

    // DL is unbounded in both directions (the likelihood term becomes negative for small errors).
    public double GetMaxValue() => double.MaxValue;
    public double GetMinValue() => double.MinValue;
    public double GetOptimum() => double.MinValue;
    public double GetPessimal() => double.MaxValue;

    public bool IsBetter(double score1, double score2) => score1 < score2;

    public double GetScoreSum(double[] scores) => scores.Select(GetScoreCummulative).Sum();

    // Positive and strictly decreasing for every finite DL (also for negative ones): 1 / (1 + s) for
    // s >= 0, 1 - s below.
    public double GetScoreCummulative(double score) =>
      double.IsNaN(score) ? 0 : score >= 0 ? 1.0 / (1.0 + score) : 1.0 - score;

    public double Compute(RPN<Symbol> p) =>
      throw new InvalidOperationException("DL needs the data the program was evaluated on: use Compute(p, data).");

    public double Compute(RPN<Symbol> p, DataRecord data) => ComputeScore(p, data);

    // Uses p.EstimatedResults / p.TrueResults (from the evaluation of p on data) and re-evaluates p
    // on data for the Fisher information. Sets p.DL.
    public static double ComputeScore(RPN<Symbol> p, DataRecord data) {
      p.DL = ComputeComponents(p, data).Total;
      return p.DL;
    }

    public readonly record struct Components(double NegativeLogLikelihood, double FunctionComplexity, double ParameterComplexity, int ParameterCount, double NoiseVariance) {
      public double Total => NegativeLogLikelihood + FunctionComplexity + ParameterComplexity;
    }

    public static Components ComputeComponents(RPN<Symbol> p, DataRecord data) {
      int m = p.TrueResults.Count;
      if (m == 0 || p.EstimatedResults.Count != m) return new Components(double.NaN, double.NaN, double.NaN, 0, double.NaN);

      // --- negative log-likelihood with profiled noise variance -----------------------------------
      double sse = 0, sumY2 = 0;
      for (int i = 0; i < m; i++) {
        double r = p.TrueResults[i] - p.EstimatedResults[i];
        sse += r * r;
        sumY2 += p.TrueResults[i] * p.TrueResults[i];
      }
      if (!double.IsFinite(sse)) return new Components(double.NaN, double.NaN, double.NaN, 0, double.NaN);
      double sigmaMin = SigmaMinFactor * Math.Sqrt(sumY2 / m);
      double sigma2 = Math.Max(sse / m, Math.Max(sigmaMin * sigmaMin, double.Epsilon));
      double nll = 0.5 * m * Math.Log(2 * Math.PI * sigma2) + sse / (2 * sigma2);

      var parameters = FindParameters(p);
      double functionComplexity = FunctionComplexity(p);
      double parameterComplexity = ParameterComplexity(p, data, parameters, sigma2, sse);
      return new Components(nll, functionComplexity, parameterComplexity, parameters.Count + 1, sigma2);
    }

    // k log n + sum_j log(|c_j| + 1)
    public static double FunctionComplexity(RPN<Symbol> p) {
      int k = 0;
      var symbols = new HashSet<string>();
      double constants = 0;

      foreach (var sym in p) {
        switch (sym.Type) {
          case SymbolType.Operator:
            k++;
            symbols.Add("f:" + sym.Opr.Symbol);
            break;
          case SymbolType.Variable:
            k++;
            symbols.Add("v:" + sym.Var.Name);
            double c = sym.Var.Coefficient;
            if (c != 1.0) {
              k++; // c * x
              symbols.Add("f:" + Functions.Multiplication.Symbol);
              if (IsInteger(c)) constants += Math.Log(Math.Abs(c) + 1);
            }
            break;
          case SymbolType.Constant:
            if (IsInteger(sym.Con.Value)) constants += Math.Log(Math.Abs(sym.Con.Value) + 1);
            break;
        }
      }
      int n = symbols.Count;
      return (n > 1 ? k * Math.Log(n) : 0.0) + constants;
    }

    // Free parameters: (index in p, whether it is the coefficient of a variable).
    public static List<(int Index, bool IsCoefficient)> FindParameters(RPN<Symbol> p) {
      var parameters = new List<(int, bool)>();
      for (int i = 0; i < p.Count; i++) {
        var sym = p[i];
        if (sym.Type == SymbolType.Constant && !IsInteger(sym.Con.Value)) parameters.Add((i, false));
        else if (sym.Type == SymbolType.Variable && sym.Var.Coefficient != 1.0 && !IsInteger(sym.Var.Coefficient)) parameters.Add((i, true));
      }
      return parameters;
    }

    private static bool IsInteger(double v) => double.IsFinite(v) && v == Math.Floor(v);

    // p log 2 + sum_i max(0, 1/2 log S_ii + log|rot_i| - 1/2 log 12) over (theta, sigma2).
    private static double ParameterComplexity(RPN<Symbol> p, DataRecord data, List<(int Index, bool IsCoefficient)> parameters, double sigma2, double sse) {
      int m = p.TrueResults.Count;
      int pTheta = parameters.Count;
      int dim = pTheta + 1;

      double[] values = new double[dim];
      for (int j = 0; j < pTheta; j++) values[j] = Get(p[parameters[j].Index], parameters[j].IsCoefficient);
      values[pTheta] = sigma2;

      // Jacobian of the model output with respect to theta (central differences).
      double[][] jacobian = new double[pTheta][];
      if (pTheta > 0) {
        if (data == null || data.RowCount != m) return double.MaxValue;
        var probe = p.CloneDeep();
        for (int j = 0; j < pTheta; j++) {
          var (index, isCoefficient) = parameters[j];
          double theta = values[j];
          double h = 1e-6 * Math.Max(Math.Abs(theta), 1.0);
          Set(probe[index], isCoefficient, theta + h);
          double[] up = Evaluation.PredictStack(probe, data);
          Set(probe[index], isCoefficient, theta - h);
          double[] down = Evaluation.PredictStack(probe, data);
          Set(probe[index], isCoefficient, theta);
          jacobian[j] = new double[m];
          for (int i = 0; i < m; i++) jacobian[j][i] = (up[i] - down[i]) / (2 * h);
        }
      }

      // Observed Fisher information of the NLL = m/2 log(2 pi sigma2) + SSE / (2 sigma2).
      var fim = new double[dim, dim];
      for (int a = 0; a < pTheta; a++) {
        for (int b = a; b < pTheta; b++) {
          double s = 0;
          for (int i = 0; i < m; i++) s += jacobian[a][i] * jacobian[b][i];
          fim[a, b] = fim[b, a] = s / sigma2;                            // Gauss-Newton
        }
        double cross = 0;                                                 // d2 NLL / (d theta_a d sigma2)
        for (int i = 0; i < m; i++) cross += (p.TrueResults[i] - p.EstimatedResults[i]) * jacobian[a][i];
        fim[a, pTheta] = fim[pTheta, a] = cross / (sigma2 * sigma2);
      }
      fim[pTheta, pTheta] = -m / (2 * sigma2 * sigma2) + sse / (sigma2 * sigma2 * sigma2); // = m / (2 sigma2^2) at sigma2 = MSE

      foreach (var f in fim)
        if (!double.IsFinite(f) || Math.Abs(f) > MaxFisherEntry) return double.MaxValue;

      double[] eigenvalues;
      double[,] eigenvectors;
      try {
        (eigenvalues, eigenvectors) = LinearAlgebra.SymmetricEigen(fim);
      } catch (Exception) {
        return double.MaxValue;
      }

      double halfLog12 = 0.5 * Math.Log(12.0);
      double cost = dim * Math.Log(2.0);
      for (int j = 0; j < dim; j++) {
        double s = Math.Max(eigenvalues[j], 0.0);                         // negative eigenvalues -> 0
        double rotated = 0;
        for (int i = 0; i < dim; i++) rotated += eigenvectors[i, j] * values[i];
        if (s == 0 || rotated == 0) continue;                             // log 0 = -inf, clamped to 0
        cost += Math.Max(0.0, 0.5 * Math.Log(s) + Math.Log(Math.Abs(rotated)) - halfLog12);
      }
      return double.IsFinite(cost) ? cost : double.MaxValue;
    }

    private static double Get(Symbol s, bool isCoefficient) => isCoefficient ? s.Var.Coefficient : s.Con.Value;

    private static void Set(Symbol s, bool isCoefficient, double value) {
      if (isCoefficient) s.Var.Coefficient = value;
      else s.Con.Value = value;
    }
  }

}
