using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Data;
using GPSR.Utils;
using DLMetric = GPSR.Core.Metrics.DL;
using ModelingTask = GPSR.Core.Task;

namespace GPSR.Tests.Metrics {
  // Description length after Kronberger et al. (2026), Eq. (7).
  public class DLTests {

    private static Symbol Var(string name, int index, double coefficient = 1.0) => new(new Variable(name, index, coefficient));
    private static Symbol Con(double value) => new(new Constant("c", value));
    private static Symbol Op(Function f) => new(f);

    private static RPN<Symbol> Program(params Symbol[] symbols) {
      var p = new RPN<Symbol>(symbols.Length + 1);
      p.AddRange(symbols);
      return p;
    }

    [Fact]
    public void FunctionComplexity_MatchesTheExamplesOfThePaper() {
      // f = m * v * v / 2: k = 6 (3 operators, 3 variables), n = 4 (*, /, m, v), constant 2 -> log 3
      var kinetic = Program(Var("m", 0), Var("v", 1), Op(Functions.Multiplication), Var("v", 1), Op(Functions.Multiplication), Con(2), Op(Functions.Division));
      Assert.Equal(6 * Math.Log(4) + Math.Log(3), DLMetric.FunctionComplexity(kinetic), 12);
      Assert.Empty(DLMetric.FindParameters(kinetic)); // integers are no parameters

      // f = theta1 * (1 - exp(theta2 * x)): theta2 * x is a coefficient (hidden multiplication);
      // k = 5 (*, -, exp, *, x), n = 4, constant 1 -> log 2; theta1 and theta2 are parameters
      var saturation = Program(Con(0.7), Con(1), Var("x", 0, -1.3), Op(Functions.Exponential), Op(Functions.Subtraction), Op(Functions.Multiplication));
      Assert.Equal(5 * Math.Log(4) + Math.Log(2), DLMetric.FunctionComplexity(saturation), 12);
      Assert.Equal(2, DLMetric.FindParameters(saturation).Count);
    }

    [Fact]
    public void FunctionComplexity_CountsEveryVariableAsOwnSymbol() {
      var sameVariable = Program(Var("x", 0), Var("x", 0), Op(Functions.Addition));
      var twoVariables = Program(Var("x", 0), Var("y", 1), Op(Functions.Addition));
      Assert.Equal(3 * Math.Log(2), DLMetric.FunctionComplexity(sameVariable), 12);
      Assert.Equal(3 * Math.Log(3), DLMetric.FunctionComplexity(twoVariables), 12);
    }

    [Fact]
    public void LinearModel_MatchesHandComputedDescriptionLength() {
      // f = theta * x at its least-squares optimum: the cross term of the Fisher information
      // vanishes, so FIM = diag(sum x^2 / sigma2, m / (2 sigma2^2)) with sigma2 = MSE.
      int m = 50;
      var x = Enumerable.Range(1, m).Select(i => i / 10.0).ToArray();
      var y = x.Select((xi, i) => 2.5 * xi + 0.3 * Math.Sin(7 * i)).ToArray();
      double theta = x.Zip(y).Sum(t => t.First * t.Second) / x.Sum(v => v * v);

      var p = Program(Var("x", 0, theta));
      p.TrueResults = [.. y];
      p.EstimatedResults = [.. x.Select(v => theta * v)];
      var data = new DataRecord { Data = [.. x, .. y], RowCount = m, TargetIndex = 1 };

      double sse = y.Zip(p.EstimatedResults).Sum(t => (t.First - t.Second) * (t.First - t.Second));
      double sigma2 = sse / m;
      double nll = 0.5 * m * (Math.Log(2 * Math.PI * sigma2) + 1);
      double function = 2 * Math.Log(2);                            // x and the hidden *: k = 2, n = 2
      double halfLog12 = 0.5 * Math.Log(12);
      double parameters = 2 * Math.Log(2)
        + Math.Max(0, 0.5 * Math.Log(x.Sum(v => v * v) / sigma2) + Math.Log(Math.Abs(theta)) - halfLog12)
        + Math.Max(0, 0.5 * Math.Log(m / (2 * sigma2 * sigma2)) + Math.Log(sigma2) - halfLog12);

      var c = DLMetric.ComputeComponents(p, data);
      Assert.Equal(nll, c.NegativeLogLikelihood, 9);
      Assert.Equal(function, c.FunctionComplexity, 12);
      Assert.Equal(parameters, c.ParameterComplexity, 6);
      Assert.Equal(2, c.ParameterCount);                           // theta and sigma2
      Assert.Equal(nll + function + parameters, DLMetric.ComputeScore(p, data), 6);
      Assert.Equal(p.DL, c.Total, 6);
      Assert.Equal(theta, p[0].Var.Coefficient);                   // restored after the Jacobian
    }

    [Fact]
    public void UselessParameter_IncreasesDescriptionLength() {
      // y = 2.5 x: adding a constant that does not improve the fit only costs.
      int m = 40;
      var x = Enumerable.Range(1, m).Select(i => i / 8.0).ToArray();
      var y = x.Select((xi, i) => 2.5 * xi + 0.2 * Math.Cos(5 * i)).ToArray();
      var data = new DataRecord { Data = [.. x, .. y], RowCount = m, TargetIndex = 1 };

      double Dl(RPN<Symbol> p) {
        p.TrueResults = [.. y];
        p.EstimatedResults = [.. GPSR.Core.Operators.Evaluation.PredictStack(p, data)];
        return DLMetric.ComputeScore(p, data);
      }

      double simple = Dl(Program(Var("x", 0, 2.5)));
      double padded = Dl(Program(Var("x", 0, 2.5), Con(1e-7), Op(Functions.Addition)));
      Assert.True(simple < padded, $"{simple} vs {padded}");
    }

    [Fact]
    public void Metric_HandlesNegativeDescriptionLengths() {
      var dl = new DLMetric();
      Assert.Throws<InvalidOperationException>(() => dl.Compute(Program(Var("x", 0))));
      Assert.True(dl.GetScoreCummulative(-5) > dl.GetScoreCummulative(-1));
      Assert.True(dl.GetScoreCummulative(-1) > dl.GetScoreCummulative(0));
      Assert.True(dl.GetScoreCummulative(0) > dl.GetScoreCummulative(3));
      Assert.True(dl.GetScoreCummulative(3) > 0);
      Assert.True(dl.IsBetter(-10, -5));
    }

    [Fact]
    public void SymmetricEigen_Reconstructs() {
      var rng = new FastRandom(1);
      int n = 5;
      var a = new double[n, n];
      for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++) a[i, j] = a[j, i] = rng.NextDouble() * 4 - 2;

      var (values, v) = LinearAlgebra.SymmetricEigen(a);
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
          double r = 0, id = 0;
          for (int k = 0; k < n; k++) { r += v[i, k] * values[k] * v[j, k]; id += v[k, i] * v[k, j]; }
          Assert.Equal(a[i, j], r, 10);
          Assert.Equal(i == j ? 1.0 : 0.0, id, 10);
        }
    }

    [Fact]
    public void BestDLModel_IsSelectedOnTraining_AndScoredOnTestWithoutChangingThePopulation() {
      var alg = new NSGAII(new NSGAIIAlgorithmConfiguration { Generations = 3, PopulationSize = 30, SymbolCount = 12, Seed = 2 });
      var task = new ModelingTask(new TaskConfiguration { TargetVariable = "y", InputVariables = ["x"], OptimizationTargets = ["Accuracy", "Complexity"] });
      alg.Fit(task, CreateData(0, 40), CancellationToken.None).GetAwaiter().GetResult();
      alg.ComputeScores();

      var best = alg.GetBestProgram(EvaluationMetric.DL);
      double trainingDL = best.DL;
      var test = alg.Score(best, CreateData(40, 30));

      Assert.True(double.IsFinite(trainingDL));
      Assert.Equal(30, test.TrueResults.Count);
      Assert.NotEqual(trainingDL, test.DL);
      Assert.Same(best, alg.GetBestProgram(EvaluationMetric.DL)); // the population still holds the training scores
      Assert.Equal(trainingDL, best.DL);
    }

    private static DataSet CreateData(int start, int rows) {
      var x = new Series<double> { Name = "x" };
      var y = new Series<double> { Name = "y" };
      for (int i = start; i < start + rows; i++) {
        x.Values.Add(i / 10.0);
        y.Values.Add(3 * i / 10.0 + Math.Sin(i));
      }
      return new DataSet { Series = new Dictionary<string, ISeries> { ["x"] = x, ["y"] = y } };
    }
  }
}
