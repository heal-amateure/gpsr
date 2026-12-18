using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Data;
using GPSR.Utils;
using GPSR.Utils.Configuration;
using ModelingTask = GPSR.Core.Task;

namespace GPSR.Tests.Algorithms {
  // NSGA-II with one or several target variables among the optimization targets.
  public class MultiTargetTests {

    [Fact]
    public void Task_ResolvesTargetVariables() {
      var single = new ModelingTask("torus", ["r", "R"], new HashSet<string> { "V", OptimizationTarget.Complexity });
      Assert.Equal("V", single.TargetVariable);
      Assert.Equal(["V"], single.TargetVariables);

      // R is an input and a further target at the same time.
      var multi = new ModelingTask("torus", ["r", "R"], new HashSet<string> { "V", "R", OptimizationTarget.Complexity });
      Assert.Equal("V", multi.TargetVariable);
      Assert.Equal(["V", "R"], multi.TargetVariables);
      Assert.Equal(["R"], multi.AdditionalTargetVariables);

      var config = new TaskConfiguration { TargetVariable = "V", InputVariables = ["r", "R"], OptimizationTargets = ["Accuracy", "R", "Complexity"] };
      config.Validate();
      Assert.Equal(["V", "R"], new ModelingTask(config).TargetVariables);
    }

    [Fact]
    public void Validate_RejectsDuplicateAndUnknownTargets() {
      var duplicate = new TaskConfiguration { TargetVariable = "V", InputVariables = ["r"], OptimizationTargets = ["Accuracy", "V"] };
      Assert.Throws<ConfigurationException>(duplicate.Validate);

      var weights = new TaskConfiguration {
        TargetVariable = "V", InputVariables = ["r"], OptimizationTargets = ["Accuracy", "Complexity"],
        OptimizationTargetWeights = new() { ["R"] = 0.5 }
      };
      Assert.Throws<ConfigurationException>(weights.Validate);
    }

    [Theory]
    [InlineData("V,Complexity")]
    [InlineData("V,R,Complexity")]
    public void NSGAII_FitsWithOneOrSeveralTargets(string targetList) {
      var targets = targetList.Split(',');
      (string Program, int Evaluations) Run(int degreeOfParallelism) {
        var alg = CreateAlgorithm(degreeOfParallelism);
        alg.Fit(new ModelingTask("torus", ["r", "R"], targets.ToHashSet()), CreateTorus(80), CancellationToken.None).GetAwaiter().GetResult();
        return (alg.BestProgramRPN, alg.EvaluationCount);
      }

      var sequential = Run(1);
      Assert.Equal(sequential, Run(-1)); // still deterministic
    }

    [Fact]
    public void NSGAII_OptimizesTheAdditionalTarget() {
      // Programs that predict R well are Pareto-optimal only if R is an objective.
      var data = CreateTorus(80);
      var actualR = ((Series<double>)data.Series["R"]).Values;
      var actualV = ((Series<double>)data.Series["V"]).Values;

      double BestNmseForR(params string[] targets) {
        var alg = CreateAlgorithm(-1);
        alg.Fit(new ModelingTask("torus", ["r", "R"], targets.ToHashSet()), data, CancellationToken.None).GetAwaiter().GetResult();
        Assert.All(alg.Population, p => Assert.Equal(actualV, p.TrueResults)); // the programs' own scores stay those of V
        return alg.Population.Min(p => Statistics.NMSE(actualR, p.EstimatedResults));
      }

      double withR = BestNmseForR("V", "R", OptimizationTarget.Complexity);
      double withoutR = BestNmseForR("V", OptimizationTarget.Complexity);
      // Without constant optimization the coefficient of R is not tuned exactly (e.g. R*1.03).
      Assert.True(withR < 0.5, $"best NMSE for R: {withR}");
      Assert.True(withR < withoutR / 100, $"with R: {withR}, without R: {withoutR}");
    }

    [Fact]
    public void Fit_RejectsMissingTargetVariable() {
      var alg = CreateAlgorithm(1);
      var task = new ModelingTask("torus", ["r", "R"], new HashSet<string> { "V", "A", OptimizationTarget.Complexity });
      var error = Assert.Throws<ArgumentException>(() => alg.Fit(task, CreateTorus(20), CancellationToken.None).GetAwaiter().GetResult());
      Assert.Contains("'A'", error.Message);
    }

    private static ProbeNSGAII CreateAlgorithm(int degreeOfParallelism) => new(new NSGAIIAlgorithmConfiguration {
      Generations = 6, PopulationSize = 60, SymbolCount = 15, Seed = 3, MaxDegreeOfParallelism = degreeOfParallelism
    });

    private sealed class ProbeNSGAII(NSGAIIAlgorithmConfiguration configuration) : NSGAII(configuration) {
      public RPN<Symbol>[] Population => population;
    }

    private static DataSet CreateTorus(int rows) {
      var rng = new FastRandom(7);
      var r = new Series<double> { Name = "r" };
      var R = new Series<double> { Name = "R" };
      var V = new Series<double> { Name = "V" };
      for (int i = 0; i < rows; i++) {
        double ri = 0.5 + rng.NextDouble(), Ri = 2 + rng.NextDouble();
        r.Values.Add(ri);
        R.Values.Add(Ri);
        V.Values.Add(2 * Math.PI * Math.PI * Ri * ri * ri);
      }
      return new DataSet { Name = "torus", Series = new Dictionary<string, ISeries> { ["r"] = r, ["R"] = R, ["V"] = V } };
    }
  }
}
