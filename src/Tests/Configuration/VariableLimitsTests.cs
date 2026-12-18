using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Data;
using ModelingTask = GPSR.Core.Task;

namespace GPSR.Tests.Configuration {
  public class VariableLimitsTests {

    // x in [1, 5], z in [-2, 2], y = 2x + z in [0, 12]; unused is not part of the task.
    private static DataSet CreateData() {
      double[] x = [1, 2, 3, 4, 5], z = [-2, -1, 0, 1, 2], unused = [100, 200, 300, 400, 500];
      var sx = new Series<double> { Name = "x" };
      var sz = new Series<double> { Name = "z" };
      var sy = new Series<double> { Name = "y" };
      var su = new Series<double> { Name = "unused" };
      for (int i = 0; i < x.Length; i++) {
        sx.Values.Add(x[i]);
        sz.Values.Add(z[i]);
        sy.Values.Add(2 * x[i] + z[i]);
        su.Values.Add(unused[i]);
      }
      return new DataSet { Series = new Dictionary<string, ISeries> { ["unused"] = su, ["y"] = sy, ["z"] = sz, ["x"] = sx } };
    }

    private static ModelingTask Fit(Dictionary<string, Tuple<double, double>> configured) {
      var task = new ModelingTask(new TaskConfiguration {
        TargetVariable = "y", InputVariables = ["x", "z"], VariableLimits = configured
      });
      var alg = new GA(new GAAlgorithmConfiguration { Generations = 1, PopulationSize = 5, SymbolCount = 5, Seed = 1 });
      alg.Fit(task, CreateData(), CancellationToken.None).GetAwaiter().GetResult();
      return task;
    }

    [Fact]
    public void NoneConfigured_AllFromTrainingData_OnlyModelVariables() {
      var limits = Fit([]).VariableLimitsDict;
      Assert.Equal(["x", "z", "y"], limits.Keys);
      Assert.Equal(Tuple.Create(1.0, 5.0), limits["x"]);
      Assert.Equal(Tuple.Create(-2.0, 2.0), limits["z"]);
      Assert.Equal(Tuple.Create(0.0, 12.0), limits["y"]);
    }

    [Fact]
    public void PartlyConfigured_RestFromTrainingData() {
      var limits = Fit(new() { ["z"] = Tuple.Create(-10.0, 10.0), ["extra"] = Tuple.Create(0.0, 1.0) }).VariableLimitsDict;
      Assert.Equal(["x", "z", "y", "extra"], limits.Keys);
      Assert.Equal(Tuple.Create(1.0, 5.0), limits["x"]);     // from data
      Assert.Equal(Tuple.Create(-10.0, 10.0), limits["z"]);  // configured wins
      Assert.Equal(Tuple.Create(0.0, 12.0), limits["y"]);    // from data
      Assert.Equal(Tuple.Create(0.0, 1.0), limits["extra"]); // configured, kept
    }

    [Fact]
    public void BeforeFit_OnlyConfigured_AndConfigurationIsNotChanged() {
      var configured = new Dictionary<string, Tuple<double, double>> { ["z"] = Tuple.Create(-10.0, 10.0) };
      var task = new ModelingTask(new TaskConfiguration { TargetVariable = "y", InputVariables = ["x", "z"], VariableLimits = configured });
      Assert.Equal(["z"], task.VariableLimitsDict.Keys);

      var fitted = Fit(configured);
      Assert.Equal(3, fitted.VariableLimitsDict.Count);
      Assert.Equal(["z"], fitted.Configuration.VariableLimits.Keys); // derived limits are not written back
    }

    [Fact]
    public void SettingLimitsAfterFit_IsMergedWithTrainingData() {
      var task = Fit([]);
      task.VariableLimitsDict = new() { ["x"] = Tuple.Create(0.0, 100.0) };
      Assert.Equal(Tuple.Create(0.0, 100.0), task.VariableLimitsDict["x"]);
      Assert.Equal(Tuple.Create(-2.0, 2.0), task.VariableLimitsDict["z"]);
    }
  }
}
