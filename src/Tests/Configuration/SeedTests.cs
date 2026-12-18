using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Data;
using GPSR.Utils;
using ModelingTask = GPSR.Core.Task;

namespace GPSR.Tests.Configuration {
  public class SeedTests {

    [Fact]
    public void ResolveSeed_KeepsNonNegative_DrawsForNegative() {
      Assert.Equal(0, FastRandom.ResolveSeed(0));
      Assert.Equal(17, FastRandom.ResolveSeed(17));
      var drawn = Enumerable.Range(0, 20).Select(_ => FastRandom.ResolveSeed(-1)).ToList();
      Assert.All(drawn, s => Assert.True(s >= 0));
      Assert.True(drawn.Distinct().Count() > 1);
      Assert.Equal(new FastRandom(3).Next(), FastRandom.FromSeed(3).Next());
    }

    [Fact]
    public void UnseededInstances_Differ() {
      // Before, FastRandom() used the tick count, so instances created in the same millisecond were equal.
      var values = Enumerable.Range(0, 20).Select(_ => new FastRandom().Next()).ToList();
      Assert.True(values.Distinct().Count() > 1);
    }

    [Theory]
    [InlineData(AlgorithmType.GA)]
    [InlineData(AlgorithmType.NSGAII)]
    public void NegativeSeed_IsRandom_AndRepeatableWithEffectiveSeed(AlgorithmType type) {
      (int Seed, string Program, int Evaluations) Run(int seed) {
        AlgorithmConfiguration config = type == AlgorithmType.GA ? new GAAlgorithmConfiguration() : new NSGAIIAlgorithmConfiguration();
        config.Generations = 4;
        config.PopulationSize = 30;
        config.SymbolCount = 15;
        config.Seed = seed;
        var alg = Algorithm.Create(config);
        alg.Fit(new ModelingTask(new TaskConfiguration { TargetVariable = "y", InputVariables = ["x"] }), CreateData(40), CancellationToken.None)
          .GetAwaiter().GetResult();
        return (alg.EffectiveSeed, alg.BestProgramRPN, alg.EvaluationCount);
      }

      var fixedRun = Run(11);
      Assert.Equal(11, fixedRun.Seed);
      Assert.Equal(fixedRun, Run(11));

      var randomRuns = Enumerable.Range(0, 3).Select(_ => Run(-1)).ToList();
      Assert.True(randomRuns.Select(r => r.Seed).Distinct().Count() > 1);
      Assert.All(randomRuns, r => Assert.True(r.Seed >= 0));
      Assert.Equal(randomRuns[0], Run(randomRuns[0].Seed)); // a random run can be repeated
    }

    [Fact]
    public void Partition_NegativeShuffleSeed_IsRandom_AndRepeatable() {
      var ds = CreateData(50);
      ModelingTask Task(int shuffleSeed) => new(new TaskConfiguration {
        TargetVariable = "y", InputVariables = ["x"],
        Partitioning = new() { Shuffle = true, ShuffleSeed = shuffleSeed, Training = new() { Count = 40 }, Test = new() { Start = 40 } }
      });
      List<double> TrainingX(ModelingTask task) => task.Partition(ds).Training.GetDoubleSeries("x").Values;

      var fixedTask = Task(5);
      Assert.Equal(TrainingX(fixedTask), TrainingX(fixedTask));
      Assert.Equal(5, fixedTask.EffectiveShuffleSeed);

      var randomTask = Task(-1);
      var splits = Enumerable.Range(0, 3).Select(_ => (X: TrainingX(randomTask), Seed: randomTask.EffectiveShuffleSeed!.Value)).ToList();
      Assert.True(splits.Select(s => s.Seed).Distinct().Count() > 1);
      Assert.Equal(splits[^1].X, TrainingX(Task(splits[^1].Seed)));

      var unshuffled = new ModelingTask(new TaskConfiguration { TargetVariable = "y", InputVariables = ["x"] });
      unshuffled.Partition(ds);
      Assert.Null(unshuffled.EffectiveShuffleSeed);
    }

    private static DataSet CreateData(int rows) {
      var x = new Series<double> { Name = "x" };
      var y = new Series<double> { Name = "y" };
      for (int i = 0; i < rows; i++) {
        x.Values.Add(i);
        y.Values.Add(3 * i + Math.Sin(i));
      }
      return new DataSet { Series = new Dictionary<string, ISeries> { ["x"] = x, ["y"] = y } };
    }
  }
}
