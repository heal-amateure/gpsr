using GPSR.Core.Algorithms;
using GPSR.Core.Metrics;
using GPSR.Core.Operators;
using GPSR.Utils;

namespace GPSR.Tests.Metrics {
  public class ProportionalSelectionTests {

    private static double[] Frequencies(double[] weights, int draws = 200_000) {
      var rng = new FastRandom(42);
      var counts = new double[weights.Length];
      double sum = weights.Sum();
      for (int i = 0; i < draws; i++) counts[Selection.RouletteWheel(weights, sum, rng)]++;
      return counts.Select(c => c / draws).ToArray();
    }

    [Fact]
    public void RouletteWheel_FollowsWeights() {
      var f = Frequencies([1, 0, 3]);
      Assert.Equal(0.25, f[0], 2);
      Assert.Equal(0.0, f[1]); // weight 0 is never drawn
      Assert.Equal(0.75, f[2], 2);
    }

    [Fact]
    public void RouletteWheel_AllZero_IsUniform() {
      var f = Frequencies([0, 0, 0, 0]);
      Assert.All(f, x => Assert.Equal(0.25, x, 2));
    }

    [Fact]
    public void MinimizedMetric_PrefersLowerScores() {
      // NMSE: 0 is best. The old code drew by raw score and therefore preferred the worst program.
      var w = GA.ComputeWeights(new NMSE(), [0.0, 1.0, 9.0]);
      Assert.Equal([1.0, 0.5, 0.1], w);
      var f = Frequencies(w);
      Assert.True(f[0] > f[1] && f[1] > f[2]);
    }

    [Fact]
    public void MaximizedMetrics_ClampNegativeScores() {
      Assert.Equal([0.0, 0.5, 1.0], GA.ComputeWeights(new R2(), [-3.0, 0.5, 1.0]));
      Assert.Equal([0.0, 0.5], GA.ComputeWeights(new PearsonR(), [-0.9, 0.5]));
    }

    [Fact]
    public void NonFiniteScores_GetWeightZero() {
      Assert.Equal([0.0, 0.0, 1.0], GA.ComputeWeights(new R2(), [double.NaN, double.NegativeInfinity, 1.0]));
      Assert.Equal([0.0, 1.0], GA.ComputeWeights(new NMSE(), [double.NaN, 0.0]));
    }
  }
}
