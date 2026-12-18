using GPSR.Core;
using GPSR.Utils;

namespace GPSR.Tests.Metrics {
  public class R2Tests {
    private static readonly List<double> Actual = [1, 2, 3, 4, 5];

    [Fact]
    public void PerfectFit_IsOne() {
      Assert.Equal(1.0, Statistics.R2(Actual, [1, 2, 3, 4, 5]), 12);
    }

    [Fact]
    public void KnownValue() {
      // SS_res = 0.25 * 5 = 1.25, SS_tot = 10
      Assert.Equal(1.0 - 1.25 / 10.0, Statistics.R2(Actual, [1.5, 2.5, 3.5, 4.5, 5.5]), 12);
    }

    [Fact]
    public void PredictingTheMean_IsZero() {
      Assert.Equal(0.0, Statistics.R2(Actual, [3, 3, 3, 3, 3]), 12);
    }

    [Fact]
    public void WorseThanMean_IsNegative() {
      Assert.True(Statistics.R2(Actual, [5, 4, 3, 2, 1]) < 0.0); // 1 - 40/10 = -3
      Assert.Equal(-3.0, Statistics.R2(Actual, [5, 4, 3, 2, 1]), 12);
    }

    [Fact]
    public void DiffersFromSquaredPearson_ForScaledOrShiftedPredictions() {
      List<double> scaled = [2, 4, 6, 8, 10];
      double r = Statistics.PearsonR(Actual, scaled);
      Assert.Equal(1.0, r * r, 12); // perfectly correlated ...
      Assert.Equal(1.0 - 55.0 / 10.0, Statistics.R2(Actual, scaled), 12); // ... but far off: SS_res = 55
    }

    [Fact]
    public void ConstantActual_IsNaN() {
      Assert.True(double.IsNaN(Statistics.R2([2, 2, 2], [1, 2, 3])));
    }

    [Fact]
    public void LengthMismatchOrEmpty_IsNaN() {
      Assert.True(double.IsNaN(Statistics.R2([1, 2], [1])));
      Assert.True(double.IsNaN(Statistics.R2([], [])));
    }

    [Fact]
    public void Metric_StoresR2OnProgram_AndKeepsWeightsNonNegative() {
      var p = new RPN<Symbol>([], 0, 0) { TrueResults = Actual, EstimatedResults = [5, 4, 3, 2, 1] };
      var metric = new GPSR.Core.Metrics.R2();

      Assert.Equal(-3.0, metric.Compute(p), 12);
      Assert.Equal(-3.0, p.R2, 12);
      Assert.Equal(0.0, metric.GetScoreCummulative(-3.0));
      Assert.Equal(1.5, metric.GetScoreSum([-3.0, 0.5, 1.0]), 12);
      Assert.True(metric.IsBetter(-1.0, metric.GetPessimal()));
    }
  }
}
