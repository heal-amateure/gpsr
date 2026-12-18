using GPSR.Utils;
using System;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core.Metrics {
  // Coefficient of determination R² = 1 - SS_res / SS_tot (see Statistics.R2). Not the squared Pearson
  // correlation: R² is 1 only for an exact fit, and it is negative for models worse than the mean.
  public class R2 : IMetric {
    public string Name { get => "R2"; }
    public EvaluationMetric Metric { get => EvaluationMetric.R2; }
    public OptimizationDirection Direction { get => OptimizationDirection.Maximize; }

    public double GetMaxValue() {
      return 1.0;
    }

    public double GetMinValue() {
      return double.MinValue; // unbounded below
    }

    public double GetOptimum() {
      return 1.0;
    }

    public double GetPessimal() {
      return double.MinValue;
    }

    public bool IsBetter(double score1, double score2) {
      return score1 > score2;
    }

    // Proportional selection needs non-negative weights: models worse than the mean count as 0.
    public double GetScoreSum(double[] scores) {
      return scores.Sum(GetScoreCummulative);
    }

    public double GetScoreCummulative(double score) {
      return Math.Max(0.0, score);
    }

    public static double ComputeScore(RPN<Symbol> p) {
      p.R2 = Statistics.R2(p.TrueResults, p.EstimatedResults);
      return p.R2;
    }

    public double Compute(RPN<Symbol> p) {
      return ComputeScore(p);
    }
  }

}
