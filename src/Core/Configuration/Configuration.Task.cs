using GPSR.Utils.Configuration;

namespace GPSR.Core.Configuration {
  public class TaskConfiguration : ConfigurationBase {
    public string Name { get; set; } = "GPSR";
    public string TargetVariable { get; set; } = "";
    public IList<string> InputVariables { get; set; } = new List<string>();

    // Objectives: Accuracy (= Metric on the target variable, may also be given as the name of the
    // target variable), Complexity, Diversity. Only NSGA-II uses more than the accuracy.
    public List<string> OptimizationTargets { get; set; } = [OptimizationTarget.Accuracy];
    public Dictionary<string, double>? OptimizationTargetWeights { get; set; } // [0-1] per optimization target, null = equal weights

    public EvaluationMetric Metric { get; set; } = EvaluationMetric.NMSE;
    public OptimizationDirection? OptimizationDirection { get; set; }          // null = natural direction of Metric

    // Value range per variable, used to draw constants. Inputs and target without an entry get the
    // [min, max] of their training data (see Task.VariableLimitsDict).
    public Dictionary<string, Tuple<double, double>> VariableLimits { get; set; } = [];

    public PartitioningConfiguration Partitioning { get; set; } = new();

    public override void Validate() {
      Require(!string.IsNullOrWhiteSpace(TargetVariable), "task.targetVariable is missing.");
      Require(InputVariables.Count > 0, "task.inputVariables must not be empty.");
      Require(InputVariables.Distinct().Count() == InputVariables.Count, "task.inputVariables contains duplicates.");
      Require(!InputVariables.Contains(TargetVariable), $"task.targetVariable '{TargetVariable}' must not be an input variable.");

      string[] known = [OptimizationTarget.Accuracy, TargetVariable, OptimizationTarget.Complexity, OptimizationTarget.Diversity];
      foreach (var target in OptimizationTargets.Concat(OptimizationTargetWeights?.Keys ?? Enumerable.Empty<string>()))
        Require(known.Contains(target), $"task: unknown optimization target '{target}' (known: {string.Join(", ", known)}).");
      Require(OptimizationTargets.Contains(OptimizationTarget.Accuracy) || OptimizationTargets.Contains(TargetVariable),
        $"task.optimizationTargets must contain '{OptimizationTarget.Accuracy}'.");

      foreach (var (name, limits) in VariableLimits)
        Require(limits.Item1 <= limits.Item2, $"task.variableLimits.{name}: minimum exceeds maximum.");
      foreach (var partition in new[] { Partitioning.Training, Partitioning.Test })
        Require(partition == null || (partition.Start >= 0 && partition.Count is null or > 0), "task.partitioning: start must not be negative and count must be positive.");
    }
  }

  // Static row ranges of a finite DataSet (applied by Task.Partition).
  public class PartitioningConfiguration {
    public bool Shuffle { get; set; } = false;   // shuffle the rows before the ranges are applied
    public int ShuffleSeed { get; set; } = 42;   // >= 0: reproducible split, < 0: random split
    public DataPartition Training { get; set; } = new();
    public DataPartition? Test { get; set; }
  }

  public class DataPartition {
    public int Start { get; set; } = 0;
    public int? Count { get; set; }              // null = up to the last row
  }
}
