using GPSR.Core.Configuration;
using GPSR.Core.Metrics;
using GPSR.Data;
using GPSR.Utils;

namespace GPSR.Core {

  public enum EvaluationMetric {
    PearsonR = 0,
    R2 = 1,
    NMSE = 2,
    RMSE = 3,
    MRE = 4,
    MAE = 5,
    DL = 6
  }

  public enum OptimizationDirection {
    Maximize,
    Minimize
  }

  public struct OptimizationTarget {
    public const string Accuracy = "Accuracy"; // Task.Metric on the target variable; Task replaces it by the name of the target variable
    public const string Complexity = "Complexity"; // e.g., number of nodes in the expression tree (goal: usually minimize)
    public const string Diversity = "Diversity"; // e.g., distance from other solutions in the population (goal: usually maximize)
  }

  // The modeling task: which variables are modeled by which inputs, how solutions are scored and which
  // part of the data is used for training and testing. The settings live in Configuration; the
  // remaining properties are derived from it (at the latest when a run starts).
  public class Task {
    public TaskConfiguration Configuration { get; }

    // Settings
    public string Name { get => Configuration.Name; set => Configuration.Name = value; }
    public string TargetVariable => Configuration.TargetVariable;
    public IList<string> InputVariables { get => Configuration.InputVariables; set { Configuration.InputVariables = value; Refresh(); } }
    public EvaluationMetric Metric { get => Configuration.Metric; set { Configuration.Metric = value; Refresh(); } }
    public OptimizationDirection OptimizationDirection { get => Configuration.OptimizationDirection ?? Score.Direction; set => Configuration.OptimizationDirection = value; }

    // Configured optimization targets with Accuracy replaced by the name of the target variable
    public IReadOnlySet<string> OptimizationTargets { get; private set; }
    public IReadOnlyDictionary<string, double> OptimizationTargetWeights { get; private set; } // [0-1] weights for each optimization target

    // Configured limits or, if there are none, the limits of the training data (available after Algorithm.Fit)
    public Dictionary<string, Tuple<double, double>> VariableLimitsDict {
      get => Configuration.VariableLimits.Count > 0 || dataLimits == null ? Configuration.VariableLimits : dataLimits;
      set => Configuration.VariableLimits = value;
    }
    private Dictionary<string, Tuple<double, double>> dataLimits;

    // Derived
    public Dictionary<string, int> VariableIndices { get; private set; }
    public IMetric Score { get; private set; }


    public Task(TaskConfiguration configuration) {
      ArgumentNullException.ThrowIfNull(configuration);
      Configuration = configuration;
      Configuration.Updated += (_, _) => Refresh();
      Refresh();
    }

    // The first optimization target is the target variable.
    public Task(string name, IList<string> inputVariables, HashSet<string> optimizationTargets, EvaluationMetric metric = EvaluationMetric.NMSE, OptimizationDirection optimizationDirection = OptimizationDirection.Minimize, Dictionary<string, double> optimizationTargetWeights = null)
      : this(new TaskConfiguration {
        Name = name,
        TargetVariable = optimizationTargets.First(),
        InputVariables = inputVariables,
        OptimizationTargets = optimizationTargets.ToList(),
        OptimizationTargetWeights = optimizationTargetWeights,
        Metric = metric,
        OptimizationDirection = optimizationDirection
      }) { }


    // Splits a static data set into the configured training and test rows; Test is null if no test
    // partition is configured. The same configuration always yields the same split.
    public (DataSet Training, DataSet? Test) Partition(DataSet dataSet) {
      var partitioning = Configuration.Partitioning;
      var source = partitioning.Shuffle ? dataSet.Shuffle(new FastRandom(partitioning.ShuffleSeed)) : dataSet;
      return (Extract(source, partitioning.Training, "training"),
              partitioning.Test == null ? null : Extract(source, partitioning.Test, "test"));
    }

    private static DataSet Extract(DataSet source, DataPartition partition, string name) {
      int rows = source.RowCount;
      int count = partition.Count ?? rows - partition.Start;
      if (partition.Start < 0 || count <= 0 || partition.Start + (long)count > rows)
        throw new ArgumentOutOfRangeException(nameof(partition), $"The {name} partition (start {partition.Start}, count {partition.Count?.ToString() ?? "open"}) does not fit the {rows} rows of data set '{source.Name}'.");
      return source.Subset(partition.Start, count);
    }

    // Called by Algorithm.Fit.
    internal void Prepare(DataSet trainingData) {
      Refresh(); // settings may have been changed directly on Configuration
      dataLimits = trainingData.GetDoubleSetLimits();
    }

    private void Refresh() {
      string Resolve(string target) => target == OptimizationTarget.Accuracy ? TargetVariable : target;

      OptimizationTargets = Configuration.OptimizationTargets.Select(Resolve).ToHashSet();
      OptimizationTargetWeights = Configuration.OptimizationTargetWeights?.ToDictionary(x => Resolve(x.Key), x => x.Value)
        ?? OptimizationTargets.ToDictionary(x => x, _ => 1.0 / OptimizationTargets.Count);

      VariableIndices = InputVariables.Append(TargetVariable)
        .Select((x, i) => new { Item = x, Index = i })
        .ToDictionary(x => x.Item, x => x.Index);

      Score = Metric switch {
        EvaluationMetric.PearsonR => new PearsonR(),
        EvaluationMetric.R2 => new R2(),
        EvaluationMetric.NMSE => new NMSE(),
        EvaluationMetric.RMSE => new RMSE(),
        EvaluationMetric.MRE => new MRE(),
        EvaluationMetric.MAE => new MAE(),
        EvaluationMetric.DL => new DL(),
        _ => throw new NotImplementedException($"Metric {Metric} not implemented yet.")
      };
    }
  }
}
