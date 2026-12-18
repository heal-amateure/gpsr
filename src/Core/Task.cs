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
    // Optimization targets that are variables: TargetVariable first, then the further target
    // variables in configured order (scored against the same program by NSGA-II).
    public IReadOnlyList<string> TargetVariables { get; private set; }
    public IEnumerable<string> AdditionalTargetVariables => TargetVariables.Skip(1);
    // Columns a data set needs for this task: input variables and all target variables.
    public IEnumerable<string> DataVariables => InputVariables.Concat(TargetVariables).Distinct();
    public static bool IsVariableTarget(string target) => target is not (OptimizationTarget.Complexity or OptimizationTarget.Diversity or OptimizationTarget.Accuracy);
    public IReadOnlyDictionary<string, double> OptimizationTargetWeights { get; private set; } // [0-1] weights for each optimization target

    // Value ranges used to draw constants. Per variable, the configured limits win; every input and
    // the target variable without configured limits gets the [min, max] of its finite values in the
    // training data. Before Algorithm.Fit (no training data yet) only the configured limits are known.
    // Order: input variables, target variable, then any other configured variable.
    public Dictionary<string, Tuple<double, double>> VariableLimitsDict {
      get => variableLimits ?? Configuration.VariableLimits;
      set { Configuration.VariableLimits = value ?? []; Refresh(); }
    }
    private Dictionary<string, Tuple<double, double>>? dataLimits;     // of the training data
    private Dictionary<string, Tuple<double, double>>? variableLimits; // configured + dataLimits

    // Derived
    public Dictionary<string, int> VariableIndices { get; private set; }
    public IMetric Score { get; private set; }


    public Task(TaskConfiguration configuration) {
      ArgumentNullException.ThrowIfNull(configuration);
      Configuration = configuration;
      Configuration.Updated += (_, _) => Refresh();
      Refresh();
    }

    // The first optimization target that is a variable is the target variable; further variables
    // are additional targets (e.g. {"V", "R", Complexity}).
    public Task(string name, IList<string> inputVariables, HashSet<string> optimizationTargets, EvaluationMetric metric = EvaluationMetric.NMSE, OptimizationDirection optimizationDirection = OptimizationDirection.Minimize, Dictionary<string, double> optimizationTargetWeights = null)
      : this(new TaskConfiguration {
        Name = name,
        TargetVariable = optimizationTargets.FirstOrDefault(IsVariableTarget) ?? optimizationTargets.First(),
        InputVariables = inputVariables,
        OptimizationTargets = optimizationTargets.ToList(),
        OptimizationTargetWeights = optimizationTargetWeights,
        Metric = metric,
        OptimizationDirection = optimizationDirection
      }) { }


    // Splits a static data set into the configured training and test rows; Test is null if no test
    // partition is configured. With ShuffleSeed >= 0 (or without shuffling) the same configuration
    // always yields the same split; with ShuffleSeed < 0 every call shuffles differently.
    public (DataSet Training, DataSet? Test) Partition(DataSet dataSet) {
      var partitioning = Configuration.Partitioning;
      EffectiveShuffleSeed = partitioning.Shuffle ? FastRandom.ResolveSeed(partitioning.ShuffleSeed) : null;
      var source = EffectiveShuffleSeed is int seed ? dataSet.Shuffle(new FastRandom(seed)) : dataSet;
      return (Extract(source, partitioning.Training, "training"),
              partitioning.Test == null ? null : Extract(source, partitioning.Test, "test"));
    }

    // Seed of the last shuffle by Partition (ShuffleSeed, or the random seed drawn for ShuffleSeed < 0);
    // null if Partition did not shuffle.
    public int? EffectiveShuffleSeed { get; private set; }

    private static DataSet Extract(DataSet source, DataPartition partition, string name) {
      int rows = source.RowCount;
      int count = partition.Count ?? rows - partition.Start;
      if (partition.Start < 0 || count <= 0 || partition.Start + (long)count > rows)
        throw new ArgumentOutOfRangeException(nameof(partition), $"The {name} partition (start {partition.Start}, count {partition.Count?.ToString() ?? "open"}) does not fit the {rows} rows of data set '{source.Name}'.");
      return source.Subset(partition.Start, count);
    }

    // Called by Algorithm.Fit.
    internal void Prepare(DataSet trainingData) {
      foreach (var name in TargetVariables)
        if (trainingData.Series.GetValueOrDefault(name) is not Series<double>)
          throw new ArgumentException($"Target variable '{name}' is not a numeric series of data set '{trainingData.Name}'.", nameof(trainingData));
      dataLimits = ComputeDataLimits(trainingData);
      Refresh(); // settings may have been changed directly on Configuration
    }

    private IEnumerable<string> ModelVariables => InputVariables.Append(TargetVariable);

    private Dictionary<string, Tuple<double, double>> ComputeDataLimits(DataSet data) {
      var limits = new Dictionary<string, Tuple<double, double>>();
      foreach (var name in ModelVariables) {
        if (data.Series.GetValueOrDefault(name) is not Series<double> series) continue;
        double min = double.PositiveInfinity, max = double.NegativeInfinity;
        foreach (var v in series.Values) {
          if (!double.IsFinite(v)) continue;
          if (v < min) min = v;
          if (v > max) max = v;
        }
        if (min <= max) limits[name] = Tuple.Create(min, max);
      }
      return limits;
    }

    private Dictionary<string, Tuple<double, double>>? MergeLimits() {
      if (dataLimits == null) return null;
      var configured = Configuration.VariableLimits;
      var limits = new Dictionary<string, Tuple<double, double>>();
      foreach (var name in ModelVariables.Concat(configured.Keys)) {
        if (limits.ContainsKey(name)) continue;
        if (configured.TryGetValue(name, out var c)) limits[name] = c;
        else if (dataLimits.TryGetValue(name, out var d)) limits[name] = d;
      }
      return limits;
    }

    private void Refresh() {
      string Resolve(string target) => target == OptimizationTarget.Accuracy ? TargetVariable : target;

      OptimizationTargets = Configuration.OptimizationTargets.Select(Resolve).ToHashSet();
      TargetVariables = OptimizationTargets.Where(t => t != TargetVariable && IsVariableTarget(t)).Prepend(TargetVariable).ToList();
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

      variableLimits = MergeLimits();
    }
  }
}
