using GPSR.Core.Configuration;
using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Utils;

namespace GPSR.Core.Algorithms {

  // TODO:

  // Performance optimizations to consider:
  // - consider using struct for Symbol and RPN to reduce memory pressure and GC overhead
  // - consider more efficient evaluation buffer management to avoid boxing/unboxing and array resizing (e.g. use a fixed-size array and manage a stack pointer manually)
  // - consider more efficient crossover and mutation implementations that operate directly on the RPN data structure without needing to create intermediate lists or clones (e.g. by implementing subtree swapping and in-place mutation methods on RPN)
  // - consider more efficient selection implementations that avoid creating intermediate lists or using LINQ (e.g. by implementing a custom weighted random selection method that operates directly on arrays)
  // - consider more efficient constant optimization implementations that avoid cloning the entire program for each candidate solution (e.g. by implementing an in-place optimization method that modifies the constants directly on the RPN and only clones when a better solution is found)
  // - consider more efficient simplification implementations that avoid cloning the entire program (e.g. by implementing an in-place simplification method that modifies the RPN directly and only clones when a simpler solution is found)
  // - consider more efficient evaluation implementations that avoid boxing/unboxing and array resizing (e.g. by implementing a custom evaluation method that operates directly on the RPN data structure and uses a fixed-size evaluation buffer)
  // - consider using bitshift-based encoding for operators and operands to reduce memory usage and improve cache performance

  // Refactoring ideas:
  // - consider splitting the PgpAlgorithm class into multiple classes or modules based on functionality (e.g. separate classes for selection, crossover, mutation, evaluation, optimization, etc.) to improve code organization and maintainability
  // - consider defining interfaces or abstract base classes for different components (e.g. ISelector, ICrossoverOperator, IMutationOperator, IEvaluator, IOptimizer, etc.) to allow for more flexible and extensible implementations that can be easily swapped or extended without modifying the core algorithm logic
  // - consider defining a statistics class or struct to encapsulate all the statistics and metrics related to the population and best solution, which can be updated and accessed in a more organized way instead of having many individual properties on the PgpAlgorithm class
  // - consider defining a logging or reporting mechanism to handle the logging of statistics and progress during the algorithm run, which can be easily enabled or disabled and can provide more detailed information if needed without cluttering the core algorithm logic with console output statements
  // - Split Mutation operations into different mutation operators (e.g. SubtreeMutation, PointMutation, HoistMutation, etc.) that can be applied with different probabilities and can be easily extended with new mutation types without modifying the core algorithm logic
  // - Synchronize ModelingTask and Score, so that OptimizationDirection is available only once
  // - Rename Score to Result  

  // GP improvements and extensions to consider:  
  // - implement a Bezier-based encoding, implement a reversed Casteljau algorithm to search control points from data.
  // - implement a Bezier crossover operator that creates offspring by interpolating between two parents in the program space, which can help to explore the search space more smoothly and potentially find better solutions by combining features of both parents in a more nuanced way than simple subtree swapping


  // Base class of all algorithms: holds the state, the initialization, the variation/evaluation steps
  // shared by all main loops and the statistics. A derived class implements the main loop in Run()
  // and narrows Configuration to its own configuration type.
  //
  // Determinism: every random decision must be drawn from Rng after SeedRng(generation, individual).
  // The random streams then belong to the individuals instead of the worker threads, so the result
  // depends on Configuration.Seed only, not on the degree of parallelism.
  public abstract class Algorithm {

    // Configuration (do not change it while Fit is running)
    public abstract AlgorithmConfiguration Configuration { get; }

    // State
    private readonly ThreadLocal<FastRandom> rng;
    public FastRandom Rng => rng.Value;

    protected RPN<Symbol>[] population = [];

    public Task Task { get; private set; }
    public DataSet DataSet { get; private set; }
    public DataRecord DataRecord { get; private set; }
    public int EvaluationCount { get; protected set; }
    // Seed of the current or last run: Configuration.Seed, or the random seed drawn for Seed < 0.
    // Setting Configuration.Seed to it repeats the run.
    public int EffectiveSeed { get; private set; }


    // Statistics
    public double MaxPearsonR => population.Max(x => x.PearsonR);
    public double MaxPearsonR2 => population.Max(x => x.PearsonR2);
    public double MaxR2 => population.Max(x => x.R2);
    public double MinMAE => population.Min(x => x.MAE);
    public double MinNMSE => population.Min(x => x.NMSE);
    public double MinLength => population.Min(x => x.Count);
    public double MinLD => population.Min(x => x.DL);
    public string BestProgram => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().ToInfixString();
    public string BestProgramRPN => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().ToString();
    public double BestProgramPearsonR => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().PearsonR;
    public double BestProgramPearsonR2 => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().PearsonR2;
    public double BestProgramR2 => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().R2;
    public double BestProgramNMSE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().NMSE;
    public double BestProgramRMSE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().RMSE;
    public double BestProgramMAE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().MAE;
    public double BestProgramMRE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().MRE;
    public double BestProgramDL => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().DL;
    public List<double> BestProgramEstimatedResults => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().EstimatedResults;
    public List<double> BestProgramTrueResults => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().TrueResults;
    public double MeanPearsonR => population.Average(x => x.PearsonR);
    public double MedianPearsonR => population.Select(x => x.PearsonR).Median();
    public double MeanPearsonR2 => population.Average(x => x.PearsonR2);
    public double MedianPearsonR2 => population.Select(x => x.PearsonR2).Median();
    public double MeanR2 => population.Average(x => x.R2);
    public double MedianR2 => population.Select(x => x.R2).Median();
    public double MeanLength => population.Average(x => x.Count);
    public double MedianLength => population.Select(x => x.Count).Median();
    public double MeanLD => population.Average(x => x.DL);
    public double MedianLD => population.Select(x => x.DL).Median();


    protected Algorithm() {
      rng = new ThreadLocal<FastRandom>(() => new FastRandom(EffectiveSeed)); // replaced by SeedRng
    }

    // Creates the algorithm that belongs to the (file-based) configuration.
    public static Algorithm Create(AlgorithmConfiguration configuration) => configuration switch {
      NSGAIILLMAlgorithmConfiguration c => new NSGAIILLM(c), // before its base class
      NSGAIIAlgorithmConfiguration c => new NSGAII(c),
      GAAlgorithmConfiguration c => new GA(c),
      _ => throw new NotSupportedException($"No algorithm for {configuration?.GetType().Name ?? "null"}.")
    };


    #region Fit and Run

    public async System.Threading.Tasks.Task Fit(Task task, DataSet trainingData, CancellationToken ct) {
      // Configuration.Seed >= 0: reproducible run; < 0: a new random seed for every run.
      EffectiveSeed = FastRandom.ResolveSeed(Configuration.Seed);

      // setup alg-internal data representation
      Task = task;
      DataSet = trainingData;
      task.Prepare(trainingData);
      var data = trainingData.GetArray(task.VariableIndices.Keys.ToList());
      DataRecord = new DataRecord { Data = data, RowCount = trainingData.RowCount, TargetIndex = task.VariableIndices[task.TargetVariable] };

      // create and evaluate initial population
      await System.Threading.Tasks.Task.Run(() => Initialize());

      if (ct.IsCancellationRequested) return;

      // run main gp loop
      await System.Threading.Tasks.Task.Run(() => Run(ct));
    }

    // Main loop: evolves the population until all generations are done or ct is cancelled.
    protected abstract void Run(CancellationToken ct);

    // create and evaluate initial population
    private void Initialize() {
      SeedRng(-1, 0);
      population = new RPN<Symbol>[Configuration.PopulationSize];

      double bestFitScore = Task.Score.GetPessimal();
      RPN<Symbol> bestSolution = null;

      for (int i = 0; i < population.Length;) {
        population[i] = Configuration.Breed(this);
        double f = Configuration.Evaluate(this, population[i], Task, DataRecord);

        if (!double.IsNaN(f)) {
          if (Task.Score.IsBetter(f, bestFitScore)) {
            bestSolution = (RPN<Symbol>)population[i].CloneDeepWithResults();
            bestFitScore = f;
          }
          i++;
        }
      }
      population[0] = (RPN<Symbol>)bestSolution.CloneDeepWithResults();
      EvaluationCount = 0;
    }

    #endregion Fit and Run

    #region Steps shared by the main loops

    protected ParallelOptions ParallelOptions => new ParallelOptions { MaxDegreeOfParallelism = Configuration.MaxDegreeOfParallelism };

    // Starts the random stream of one individual on the current thread. Retries for the same
    // individual must not call it again, they have to continue the stream.
    protected void SeedRng(int generation, int populationIndex) =>
      rng.Value = new FastRandom(DeriveDeterministicSeed(EffectiveSeed, generation, populationIndex));

    // Crossover and mutation, each applied with its configured rate. Never modifies the parents.
    protected RPN<Symbol> Recombine(RPN<Symbol> parent1, RPN<Symbol> parent2, ref int crossoverFailures) {
      RPN<Symbol> offspring = parent1.CloneDeep();

      if (Rng.NextDouble() < Configuration.CrossoverRate) {
        RPN<Symbol> crossed = Configuration.Crossover(this, parent1, parent2);
        if (crossed != null) offspring = crossed;
        else crossoverFailures++;
      }

      if (Rng.NextDouble() < Configuration.MutationRate) {
        var mutators = Configuration.Mutators;
        var mutate = mutators.Count > 0 ? mutators[Rng.Next(0, mutators.Count)] : Configuration.Mutate;
        offspring = mutate(this, offspring);
      }
      return offspring;
    }

    // Simplification, constant optimization and evaluation. Returns NaN if the program is not evaluable.
    protected double Improve(ref RPN<Symbol> offspring, ref int evaluationCount) {
      if (Configuration.PerformSimplification) offspring = Simplification.Simplify(offspring);

      if (Configuration.Optimizer != null) {
        var optimized = Configuration.Optimizer(this, offspring, Task, DataRecord);
        offspring = optimized.Item1;
        evaluationCount += Configuration.OptimizationIterations;
        return optimized.Item2;
      }

      evaluationCount++;
      return Configuration.Evaluate(this, offspring, Task, DataRecord);
    }

    #endregion Steps shared by the main loops

    #region Helpers

    // All scores of the population on the training data.
    public void ComputeScores() {
      foreach (var p in population) SetAllScores(p, DataRecord);
    }

    // Re-evaluates the population on ds and stores those scores (the BestProgram* statistics then
    // rank by them). To test a model selected on the training data, use Score(program, ds) instead.
    public void ComputeScores(DataSet ds) {
      var dr = CreateDataRecord(ds);
      foreach (var p in population) {
        p.CompiledDelegate = null;
        p.Update(dr);
        Configuration.Evaluate(this, p, Task, dr);
        SetAllScores(p, dr);
      }
    }

    // Best program of the population by metric, ranked by the scores currently stored (those of the
    // training data after Fit and ComputeScores()). Call ComputeScores() first for metrics that are
    // not computed during the run.
    public RPN<Symbol> GetBestProgram(EvaluationMetric metric) =>
      population.OrderBy(x => OrderByScore(x, metric)).First();

    // A copy of program with all scores on ds; the population stays unchanged. If the program is not
    // evaluable on ds, the scores are NaN.
    public RPN<Symbol> Score(RPN<Symbol> program, DataSet ds) {
      var dr = CreateDataRecord(ds);
      var copy = program.CloneDeep();
      copy.Update(dr);
      if (double.IsNaN(Configuration.Evaluate(this, copy, Task, dr))) {
        copy.Score = copy.PearsonR = copy.PearsonR2 = copy.R2 = copy.RMSE = copy.NMSE = copy.MRE = copy.MAE = copy.DL = double.NaN;
        return copy;
      }
      SetAllScores(copy, dr);
      return copy;
    }

    private DataRecord CreateDataRecord(DataSet ds) =>
      new DataRecord { Data = ds.GetArray(Task.VariableIndices.Keys.ToList()), RowCount = ds.RowCount, TargetIndex = Task.VariableIndices[Task.TargetVariable] };

    private static void SetAllScores(RPN<Symbol> p, DataRecord dr) {
      p.PearsonR = Statistics.PearsonR(p.TrueResults, p.EstimatedResults);
      p.PearsonR2 = p.PearsonR * p.PearsonR;
      p.R2 = Statistics.R2(p.TrueResults, p.EstimatedResults);
      p.RMSE = Statistics.RMSE(p.TrueResults, p.EstimatedResults);
      p.NMSE = Statistics.NMSE(p.TrueResults, p.EstimatedResults);
      p.MRE = Statistics.MRE(p.TrueResults, p.EstimatedResults);
      p.MAE = Statistics.MAE(p.TrueResults, p.EstimatedResults);
      p.DL = Metrics.DL.ComputeScore(p, dr);
    }

    // Predicts the target with the best program; ds only needs the input variables.
    public double[] Predict(DataSet ds) {
      var best = population.OrderBy(x => OrderByScore(x, Task.Metric)).First();
      var rowCount = ds.RowCount;
      var data = new double[Task.VariableIndices.Count * rowCount];
      foreach (var v in Task.InputVariables) {
        ds.Series[v].Values.CopyTo(data, Task.VariableIndices[v] * rowCount);
      }
      var dr = new DataRecord { Data = data, RowCount = rowCount, TargetIndex = Task.VariableIndices[Task.TargetVariable] };
      return Evaluation.PredictStack(best, dr);
    }

    protected static double OrderByScore(RPN<Symbol> p, EvaluationMetric m = EvaluationMetric.NMSE) {
      return m switch {
        EvaluationMetric.PearsonR => 1.0 - Math.Abs(p.PearsonR),
        EvaluationMetric.R2 => 1.0 - p.R2,
        EvaluationMetric.NMSE => p.NMSE,
        EvaluationMetric.RMSE => p.RMSE,
        EvaluationMetric.MRE => p.MRE,
        EvaluationMetric.MAE => p.MAE,
        EvaluationMetric.DL => p.DL,
        _ => throw new ArgumentException("Unsupported metric")
      };
    }

    protected double[] GetScores(EvaluationMetric metric) {
      return metric switch {
        EvaluationMetric.PearsonR => population.Select(x => x.PearsonR).ToArray(),
        EvaluationMetric.R2 => population.Select(x => x.R2).ToArray(),
        EvaluationMetric.NMSE => population.Select(x => x.NMSE).ToArray(),
        EvaluationMetric.RMSE => population.Select(x => x.RMSE).ToArray(),
        EvaluationMetric.MAE => population.Select(x => x.MAE).ToArray(),
        EvaluationMetric.MRE => population.Select(x => x.MRE).ToArray(),
        EvaluationMetric.DL => population.Select(x => x.DL).ToArray(),
        _ => throw new ArgumentException("Unsupported metric: " + metric)
      };
    }

    private static int DeriveDeterministicSeed(int masterSeed, int generation, int populationIndex) {
      unchecked {
        uint x = (uint)masterSeed;

        // generation + 2 allows generation == -1 for initialization.
        x ^= (uint)(generation + 2) * 0x9E3779B9u;
        x ^= (uint)(populationIndex + 1) * 0x85EBCA6Bu;

        // Stable integer avalanche hash.
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;

        return (int)x;
      }
    }

    #endregion Helpers

  }
}