using GPSR.Core.Configuration;
using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Utils;
using System.Collections.Concurrent;
using System.Linq.Expressions;
using System.Runtime.CompilerServices;

namespace GPSR.Core {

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
  // - consider defining a configuration class or struct to encapsulate all the algorithm settings and parameters, which can be passed around as a single object instead of having many individual properties on the PgpAlgorithm class
  // - consider defining a statistics class or struct to encapsulate all the statistics and metrics related to the population and best solution, which can be updated and accessed in a more organized way instead of having many individual properties on the PgpAlgorithm class
  // - consider defining a logging or reporting mechanism to handle the logging of statistics and progress during the algorithm run, which can be easily enabled or disabled and can provide more detailed information if needed without cluttering the core algorithm logic with console output statements
  // - Split Mutation operations into different mutation operators (e.g. SubtreeMutation, PointMutation, HoistMutation, etc.) that can be applied with different probabilities and can be easily extended with new mutation types without modifying the core algorithm logic
  // - Synchronize Run() and RunParallel(), currently RunParallel() is more up to date
  // - Synchronize ModelingTask and Score, so that OptimizationDirection is available only once
  // - Rename Score to Result  

  // GP improvements and extensions to consider:  
  // - implement a Bezier-based encoding, implement a reversed Casteljau algorithm to search control points from data.
  // - implement a Bezier crossover operator that creates offspring by interpolating between two parents in the program space, which can help to explore the search space more smoothly and potentially find better solutions by combining features of both parents in a more nuanced way than simple subtree swapping


  public partial class Algorithm {

    // State
    private FastRandom seedRng;
    private ThreadLocal<FastRandom> rng;
    public FastRandom Rng => rng.Value;
    private object locker;
    private object bestSolutionLocker;

    private int targetVariableIdx;
    private RPN<Symbol>[] population;


    // Configuration
    public IConfiguration Configuration { get; set; }

    // General
    public Task Task { get; set; }
    public DataSet DataSet { get; set; }
    public DataRecord DataRecord { get; set; }


    // GP Settings
    public int Generations { get; set; }
    public int PopulationSize { get; set; }
    public double CrossoverRate { get; set; }
    public double MutationRate { get; set; }    
    public int Elites { get; set; }
    public int SymbolCount { get; set; }
    public int NestingDepth { get; set; }
    public double OperatorToOperandRatio { get; set; }
    public int TournamentSize { get; set; } = 5;


    public List<Function> SelectedNonterminals { get; set; } = [
      Functions.Addition,
      Functions.Subtraction,
      Functions.Multiplication,
      Functions.AnalyticQuotient,
      Functions.ProtectedLogarithm,
      Functions.ProtectedExponential,
      Functions.Sine,
      Functions.Cosine,
      Functions.Tangent,
      Functions.HyperbolicTangent,
      Functions.Pi
    ];

    public List<Terminal> SelectedTerminals { get; set; } = [
      Terminal.Variable,
      Terminal.Constant
    ];


    // GP Operators
    public Func<Algorithm, RPN<Symbol>> Breed { get; set; } = Creation.BreedConstrained;
    public Func<Algorithm, RPN<Symbol>[], Task, int> Select { get; set; } = Selection.TournamentSelection;
    public Func<Algorithm, RPN<Symbol>, RPN<Symbol>, RPN<Symbol>> Crossover { get; set; } = Crossing.Cross;
    public Func<Algorithm, RPN<Symbol>, RPN<Symbol>> Mutate { get; set; } = Mutation.MutateMultiCase;
    public List<Func<Algorithm, RPN<Symbol>, RPN<Symbol>>> Mutators { get; set; } = new List<Func<Algorithm, RPN<Symbol>, RPN<Symbol>>>();
    public Func<Algorithm, RPN<Symbol>, Task, DataRecord, double> Evaluate { get; set; } = Evaluation.EvaluateStack;
    public Func<Algorithm, RPN<Symbol>, Task, DataRecord, Tuple<RPN<Symbol>, double>> Optimizer { get; set; } = Optimization.OptimizeCoefficientsAndConstants;


    // Algorithm control settings
    public int EvaluationCount { get; private set; }
    public bool LogStatistics { get; set; } = false;
    public bool UseParallelization { get; set; } = true;
    public bool UseDeterministicParallelization { get; set; } = true;    
    public int MaxDegreeOfParallelism { get; set; } = -1;
    public int DeterministicSeed { get; set; } = 42;
    public int OptimizationIterations { get; set; } = 10;
    public bool PerformSimplification { get; set; } = false;
    public bool PerformPenalization { get; set; } = false;
    public bool ComputeAllScores { get; set; } = false;
    public bool PerformVariation { get; set; } = false;


    // Statistics
    public double MaxPearsonR => population.Max(x => x.PearsonR);
    public double MaxPearsonR2 => population.Max(x => x.PearsonR2);
    public double MinMAE => population.Min(x => x.MAE);
    public double MinNMSE => population.Min(x => x.NMSE);
    public double MinLength => population.Min(x => x.Count);
    public double MinLD => population.Min(x => x.LD);
    public string BestProgram => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().ToInfixString();
    public string BestProgramRPN => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().ToString();
    public double BestProgramPearsonR => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().PearsonR;
    public double BestProgramPearsonR2 => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().PearsonR2;
    public double BestProgramNMSE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().NMSE;
    public double BestProgramRMSE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().RMSE;
    public double BestProgramMAE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().MAE;
    public double BestProgramMRE => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().MRE;
    public double BestProgramLD => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().LD;
    public List<double> BestProgramEstimatedResults => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().EstimatedResults;
    public List<double> BestProgramTrueResults => population.OrderBy(x => OrderByScore(x, Task.Metric)).First().TrueResults;
    public double MeanPearsonR => population.Average(x => x.PearsonR);
    public double MedianPearsonR => population.Select(x => x.PearsonR).Median();
    public double MeanPearsonR2 => population.Average(x => x.PearsonR2);
    public double MedianPearsonR2 => population.Select(x => x.PearsonR2).Median();
    public double MeanLength => population.Average(x => x.Count);
    public double MedianLength => population.Select(x => x.Count).Median();
    public double MeanLD => population.Average(x => x.LD);
    public double MedianLD => population.Select(x => x.LD).Median();


    public Algorithm(FastRandom randomNumberGenerator,
      int generations = 1000, int populationSize = 1000, int symbolCount = 50, int nestingDepth = 10, double crossoverRate = 1.0, double mutationRate = 0.25, int elites = 1) {
      locker = new object();
      bestSolutionLocker = new object();


      seedRng = randomNumberGenerator;
      rng = new ThreadLocal<FastRandom>(() => { lock (seedRng) { return new FastRandom(seedRng.Next()); } });

      Generations = generations;
      PopulationSize = populationSize;
      CrossoverRate = crossoverRate;
      MutationRate = mutationRate;      
      Elites = elites;
      SymbolCount = symbolCount;
      NestingDepth = nestingDepth;

      UseParallelization = false;
      LogStatistics = false;

      population = new RPN<Symbol>[PopulationSize];
      OperatorToOperandRatio = 1.0 * Functions.All.Count / Functions.All.Sum(x => x.Arity);
    }



    #region Fit and Run

    public async System.Threading.Tasks.Task Fit(Task task, DataSet trainingData, CancellationToken ct) {
      // setup alg-internal data representation
      Task = task;
      DataSet = trainingData;
      var data = trainingData.GetArray(task.VariableIndices.Keys.ToList());
      targetVariableIdx = task.VariableIndices[task.TargetVariable];
      DataRecord = new DataRecord { Data = data, RowCount = trainingData.RowCount, TargetIndex = targetVariableIdx };

      // create and evaluate initial population
      await System.Threading.Tasks.Task.Run(() => Initialize(task, trainingData, data));

      if (ct.IsCancellationRequested) return;

      // run main gp loop
      await System.Threading.Tasks.Task.Run(() => {
        if (Task.OptimizationTargets.Count > 1 && PopulationVariator != null) RunNSGAIILLM(ct); // see Algorithm.Variation.cs
        else if (Task.OptimizationTargets.Count > 1) RunNSGAII(ct);
        else if (UseParallelization && UseDeterministicParallelization) RunParallelDeterministic(ct);
        else if (UseParallelization) RunParallel(ct);
        else Run();
      });
    }

    // create and evaluate initial population
    public void Initialize(Task modelingTask, DataSet trainingData, double[] data) {
      if (UseDeterministicParallelization) rng.Value = new FastRandom(DeriveDeterministicSeed(DeterministicSeed, -1, 0));

      double bestFitScore = modelingTask.Score.GetPessimal();
      RPN<Symbol> bestSolution = null;

      for (int i = 0; i < population.Length;) {
        population[i] = Breed(this);
        double f = Evaluate(this, population[i], modelingTask, DataRecord);

        if (!double.IsNaN(f)) {
          if (modelingTask.Score.IsBetter(f, bestFitScore)) {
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

    #region Helpers

    public void ComputeScores() {
      for (int i = 0; i < population.Length; i++) {
        var p = population[i];
        p.PearsonR = Statistics.PearsonR(p.TrueResults, p.EstimatedResults);
        p.PearsonR2 = p.PearsonR * p.PearsonR;
        p.RMSE = Statistics.RMSE(p.TrueResults, p.EstimatedResults);
        p.NMSE = Statistics.NMSE(p.TrueResults, p.EstimatedResults);
        p.MRE = Statistics.MRE(p.TrueResults, p.EstimatedResults);
        p.MAE = Statistics.MAE(p.TrueResults, p.EstimatedResults);
        p.LD = Metrics.LD.ComputeScore(p);
      }
    }

    public void ComputeScores(DataSet ds) {
      var data = ds.GetArray(Task.VariableIndices.Keys.ToList());
      var targetVarIdx = Task.VariableIndices[Task.TargetVariable];
      DataRecord dr = new DataRecord { Data = data, RowCount = ds.RowCount, TargetIndex = targetVarIdx };

      for (int i = 0; i < population.Length; i++) {
        var p = population[i];
        p.CompiledDelegate = null;
        p.Update(dr);
        Evaluate(this, p, Task, dr);

        p.PearsonR = Statistics.PearsonR(p.TrueResults, p.EstimatedResults);
        p.PearsonR2 = p.PearsonR * p.PearsonR;
        p.RMSE = Statistics.RMSE(p.TrueResults, p.EstimatedResults);
        p.NMSE = Statistics.NMSE(p.TrueResults, p.EstimatedResults);
        p.MRE = Statistics.MRE(p.TrueResults, p.EstimatedResults);
        p.MAE = Statistics.MAE(p.TrueResults, p.EstimatedResults);
        p.LD = Metrics.LD.ComputeScore(p);
      }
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

    private double OrderByScore(RPN<Symbol> p, EvaluationMetric m = EvaluationMetric.NMSE) {
      return m switch {
        EvaluationMetric.PearsonR => 1.0 - Math.Abs(p.PearsonR),
        EvaluationMetric.PearsonR2 => 1.0 - p.PearsonR2,
        EvaluationMetric.NMSE => p.NMSE,
        EvaluationMetric.RMSE => p.RMSE,
        EvaluationMetric.MRE => p.MRE,
        EvaluationMetric.MAE => p.MAE,
        EvaluationMetric.LD => p.LD,
        _ => throw new ArgumentException("Unsupported metric")
      };
    }

    private double[] GetScores(EvaluationMetric metric) {
      return metric switch {
        EvaluationMetric.PearsonR => population.Select(x => x.PearsonR).ToArray(),
        EvaluationMetric.PearsonR2 => population.Select(x => x.PearsonR2).ToArray(),
        EvaluationMetric.NMSE => population.Select(x => x.NMSE).ToArray(),
        EvaluationMetric.RMSE => population.Select(x => x.RMSE).ToArray(),
        EvaluationMetric.MAE => population.Select(x => x.MAE).ToArray(),
        EvaluationMetric.MRE => population.Select(x => x.MRE).ToArray(),
        EvaluationMetric.LD => population.Select(x => x.LD).ToArray(),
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