using GPSR.Core.Algorithms;
using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Utils.Configuration;

namespace GPSR.Core.Configuration {

  public enum AlgorithmType {
    GA,       // single-objective: optimizes Task.Metric only
    NSGAII,   // multi-objective: optimizes all Task.OptimizationTargets
    NSGAIILLM // NSGA-II with population-level variation, e.g. by an LLM
  }

  // Settings shared by all algorithms; each algorithm has its own derived configuration.
  // Operators are delegates; configuration files refer to them by method name (see OperatorConverter).
  public abstract class AlgorithmConfiguration : ConfigurationBase {
    public abstract AlgorithmType Type { get; } // "type" in configuration files

    // GP Settings
    public int Generations { get; set; } = 1000;
    public int PopulationSize { get; set; } = 1000;
    public double CrossoverRate { get; set; } = 1.0;
    public double MutationRate { get; set; } = 0.25;
    public int SymbolCount { get; set; } = 50;
    public int NestingDepth { get; set; } = 10;
    public double OperatorToOperandRatio { get; set; } = 1.0 * Functions.All.Count / Functions.All.Sum(x => x.Arity);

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
    public Func<Algorithm, RPN<Symbol>, RPN<Symbol>, RPN<Symbol>> Crossover { get; set; } = Crossing.Cross;
    public Func<Algorithm, RPN<Symbol>, RPN<Symbol>> Mutate { get; set; } = Mutation.MutateMultiCase;      // used if Mutators is empty
    public List<Func<Algorithm, RPN<Symbol>, RPN<Symbol>>> Mutators { get; set; } = [];                    // one is drawn per mutation
    public Func<Algorithm, RPN<Symbol>, Task, DataRecord, double> Evaluate { get; set; } = Evaluation.EvaluateStack;
    public Func<Algorithm, RPN<Symbol>, Task, DataRecord, Tuple<RPN<Symbol>, double>>? Optimizer { get; set; } = Optimization.OptimizeCoefficientsAndConstants; // null = off


    // Algorithm control settings
    public bool LogStatistics { get; set; } = false;
    // All algorithms run in parallel and derive one random stream per (generation, individual) from
    // Seed >= 0: deterministic, the same seed yields the same result for every degree of parallelism.
    // Seed < 0: a new random seed for every run (see Algorithm.EffectiveSeed).
    public int Seed { get; set; } = 42;
    public int MaxDegreeOfParallelism { get; set; } = -1; // -1 = all cores, 1 = sequential
    public int OptimizationIterations { get; set; } = 10;
    public bool PerformSimplification { get; set; } = false;
    public bool PerformPenalization { get; set; } = false; // not evaluated yet
    public bool ComputeAllScores { get; set; } = false;    // not evaluated yet


    public override void Validate() {
      Require(Generations >= 0, "algorithm.generations must not be negative.");
      Require(PopulationSize > 0, "algorithm.populationSize must be positive.");
      Require(CrossoverRate is >= 0 and <= 1, "algorithm.crossoverRate must be in [0, 1].");
      Require(MutationRate is >= 0 and <= 1, "algorithm.mutationRate must be in [0, 1].");
      Require(SymbolCount > 0, "algorithm.symbolCount must be positive.");
      Require(NestingDepth > 0, "algorithm.nestingDepth must be positive.");
      Require(OptimizationIterations >= 0, "algorithm.optimizationIterations must not be negative.");
      Require(MaxDegreeOfParallelism is -1 or > 0, "algorithm.maxDegreeOfParallelism must be -1 (unlimited) or positive.");
      Require(SelectedNonterminals.Count > 0, "algorithm.selectedNonterminals must not be empty.");
      Require(SelectedTerminals.Count > 0, "algorithm.selectedTerminals must not be empty.");
    }
  }
}
