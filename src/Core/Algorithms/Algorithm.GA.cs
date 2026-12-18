using GPSR.Core.Configuration;
using GPSR.Core.Operators;
using GPSR.Utils;

namespace GPSR.Core.Algorithms {

  // Single-objective, generational genetic algorithm with elitism. Optimizes Task.Metric.
  public class GA : Algorithm {

    public override GAAlgorithmConfiguration Configuration { get; }

    // Scores of the current parent generation, e.g. for Selection.ProportionalSelection
    public double[] FitScores { get; private set; } = [];
    // Selection weights of FitScores (Task.Score.GetScoreCummulative; NaN and negative weights count
    // as 0) and their sum. A higher weight means a better program, whatever the metric's direction.
    public double[] FitWeights { get; private set; } = [];
    public double FitScoreSum { get; private set; }

    public static double[] ComputeWeights(Metrics.IMetric score, double[] fitScores) {
      var weights = new double[fitScores.Length];
      for (int i = 0; i < weights.Length; i++) {
        double w = score.GetScoreCummulative(fitScores[i]);
        weights[i] = double.IsFinite(w) && w > 0.0 ? w : 0.0;
      }
      return weights;
    }

    public GA(GAAlgorithmConfiguration configuration) {
      ArgumentNullException.ThrowIfNull(configuration);
      Configuration = configuration;
    }

    protected override void Run(CancellationToken ct) {
      int n = population.Length;
      int eliteCount = Math.Clamp(Configuration.Elites, 0, n);
      var score = Task.Score;

      double[] fitScores = GetScores(Task.Metric);
      double[] fitScoresNew = new double[n];

      RPN<Symbol>[] populationNew = new RPN<Symbol>[n];

      // Initialize() places the best initial program in slot zero.
      RPN<Symbol> bestSolution = population[0].CloneDeepWithResults();

      double bestFitScore = fitScores[0];
      int crossoverFailed = 0;

      for (int g = 0; g < Configuration.Generations; g++) {
        if (ct.IsCancellationRequested) break;

        FitScores = fitScores;
        FitWeights = ComputeWeights(score, fitScores);
        FitScoreSum = FitWeights.Sum();

        // Rank the current population from best to worst.
        int[] rankedIndices = Enumerable.Range(0, n).ToArray();

        Array.Sort(rankedIndices, (a, b) => {
          if (score.IsBetter(fitScores[a], fitScores[b])) {
            return -1;
          }

          if (score.IsBetter(fitScores[b], fitScores[a])) {
            return 1;
          }

          // Deterministic tie handling.
          return a.CompareTo(b);
        });

        // Copy the best Elites programs without modifying them.
        for (int e = 0; e < eliteCount; e++) {
          int sourceIndex = rankedIndices[e];
          populationNew[e] = population[sourceIndex].CloneDeepWithResults();
          fitScoresNew[e] = fitScores[sourceIndex];
        }

        // Each slot is only written by its corresponding Parallel.For
        // iteration, so these arrays do not require locking.
        int[] evaluationCounts = new int[n];

        int[] crossoverFailures = new int[n];

        Parallel.For(eliteCount, n, ParallelOptions, i => {
          // The RNG stream belongs to (generation, population index),
          // not to the worker thread executing this iteration.
          SeedRng(g, i);

          // Retry until this population slot receives a valid program.
          // The RNG is deliberately seeded outside this loop so retries
          // advance the slot's stream instead of repeating forever.
          while (true) {
            RPN<Symbol> c1 = population[Configuration.Select(this, population, Task)];
            RPN<Symbol> c2 = population[Configuration.Select(this, population, Task)];

            RPN<Symbol> offspring = Recombine(c1, c2, ref crossoverFailures[i]);
            double f = Improve(ref offspring, ref evaluationCounts[i]);

            if (!double.IsNaN(f)) {
              populationNew[i] = offspring;
              fitScoresNew[i] = f;
              break;
            }

            // Do not recreate the RNG here. The next retry must continue
            // consuming this population slot's deterministic stream.
          }
        });

        // Perform the reduction after Parallel.For and scan in index
        // order. This gives deterministic tie handling and removes the
        // bestSolution lock from the parallel hot path.
        for (int i = eliteCount; i < n; i++) {
          double f = fitScoresNew[i];

          if (score.IsBetter(f, bestFitScore)) {
            bestFitScore = f;
            bestSolution = populationNew[i].CloneDeepWithResults();
          }
        }

        int generationalEvaluationCount = 0;

        for (int i = eliteCount; i < n; i++) {
          generationalEvaluationCount += evaluationCounts[i];
          crossoverFailed += crossoverFailures[i];
        }

        EvaluationCount += generationalEvaluationCount;

        // Swap generations.
        var tmpPopulation = population;
        population = populationNew;
        populationNew = tmpPopulation;

        var tmpFitScores = fitScores;
        fitScores = fitScoresNew;
        fitScoresNew = tmpFitScores;

        if (Configuration.LogStatistics) {
          Console.WriteLine(
            $"Gen: {g + 1:d4}, " +
            $"Score ({score.Name}): {bestSolution.Score:f4}, " +
            $"PR: {bestSolution.PearsonR:f4}, " +
            $"PR2: {bestSolution.PearsonR2:f4}, " +
            $"R2: {bestSolution.R2:f4}, " +
            $"NMSE: {bestSolution.NMSE:f4}, " +
            $"LD: {bestSolution.DL:f2}, " +
            $"MeanSize: {population.Select(x => x.Count).Average():f2}, " +
            $"MedSize: {population.Select(x => x.Count).Median():f2}");
        }
      }

      // Ensure public BestProgram/score properties see the global best.
      population[0] = bestSolution.CloneDeepWithResults();

      if (Configuration.LogStatistics) {
        Console.WriteLine();
        Console.WriteLine($"Crossover Failed: {crossoverFailed}");
      }
    }

  }
}
