using GPSR.Core.Configuration;
using GPSR.Utils;

namespace GPSR.Core.Algorithms {

  // Multi-objective algorithm. Optimizes all Task.OptimizationTargets.
  public class NSGAII : Algorithm {

    public override NSGAIIAlgorithmConfiguration Configuration { get; }

    public NSGAII(NSGAIIAlgorithmConfiguration configuration) {
      ArgumentNullException.ThrowIfNull(configuration);
      Configuration = configuration;
    }

    #region Extension points for derived algorithms (see Algorithm.NSGAII.LLM.cs)

    // Before the first generation; rank belongs to the initial population.
    protected virtual void OnRunStarting(int[] rank, CancellationToken ct) { }

    protected virtual void OnGenerationStarting(int generation) { }

    // Called once per offspring slot inside the parallel loop: returns a program to use instead of
    // crossover and mutation, or null. If it is not evaluable, the slot falls back to normal breeding.
    protected virtual RPN<Symbol>? ProposeOffspring(int slot) => null;

    // Result of a proposed program inside the parallel loop (NaN = not evaluable).
    protected virtual void OnProposalEvaluated(int slot, double score) { }

    // After the environmental selection; survivorOrder[0..n) are the indices of the survivors in the
    // combined pool, whose offspring occupy [n, 2n). Returns additional text for the log line.
    protected virtual string OnGenerationCompleted(int generation, RPN<Symbol>[] offspring, int[] survivorOrder, int[] rank, CancellationToken ct) => "";

    protected virtual void OnRunCompleted() { }

    #endregion Extension points for derived algorithms

    protected override void Run(CancellationToken ct) {
      // ===========================================================================================
      // NSGA-II for multi-objective symbolic regression.
      //
      // Mirrors GA's shape (deterministic per-slot RNG streams, parallel
      // offspring generation, reused buffers) but replaces single-objective fitness comparison with:
      //   1) Pareto dominance + fast non-dominated sorting (rank),
      //   2) crowding distance (diversity of the objective space, not to be confused with the
      //      "Diversity" optimization target, which measures phenotypic diversity of programs),
      //   3) crowded-comparison binary tournament selection,
      //   4) (mu + mu) environmental selection: parents + offspring are merged, ranked, and the
      //      best populationSize individuals (by rank, then crowding distance) survive.
      //
      // Objective order is fixed once per run (HashSet enumeration order is stable while
      // unmodified) so objective vectors stay comparable across generations.
      // ===========================================================================================

      string[] targets = Task.OptimizationTargets.ToArray();
      int objectiveCount = targets.Length;

      // Per-objective weight, defaulting to equal weighting (Task ctor already fills this in).
      // Weights bias *which* objectives dominate crowding-distance based diversity preservation;
      // they deliberately do NOT influence Pareto dominance itself, which must remain unweighted
      // to stay mathematically correct.
      double[] weights = targets
        .Select(t => Task.OptimizationTargetWeights != null && Task.OptimizationTargetWeights.TryGetValue(t, out var w) ? w : 1.0 / objectiveCount)
        .ToArray();

      // Index of the accuracy objective (the metric-driven target variable), or -1 if not present.
      int accuracyObjectiveIndex = Array.IndexOf(targets, Task.TargetVariable);
      // Further target variables, e.g. R in [V, R, Complexity]: the same program is scored with
      // Task.Metric against their training values.
      AdditionalTarget[] additionalTargets = Task.AdditionalTargetVariables
        .Select(t => new AdditionalTarget(t, Array.IndexOf(targets, t), new List<double>(DataSet.GetDoubleSeries(t).Values)))
        .ToArray();
      int complexityObjectiveIndex = Array.IndexOf(targets, OptimizationTarget.Complexity);
      int diversityObjectiveIndex = Array.IndexOf(targets, OptimizationTarget.Diversity);

      int n = population.Length;

      // Reused buffers across generations to avoid per-generation heap churn.
      RPN<Symbol>[] offspring = new RPN<Symbol>[n];
      RPN<Symbol>[] combinedPop = new RPN<Symbol>[2 * n];
      double[][] combinedObj = new double[2 * n][];
      for (int i = 0; i < 2 * n; i++) combinedObj[i] = new double[objectiveCount];

      int[] rank = new int[n];
      double[] crowd = new double[n];

      // --- evaluate objectives for the initial population and rank it for the first tournament ---
      ComputeAccuracyAndComplexityObjectives(population, combinedObj, n, accuracyObjectiveIndex, complexityObjectiveIndex);
      ComputeAdditionalTargetObjectives(population, combinedObj, n, additionalTargets);
      ComputeDiversityObjective(population, combinedObj, n, diversityObjectiveIndex);
      FastNonDominatedSort(combinedObj, n, rank);
      ComputeCrowdingDistances(combinedObj, n, rank, weights, crowd);

      int crossoverFailed = 0;
      OnRunStarting(rank, ct);

      for (int g = 0; g < Configuration.Generations; g++) {
        if (ct.IsCancellationRequested) break;
        OnGenerationStarting(g);

        int[] evaluationCounts = new int[n];
        int[] crossoverFailures = new int[n];

        // Snapshot for safe capture inside the parallel closure (arrays are not reallocated below).
        RPN<Symbol>[] parents = population;
        int[] parentRank = rank;
        double[] parentCrowd = crowd;

        Parallel.For(0, n, ParallelOptions, i => {
          // The RNG stream belongs to (generation, population index), not to the worker
          // thread executing this iteration.
          SeedRng(g, i);
          RPN<Symbol>? proposal = ProposeOffspring(i);

          while (true) {
            RPN<Symbol> child;
            bool isProposal = proposal != null;

            if (proposal != null) {
              child = proposal;
              proposal = null; // only tried once per slot
            } else {
              RPN<Symbol> c1 = parents[CrowdedTournamentSelect(parentRank, parentCrowd, n)];
              RPN<Symbol> c2 = parents[CrowdedTournamentSelect(parentRank, parentCrowd, n)];
              child = Recombine(c1, c2, ref crossoverFailures[i]);
            }

            double f = Improve(ref child, ref evaluationCounts[i]);
            if (isProposal) OnProposalEvaluated(i, f);

            if (!double.IsNaN(f)) {
              offspring[i] = child;
              break;
            }
            // Do not recreate the RNG here: retries must keep consuming this slot's stream.
          }
        });

        for (int i = 0; i < n; i++) {
          EvaluationCount += evaluationCounts[i];
          crossoverFailed += crossoverFailures[i];
        }

        // --- (mu + mu) environmental selection -------------------------------------------------
        // Merge parents and offspring into the combined buffer, evaluate objectives for the
        // offspring half, then rank + crowd the whole pool of 2n individuals.
        Array.Copy(population, 0, combinedPop, 0, n);
        Array.Copy(offspring, 0, combinedPop, n, n);

        ComputeAccuracyAndComplexityObjectives(offspring, combinedObj, n, accuracyObjectiveIndex, complexityObjectiveIndex, destinationOffset: n);
        ComputeAdditionalTargetObjectives(offspring, combinedObj, n, additionalTargets, destinationOffset: n);
        ComputeDiversityObjective(combinedPop, combinedObj, 2 * n, diversityObjectiveIndex);

        int[] combinedRank = new int[2 * n];
        double[] combinedCrowd = new double[2 * n];
        FastNonDominatedSort(combinedObj, 2 * n, combinedRank);
        ComputeCrowdingDistances(combinedObj, 2 * n, combinedRank, weights, combinedCrowd);

        // Select the best n individuals: sort by (rank asc, crowding desc), ties broken by index
        // for determinism.
        int[] survivorOrder = Enumerable.Range(0, 2 * n).ToArray();
        Array.Sort(survivorOrder, (a, b) => {
          if (combinedRank[a] != combinedRank[b]) return combinedRank[a].CompareTo(combinedRank[b]);
          if (combinedCrowd[a] != combinedCrowd[b]) return combinedCrowd[b].CompareTo(combinedCrowd[a]);
          return a.CompareTo(b);
        });

        // Gather the survivors' objective vectors first: writing them into combinedObj in place
        // would overwrite entries (src < i) that later survivors still need to read.
        RPN<Symbol>[] nextPopulation = new RPN<Symbol>[n];
        double[][] survivorObj = new double[n][];
        for (int i = 0; i < n; i++) {
          int src = survivorOrder[i];
          nextPopulation[i] = combinedPop[src];
          survivorObj[i] = combinedObj[src]; // reuse array instances instead of reallocating
          rank[i] = combinedRank[src];
          crowd[i] = combinedCrowd[src];
        }
        Array.Copy(survivorObj, combinedObj, n);
        // Re-point the second half of combinedObj to fresh arrays: some of its old instances are
        // now referenced from the first half and must not be overwritten next generation.
        for (int i = n; i < 2 * n; i++) combinedObj[i] = new double[objectiveCount];

        population = nextPopulation;
        string logSuffix = OnGenerationCompleted(g, offspring, survivorOrder, rank, ct);

        if (Configuration.LogStatistics) {
          // Report the best individual w.r.t. the accuracy objective within the current rank-0 front,
          // falling back to the plain metric ordering if no accuracy objective is configured.
          var front0 = Enumerable.Range(0, n).Where(i => rank[i] == 0);
          var best = accuracyObjectiveIndex >= 0
            ? population[front0.OrderBy(i => combinedObj[i][accuracyObjectiveIndex]).First()]
            : population.OrderBy(x => OrderByScore(x, Task.Metric)).First();
          // Best score per further target variable within the front (objectives are in minimization form).
          string additionalScores = string.Concat(additionalTargets.Select(t => {
            double v = front0.Min(i => combinedObj[i][t.ObjectiveIndex]);
            if (Task.OptimizationDirection == OptimizationDirection.Maximize) v = -v;
            return $"Best {t.Name} ({Task.Score.Name}): {v:f4}, ";
          }));

          Console.WriteLine(
            $"Gen: {g + 1:d4}, " +
            $"Front0 size: {front0.Count()}/{n}, " +
            $"Best Score ({Task.Score.Name}): {best.Score:f4}, " +
            additionalScores +
            $"MeanSize: {population.Select(x => x.Count).Average():f2}, " +
            $"MedSize: {population.Select(x => x.Count).Median():f2}" +
            logSuffix);
        }
      }
      OnRunCompleted();
    }

    // Fills objective[i][accuracyObjectiveIndex] / objective[i][complexityObjectiveIndex] for
    // pop[0..count), writing into destination[destinationOffset + i]. Both objectives are
    // transformed into minimization form so dominance comparisons never need to know direction.
    private void ComputeAccuracyAndComplexityObjectives(RPN<Symbol>[] pop, double[][] destination, int count, int accuracyObjectiveIndex, int complexityObjectiveIndex, int destinationOffset = 0) {
      bool minimizeAccuracy = Task.OptimizationDirection == OptimizationDirection.Minimize;

      for (int i = 0; i < count; i++) {
        var obj = destination[destinationOffset + i];
        var p = pop[i];

        if (accuracyObjectiveIndex >= 0) {
          // p.Score already holds task.Score.Compute(p), i.e. the value for Task.Metric.
          obj[accuracyObjectiveIndex] = minimizeAccuracy ? p.Score : -p.Score;
        }

        if (complexityObjectiveIndex >= 0) {
          // Program size (bloat control) is always to be minimized.
          obj[complexityObjectiveIndex] = p.Count;
        }
      }
    }

    private sealed record AdditionalTarget(string Name, int ObjectiveIndex, List<double> Actual);

    // Fills the objectives of the further target variables for pop[0..count), writing into
    // destination[destinationOffset + i], in minimization form like the accuracy objective. A score
    // that cannot be computed (NaN, e.g. R2 of a constant variable) counts as the worst value.
    private void ComputeAdditionalTargetObjectives(RPN<Symbol>[] pop, double[][] destination, int count, AdditionalTarget[] targets, int destinationOffset = 0) {
      if (targets.Length == 0) return;
      bool minimize = Task.OptimizationDirection == OptimizationDirection.Minimize;

      Parallel.For(0, count, ParallelOptions, i => {
        var obj = destination[destinationOffset + i];
        foreach (var target in targets) {
          double score = ScoreAgainst(pop[i], target.Actual);
          obj[target.ObjectiveIndex] = double.IsNaN(score) ? double.PositiveInfinity : minimize ? score : -score;
        }
      });
    }

    // Task.Metric of the program's training estimates against other true values. Works on a copy,
    // so the program's own scores (which belong to Task.TargetVariable) stay unchanged.
    private double ScoreAgainst(RPN<Symbol> p, List<double> actual) {
      if (p.EstimatedResults.Count != actual.Count) return double.NaN;
      var probe = new RPN<Symbol>(p) { TrueResults = actual }; // actual is only read
      return Task.Score.Compute(probe, DataRecord);
    }

    // Fills the diversity objective using pairwise phenotypic (estimated-output) distance across
    // the whole supplied pool, so an individual's diversity score reflects how different its
    // predictions are from every other program currently under consideration. Maximizing diversity
    // is expressed in minimization form as the negated average distance.
    private void ComputeDiversityObjective(RPN<Symbol>[] pool, double[][] destination, int count, int diversityObjectiveIndex) {
      if (diversityObjectiveIndex < 0) return;

      int rowCount = DataRecord.RowCount;
      double[] avgDistance = new double[count];

      Parallel.For(0, count, ParallelOptions, i => {
        var ei = pool[i].EstimatedResults;
        double sum = 0;

        for (int j = 0; j < count; j++) {
          if (j == i) continue;
          var ej = pool[j].EstimatedResults;

          double squaredSum = 0;
          for (int k = 0; k < rowCount; k++) {
            double d = ei[k] - ej[k];
            squaredSum += d * d;
          }
          sum += Math.Sqrt(squaredSum / rowCount);
        }

        avgDistance[i] = count > 1 ? sum / (count - 1) : 0.0;
      });

      for (int i = 0; i < count; i++) destination[i][diversityObjectiveIndex] = -avgDistance[i];
    }

    // Standard O(N^2) fast non-dominated sort (Deb et al.). All objectives are assumed to already
    // be in minimization form. Produces a rank per individual (0 = Pareto-optimal front).
    private static void FastNonDominatedSort(double[][] objectives, int count, int[] rank) {
      var dominationCount = new int[count];
      var dominatedIndices = new List<int>[count];
      var currentFront = new List<int>();

      for (int p = 0; p < count; p++) {
        dominatedIndices[p] = new List<int>();

        for (int q = 0; q < count; q++) {
          if (p == q) continue;

          if (Dominates(objectives[p], objectives[q])) {
            dominatedIndices[p].Add(q);
          } else if (Dominates(objectives[q], objectives[p])) {
            dominationCount[p]++;
          }
        }

        if (dominationCount[p] == 0) {
          rank[p] = 0;
          currentFront.Add(p);
        }
      }

      int frontIndex = 0;
      while (currentFront.Count > 0) {
        var nextFront = new List<int>();

        foreach (var p in currentFront) {
          foreach (var q in dominatedIndices[p]) {
            if (--dominationCount[q] == 0) {
              rank[q] = frontIndex + 1;
              nextFront.Add(q);
            }
          }
        }

        frontIndex++;
        currentFront = nextFront;
      }
    }

    // True if a Pareto-dominates b: no worse in any (minimized) objective and strictly better in
    // at least one.
    private static bool Dominates(double[] a, double[] b) {
      bool strictlyBetterInAny = false;

      for (int k = 0; k < a.Length; k++) {
        if (a[k] > b[k]) return false;
        if (a[k] < b[k]) strictlyBetterInAny = true;
      }

      return strictlyBetterInAny;
    }

    // Crowding distance per Deb et al., computed independently within each rank front so that
    // individuals are only compared for density against peers on the same front. Per-objective
    // contributions are scaled by the (user-supplied or uniform) objective weights: this biases
    // which objectives drive diversity preservation without altering Pareto dominance itself.
    private static void ComputeCrowdingDistances(double[][] objectives, int count, int[] rank, double[] weights, double[] crowd) {
      Array.Clear(crowd, 0, count);
      if (count == 0) return;

      int objectiveCount = objectives[0].Length;
      var indicesByRank = Enumerable.Range(0, count).GroupBy(i => rank[i]);

      foreach (var front in indicesByRank) {
        var indices = front.ToArray();
        if (indices.Length == 0) continue;

        for (int k = 0; k < objectiveCount; k++) {
          Array.Sort(indices, (a, b) => objectives[a][k].CompareTo(objectives[b][k]));

          // Boundary individuals of a front are always maximally spread out; keep them.
          crowd[indices[0]] = double.PositiveInfinity;
          crowd[indices[^1]] = double.PositiveInfinity;

          double min = objectives[indices[0]][k];
          double max = objectives[indices[^1]][k];
          double range = max - min;
          if (range <= 0) continue; // all individuals identical in this objective, no contribution

          double weight = weights != null && weights.Length > k ? weights[k] : 1.0;

          for (int idx = 1; idx < indices.Length - 1; idx++) {
            if (double.IsInfinity(crowd[indices[idx]])) continue; // boundary already fixed to infinity
            double contribution = (objectives[indices[idx + 1]][k] - objectives[indices[idx - 1]][k]) / range;
            crowd[indices[idx]] += weight * contribution;
          }
        }
      }
    }

    // Binary crowded-comparison tournament: prefers lower rank, then higher crowding distance
    // (more isolated, i.e. more diverse) individuals; this is the standard NSGA-II parent
    // selection rule.
    private int CrowdedTournamentSelect(int[] rank, double[] crowd, int poolSize) {
      int a = Rng.Next(poolSize);
      int b = Rng.Next(poolSize);
      return CrowdedCompare(a, b, rank, crowd) <= 0 ? a : b;
    }

    private static int CrowdedCompare(int a, int b, int[] rank, double[] crowd) {
      if (rank[a] != rank[b]) return rank[a] < rank[b] ? -1 : 1;
      if (crowd[a] != crowd[b]) return crowd[a] > crowd[b] ? -1 : 1;
      return 0;
    }

  }
}
