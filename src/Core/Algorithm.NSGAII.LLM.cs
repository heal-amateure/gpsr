using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Utils;

namespace GPSR.Core {

  // Population-level variation (e.g. an LLM acting as a mutation operator) for NSGA-II.
  //
  // RunNSGAIIWithVariation is a copy of RunNSGAII extended by two parts:
  //   (a) PopulationVariator: started asynchronously at the end of a generation on a snapshot of
  //       the population; its result is published as a VariationPool at a later generation boundary.
  //   (b) VariationInjector: called synchronously per offspring slot inside the parallel loop;
  //       returns a pool candidate to use instead of crossover/mutation, or null.
  //
  // Fit() uses RunNSGAIIWithVariation instead of RunNSGAII whenever PopulationVariator is set.
  // See Operators/Variation.cs for the pool, the feedback and the default injector.
  public partial class Algorithm {

    // Part (a), see above. Setting it enables population variation for multi-objective runs.
    public Func<Algorithm, PopulationSnapshot, CancellationToken, System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>>>? PopulationVariator { get; set; }
    // Part (b), see above.
    public Func<Algorithm, VariationPool, VariationCandidate?>? VariationInjector { get; set; } = Variation.InjectFromPool;
    public double VariationInjectionRate { get; set; } = 0.05;     // fraction of offspring slots filled from the pool
    public int VariationMaxAge { get; set; } = -1;                 // max generations between snapshot and injection (-1 = unlimited)
    public int PopulationVariationInterval { get; set; } = 1;      // start a new round every k generations (if none is running)
    public bool WaitForPopulationVariation { get; set; } = false;  // block the main loop until a round completes (reproducible, slow)

    // Run state of the population variation
    public int CurrentGeneration { get; private set; }
    public VariationFeedback VariationFeedback { get; private set; } = new VariationFeedback();
    public string? LastVariationError { get; private set; }


    public void RunNSGAIILLM(CancellationToken ct) {
      // ===========================================================================================
      // NSGA-II (see RunNSGAII) with population-level variation (parts (a) and (b), see above).
      // Without a published pool, the RNG streams and therefore the results are identical to
      // RunNSGAII.
      // ===========================================================================================

      string[] targets = Task.OptimizationTargets.ToArray();
      int objectiveCount = targets.Length;

      double[] weights = targets
        .Select(t => Task.OptimizationTargetWeights != null && Task.OptimizationTargetWeights.TryGetValue(t, out var w) ? w : 1.0 / objectiveCount)
        .ToArray();

      int accuracyObjectiveIndex = Array.IndexOf(targets, Task.TargetVariable);
      int complexityObjectiveIndex = Array.IndexOf(targets, OptimizationTarget.Complexity);
      int diversityObjectiveIndex = Array.IndexOf(targets, OptimizationTarget.Diversity);

      int n = PopulationSize;

      // Reused buffers across generations to avoid per-generation heap churn.
      RPN<Symbol>[] offspring = new RPN<Symbol>[n];
      RPN<Symbol>[] combinedPop = new RPN<Symbol>[2 * n];
      double[][] combinedObj = new double[2 * n][];
      for (int i = 0; i < 2 * n; i++) combinedObj[i] = new double[objectiveCount];

      int[] rank = new int[n];
      double[] crowd = new double[n];

      // --- evaluate objectives for the initial population and rank it for the first tournament ---
      ComputeAccuracyAndComplexityObjectives(population, combinedObj, n, accuracyObjectiveIndex, complexityObjectiveIndex);
      ComputeDiversityObjective(population, combinedObj, n, diversityObjectiveIndex);
      FastNonDominatedSort(combinedObj, n, rank);
      ComputeCrowdingDistances(combinedObj, n, rank, weights, crowd);

      int crossoverFailed = 0;

      // --- population variation state ----------------------------------------------------------
      // pendingVariation runs in the background; its result is only published at a generation
      // boundary, so the pool is immutable while Parallel.For runs.
      VariationFeedback = new VariationFeedback();
      LastVariationError = null;
      VariationPool variationPool = VariationPool.Empty;
      System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>>? pendingVariation = null;
      using var variationCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
      VariationCandidate?[] injectedFrom = new VariationCandidate?[n];
      double[] injectedScores = new double[n];

      if (PopulationVariator != null) {
        pendingVariation = StartPopulationVariation(population, rank, 0, variationCts.Token);
      }

      for (int g = 0; g < Generations; g++) {
        if (ct.IsCancellationRequested) break;
        CurrentGeneration = g;

        if (pendingVariation != null && (pendingVariation.IsCompleted || WaitForPopulationVariation)) {
          variationPool = PublishPopulationVariation(pendingVariation, g);
          pendingVariation = null;
        }

        int[] evaluationCounts = new int[n];
        int[] crossoverFailures = new int[n];
        int[] invalidInjections = new int[n];
        Array.Clear(injectedFrom);

        // Snapshot for safe capture inside the parallel closure (arrays are not reallocated below).
        RPN<Symbol>[] parents = population;
        int[] parentRank = rank;
        double[] parentCrowd = crowd;
        VariationPool pool = variationPool;
        var injector = VariationInjector;
        // Only consult the injector if there is something to inject: without a pool the RNG
        // streams (and therefore results) are identical to RunNSGAII.
        bool injectionEnabled = injector != null && pool.Remaining > 0;

        Parallel.For(0, n, new ParallelOptions { MaxDegreeOfParallelism = MaxDegreeOfParallelism }, i => {
          rng.Value = new FastRandom(DeriveDeterministicSeed(DeterministicSeed, g, i));
          bool injectionTried = !injectionEnabled;

          while (true) {
            // Part (b): possibly take this slot's child from the pool. Only tried once per slot;
            // if the candidate is not evaluable, fall back to normal breeding.
            VariationCandidate? source = null;
            if (!injectionTried) {
              injectionTried = true;
              source = injector!(this, pool);
            }

            RPN<Symbol> child;

            if (source != null) {
              child = source.Program.CloneDeep();
            } else {
              int c1Idx = CrowdedTournamentSelect(parentRank, parentCrowd, n);
              int c2Idx = CrowdedTournamentSelect(parentRank, parentCrowd, n);

              RPN<Symbol> c1 = parents[c1Idx];
              RPN<Symbol> c2 = parents[c2Idx];

              child = c1.CloneDeep();

              if (Rng.NextDouble() < CrossoverRate) {
                RPN<Symbol> crossed = Crossover(this, c1, c2);
                if (crossed != null) {
                  child = crossed;
                } else {
                  crossoverFailures[i]++;
                }
              }

              if (Rng.NextDouble() < MutationRate) {
                if (Mutators.Count > 0) {
                  var mutator = Mutators[Rng.Next(0, Mutators.Count)];
                  child = mutator(this, child);
                } else {
                  child = Mutate(this, child);
                }
              }
            }

            if (PerformSimplification) {
              child = Simplification.Simplify(child);
            }

            double f;

            if (Optimizer != null) {
              var optimizedResult = Optimizer(this, child, Task, DataRecord);
              child = optimizedResult.Item1;
              f = optimizedResult.Item2;
              evaluationCounts[i] += OptimizationIterations;
            } else {
              f = Evaluate(this, child, Task, DataRecord);
              evaluationCounts[i]++;
            }

            if (!double.IsNaN(f)) {
              offspring[i] = child;
              injectedFrom[i] = source;
              injectedScores[i] = f;
              break;
            }
            if (source != null) invalidInjections[i]++;
            // Do not recreate the RNG here: retries must keep consuming this slot's stream.
          }
        });

        for (int i = 0; i < n; i++) {
          EvaluationCount += evaluationCounts[i];
          crossoverFailed += crossoverFailures[i];
        }
        if (injectionEnabled) VariationFeedback.RecordInvalid(invalidInjections.Sum());

        // --- (mu + mu) environmental selection -------------------------------------------------
        Array.Copy(population, 0, combinedPop, 0, n);
        Array.Copy(offspring, 0, combinedPop, n, n);

        ComputeAccuracyAndComplexityObjectives(offspring, combinedObj, n, accuracyObjectiveIndex, complexityObjectiveIndex, destinationOffset: n);
        ComputeDiversityObjective(combinedPop, combinedObj, 2 * n, diversityObjectiveIndex);

        int[] combinedRank = new int[2 * n];
        double[] combinedCrowd = new double[2 * n];
        FastNonDominatedSort(combinedObj, 2 * n, combinedRank);
        ComputeCrowdingDistances(combinedObj, 2 * n, combinedRank, weights, combinedCrowd);

        int[] survivorOrder = Enumerable.Range(0, 2 * n).ToArray();
        Array.Sort(survivorOrder, (a, b) => {
          if (combinedRank[a] != combinedRank[b]) return combinedRank[a].CompareTo(combinedRank[b]);
          if (combinedCrowd[a] != combinedCrowd[b]) return combinedCrowd[b].CompareTo(combinedCrowd[a]);
          return a.CompareTo(b);
        });

        RPN<Symbol>[] nextPopulation = new RPN<Symbol>[n];
        for (int i = 0; i < n; i++) {
          int src = survivorOrder[i];
          nextPopulation[i] = combinedPop[src];
          combinedObj[i] = combinedObj[src];
          rank[i] = combinedRank[src];
          crowd[i] = combinedCrowd[src];
        }
        for (int i = n; i < 2 * n; i++) combinedObj[i] = new double[objectiveCount];

        population = nextPopulation;

        // Effect of injected candidates on fitness: compared against their parent's score and
        // checked for survival of the (mu + mu) selection. Feeds the next variation round.
        int injectedCount = 0, survivedCount = 0;
        if (injectionEnabled) {
          (injectedCount, survivedCount) = RecordVariationOutcomes(survivorOrder, n, injectedFrom, injectedScores, offspring, g);
        }

        // Part (a): start the next round on the new population.
        if (PopulationVariator != null && pendingVariation == null && !ct.IsCancellationRequested &&
            (g + 1) % Math.Max(1, PopulationVariationInterval) == 0) {
          pendingVariation = StartPopulationVariation(population, rank, g + 1, variationCts.Token);
        }

        if (LogStatistics) {
          var front0 = Enumerable.Range(0, n).Where(i => rank[i] == 0);
          var best = accuracyObjectiveIndex >= 0
            ? population[front0.OrderBy(i => combinedObj[i][accuracyObjectiveIndex]).First()]
            : population.OrderBy(x => OrderByScore(x, Task.Metric)).First();

          Console.WriteLine(
            $"Gen: {g + 1:d4}, " +
            $"Front0 size: {front0.Count()}/{n}, " +
            $"Best Score ({Task.Score.Name}): {best.Score:f4}, " +
            $"NMSE: {best.NMSE:f4}, " +
            $"MeanSize: {population.Select(x => x.Count).Average():f2}, " +
            $"MedSize: {population.Select(x => x.Count).Median():f2}, " +
            $"Var: pool {pool.Remaining}/{pool.Count}, inj {injectedCount}, surv {survivedCount}" +
            (pendingVariation != null ? ", running" : ""));
        }
      }

      // Stop a still running variation round; its result is no longer needed.
      variationCts.Cancel();
      pendingVariation?.ContinueWith(t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);

      if (LogStatistics) {
        Console.WriteLine();
        Console.WriteLine($"Crossover Failed: {crossoverFailed}");
        var fb = VariationFeedback.Summarize();
        Console.WriteLine($"Population variation: rounds {fb.Rounds}, candidates {fb.Candidates}, injected {fb.Injected}, " +
                          $"invalid {fb.Invalid}, improved over parent {fb.Improved}, survived {fb.Survived}");
      }
    }

    // Starts part (a) on a deep-copied snapshot, so the background call never observes the
    // population while the main loop modifies it.
    private System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>> StartPopulationVariation(RPN<Symbol>[] pop, int[] ranks, int generation, CancellationToken ct) {
      var snapshot = new PopulationSnapshot {
        Generation = generation,
        Population = pop.Select(p => p.CloneDeepWithResults()).ToArray(),
        Ranks = (int[])ranks.Clone(),
        Feedback = VariationFeedback.Summarize()
      };
      var variator = PopulationVariator!;
      return System.Threading.Tasks.Task.Run(() => variator(this, snapshot, ct), ct);
    }

    // Turns the completed result of part (a) into the pool used by the next generations.
    // A new pool replaces the previous one: unused candidates of an older snapshot are dropped.
    // Failures of the variator (network, quota, ...) never stop the GP run.
    private VariationPool PublishPopulationVariation(System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>> pending, int generation) {
      try {
        var candidates = pending.GetAwaiter().GetResult(); // blocks only if WaitForPopulationVariation
        bool minimize = Task.OptimizationDirection == OptimizationDirection.Minimize;

        // Variants of better parents (lower rank, better score) are handed out first.
        var ordered = candidates
          .OrderBy(c => c.ParentRank)
          .ThenBy(c => double.IsNaN(c.ParentScore))
          .ThenBy(c => minimize ? c.ParentScore : -c.ParentScore)
          .ToList();

        VariationFeedback.RecordRound(ordered.Count);
        LastVariationError = null;
        if (LogStatistics) {
          int sourceGeneration = ordered.Count > 0 ? ordered[0].SourceGeneration : -1;
          Console.WriteLine($"Population variation: {ordered.Count} candidates (snapshot gen {sourceGeneration:d4}) published in gen {generation + 1:d4}");
        }
        return new VariationPool(ordered, generation);
      } catch (OperationCanceledException) {
        return VariationPool.Empty;
      } catch (Exception ex) {
        LastVariationError = ex.Message;
        if (LogStatistics) Console.WriteLine($"Population variation failed: {ex.GetType().Name}: {ex.Message}");
        return VariationPool.Empty;
      }
    }

    private (int Injected, int Survived) RecordVariationOutcomes(int[] survivorOrder, int n, VariationCandidate?[] injectedFrom, double[] injectedScores, RPN<Symbol>[] offspring, int generation) {
      // Offspring occupy indices [n, 2n) of the combined pool; survivors are the first n entries.
      var survivors = new HashSet<int>(survivorOrder.Take(n));
      int injected = 0, survived = 0;

      for (int i = 0; i < n; i++) {
        var source = injectedFrom[i];
        if (source == null) continue;

        bool isSurvivor = survivors.Contains(n + i);
        bool improved = !double.IsNaN(source.ParentScore) && Task.Score.IsBetter(injectedScores[i], source.ParentScore);
        VariationFeedback.Record(new VariationOutcome(
          source.Parent, offspring[i].CloneDeep(), source.ParentScore, injectedScores[i],
          improved, isSurvivor, generation - source.SourceGeneration));

        injected++;
        if (isSurvivor) survived++;
      }
      return (injected, survived);
    }
  }
}
