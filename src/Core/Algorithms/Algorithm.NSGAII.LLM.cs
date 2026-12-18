using GPSR.Core.Configuration;
using GPSR.Core.Operators;

namespace GPSR.Core.Algorithms {

  // NSGA-II with population-level variation (e.g. an LLM acting as a mutation operator). Extends the
  // NSGA-II main loop by two parts:
  //   (a) PopulationVariator: started asynchronously at the end of a generation on a snapshot of
  //       the population; its result is published as a VariationPool at a later generation boundary.
  //   (b) VariationInjector: called synchronously per offspring slot at the start of a generation;
  //       returns a pool candidate to use instead of crossover/mutation, or null.
  //
  // Without a published pool, the RNG streams and therefore the results are identical to NSGAII.
  // With one, a run with Seed >= 0 is reproducible if the variator itself is deterministic: the main
  // loop then always waits for a round (WaitsForPopulationVariation), so the generation in which a
  // pool is published does not depend on timing. LlmPopulationVariator passes a seed to the LLM,
  // but whether the answers repeat depends on the provider.
  // See Operators/Variation.cs for the pool, the feedback and the default injector.
  public class NSGAIILLM : NSGAII {

    public override NSGAIILLMAlgorithmConfiguration Configuration => (NSGAIILLMAlgorithmConfiguration)base.Configuration;

    // Run state of the population variation
    public int CurrentGeneration { get; private set; }
    public VariationFeedback VariationFeedback { get; private set; } = new VariationFeedback();
    public string? LastVariationError { get; private set; }

    // pendingVariation runs in the background; its result is only published at a generation
    // boundary.
    private VariationPool pool = VariationPool.Empty;
    private System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>>? pendingVariation;
    private CancellationTokenSource? variationCts;
    private bool injectionEnabled;

    // Per offspring slot; each slot is only written by its own parallel iteration.
    private VariationCandidate?[] injectedFrom = [];
    private double[] injectedScores = [];
    private int[] invalidInjections = [];


    public NSGAIILLM(NSGAIILLMAlgorithmConfiguration configuration) : base(configuration) { }


    protected override void Run(CancellationToken ct) {
      if (Configuration.PopulationVariator == null)
        throw new InvalidOperationException($"{nameof(NSGAIILLM)} needs {nameof(Configuration.PopulationVariator)}; use {nameof(NSGAII)} for runs without population variation.");

      using (variationCts = CancellationTokenSource.CreateLinkedTokenSource(ct)) base.Run(ct);
    }

    protected override void OnRunStarting(int[] rank, CancellationToken ct) {
      VariationFeedback = new VariationFeedback();
      LastVariationError = null;
      pool = VariationPool.Empty;
      injectedFrom = new VariationCandidate?[population.Length];
      injectedScores = new double[population.Length];
      pendingVariation = StartPopulationVariation(population, rank, 0, variationCts!.Token);
    }

    protected override void OnGenerationStarting(int generation) {
      CurrentGeneration = generation;

      if (pendingVariation != null && (pendingVariation.IsCompleted || Configuration.WaitsForPopulationVariation)) {
        pool = PublishPopulationVariation(pendingVariation, generation);
        pendingVariation = null;
      }

      invalidInjections = new int[population.Length];
      Array.Clear(injectedFrom);
      // Part (b): assign pool candidates to offspring slots. This happens before the parallel loop
      // and with a random stream of its own (index n, behind those of the slots 0..n-1), so the
      // assignment does not depend on thread scheduling and the streams of the slots are the same
      // as in NSGAII.
      injectionEnabled = Configuration.VariationInjector != null && pool.Remaining > 0;
      if (injectionEnabled) {
        SeedRng(generation, population.Length);
        for (int i = 0; i < injectedFrom.Length; i++) injectedFrom[i] = Configuration.VariationInjector!(this, pool);
      }
    }

    protected override RPN<Symbol>? ProposeOffspring(int slot) => injectedFrom[slot]?.Program.CloneDeep();

    protected override void OnProposalEvaluated(int slot, double score) {
      if (double.IsNaN(score)) {
        invalidInjections[slot]++;
        injectedFrom[slot] = null;
      } else {
        injectedScores[slot] = score;
      }
    }

    protected override string OnGenerationCompleted(int generation, RPN<Symbol>[] offspring, int[] survivorOrder, int[] rank, CancellationToken ct) {
      // Effect of injected candidates on fitness: compared against their parent's score and
      // checked for survival of the (mu + mu) selection. Feeds the next variation round.
      int injectedCount = 0, survivedCount = 0;
      if (injectionEnabled) {
        VariationFeedback.RecordInvalid(invalidInjections.Sum());
        (injectedCount, survivedCount) = RecordVariationOutcomes(survivorOrder, population.Length, injectedFrom, injectedScores, offspring, generation);
      }

      // Part (a): start the next round on the new population.
      if (pendingVariation == null && !ct.IsCancellationRequested &&
          (generation + 1) % Math.Max(1, Configuration.PopulationVariationInterval) == 0) {
        pendingVariation = StartPopulationVariation(population, rank, generation + 1, variationCts!.Token);
      }

      return $", Var: pool {pool.Remaining}/{pool.Count}, inj {injectedCount}, surv {survivedCount}" +
             (pendingVariation != null ? ", running" : "");
    }

    protected override void OnRunCompleted() {
      // Stop a still running variation round; its result is no longer needed.
      variationCts!.Cancel();
      pendingVariation?.ContinueWith(t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);
      pendingVariation = null;

      if (Configuration.LogStatistics) {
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
      var variator = Configuration.PopulationVariator!;
      return System.Threading.Tasks.Task.Run(() => variator(this, snapshot, ct), ct);
    }

    // Turns the completed result of part (a) into the pool used by the next generations.
    // A new pool replaces the previous one: unused candidates of an older snapshot are dropped.
    // Failures of the variator (network, quota, ...) never stop the GP run.
    private VariationPool PublishPopulationVariation(System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>> pending, int generation) {
      try {
        var candidates = pending.GetAwaiter().GetResult(); // blocks only if WaitsForPopulationVariation
        bool minimize = Task.OptimizationDirection == OptimizationDirection.Minimize;

        // Variants of better parents (lower rank, better score) are handed out first.
        var ordered = candidates
          .OrderBy(c => c.ParentRank)
          .ThenBy(c => double.IsNaN(c.ParentScore))
          .ThenBy(c => minimize ? c.ParentScore : -c.ParentScore)
          .ToList();

        VariationFeedback.RecordRound(ordered.Count);
        LastVariationError = null;
        if (Configuration.LogStatistics) {
          int sourceGeneration = ordered.Count > 0 ? ordered[0].SourceGeneration : -1;
          Console.WriteLine($"Population variation: {ordered.Count} candidates (snapshot gen {sourceGeneration:d4}) published in gen {generation + 1:d4}");
        }
        return new VariationPool(ordered, generation);
      } catch (OperationCanceledException) {
        return VariationPool.Empty;
      } catch (Exception ex) {
        LastVariationError = ex.Message;
        if (Configuration.LogStatistics) Console.WriteLine($"Population variation failed: {ex.GetType().Name}: {ex.Message}");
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
