using GPSR.Core.Algorithms;
using System.Diagnostics.CodeAnalysis;

namespace GPSR.Core.Operators {

  // ===============================================================================================
  // Population-level ("asynchronous") variation, e.g. LLM-driven mutation.
  //
  // The variator consists of two parts that are wired into NSGAIILLMAlgorithmConfiguration as Func<...> properties:
  //
  //   a) PopulationVariator (async, slow):
  //      Started at the end of a generation on a snapshot of the population. It may run for many
  //      generations (network calls) and returns one or more variants per individual. The result
  //      is NOT written into the population; NSGAIILLM publishes it as a VariationPool once the
  //      call has completed (always at a generation boundary, never during the parallel loop).
  //
  //   b) VariationInjector (sync, fast):
  //      Called per offspring slot before the parallel part of a generation. It decides whether this slot is
  //      filled from the pool instead of by crossover/mutation. The default implementation
  //      (Variation.InjectFromPool) does so for a configurable fraction of slots
  //      (VariationInjectionRate).
  //
  // Injected candidates are re-evaluated (and constant-optimized) like any other offspring and
  // then have to survive NSGA-II's (mu + mu) environmental selection against the current
  // population. Stale or bad candidates therefore cannot displace better current individuals;
  // their effect on fitness is tracked in VariationFeedback and fed back into the next round.
  // ===============================================================================================

  // A single proposal of the population variator.
  public sealed class VariationCandidate {
    // The proposed program. Must be a fresh RPN (no cached delegate, no stale scores);
    // it is cloned before injection, so the pool entry itself is never modified.
    public required RPN<Symbol> Program { get; init; }

    // The individual the proposal was derived from (as contained in the snapshot), or null
    // if the candidate was created from scratch (e.g. from a seed sub-formula only).
    public RPN<Symbol>? Parent { get; init; }

    // Accuracy score of the parent at snapshot time (Task.Score), NaN if unknown.
    public double ParentScore { get; init; } = double.NaN;

    // Pareto rank of the parent at snapshot time (0 = first front), int.MaxValue if unknown.
    public int ParentRank { get; init; } = int.MaxValue;

    // Generation index the snapshot belongs to (see PopulationSnapshot.Generation).
    public int SourceGeneration { get; init; }

    // Free-form tag for logging / analysis, e.g. "llm".
    public string Origin { get; init; } = "";
  }

  // Immutable view of the population handed to the population variator. All programs are deep
  // copies, so the variator can read them on a background thread while the main loop continues.
  public sealed class PopulationSnapshot {
    // The generation index whose offspring loop is the first one that could consume the result,
    // i.e. the snapshot taken after generation g carries Generation = g + 1.
    public required int Generation { get; init; }
    public required RPN<Symbol>[] Population { get; init; }
    // Pareto rank per individual (0 = first front); same order as Population.
    public required int[] Ranks { get; init; }
    // Outcome of previously injected candidates (cumulative + most recent examples).
    public required VariationFeedbackSummary Feedback { get; init; }
  }

  // The published result of one population-variation round. Thread-safe consumption: each
  // candidate is handed out at most once (lock-free cursor), so parallel slots never inject the
  // same candidate twice.
  public sealed class VariationPool {
    private readonly VariationCandidate[] candidates;
    private int cursor = -1;

    public static VariationPool Empty { get; } = new VariationPool(Array.Empty<VariationCandidate>(), -1);

    // Generation in which the pool was published (made available to the main loop).
    public int PublishedGeneration { get; }
    public int Count => candidates.Length;
    public int Remaining => Math.Max(0, candidates.Length - (Volatile.Read(ref cursor) + 1));

    public VariationPool(IEnumerable<VariationCandidate> candidates, int publishedGeneration) {
      this.candidates = candidates.ToArray();
      PublishedGeneration = publishedGeneration;
    }

    public bool TryTake([NotNullWhen(true)] out VariationCandidate? candidate) {
      int i = Interlocked.Increment(ref cursor);
      if (i < candidates.Length) {
        candidate = candidates[i];
        return true;
      }
      candidate = null;
      return false;
    }
  }

  // Outcome of one injected candidate after evaluation and environmental selection.
  public sealed record VariationOutcome(RPN<Symbol>? Parent, RPN<Symbol> Child, double ParentScore, double ChildScore,
                                        bool Improved, bool Survived, int Age);

  public sealed record VariationFeedbackSummary(
    int Rounds, int Candidates, int Injected, int Invalid, int Improved, int Survived,
    IReadOnlyList<VariationOutcome> RecentSuccesses, IReadOnlyList<VariationOutcome> RecentFailures) {

    public static VariationFeedbackSummary Empty { get; } = new(0, 0, 0, 0, 0, 0, [], []);

    public double SurvivalRate => Injected > 0 ? (double)Survived / Injected : double.NaN;
    public double ImprovementRate => Injected > 0 ? (double)Improved / Injected : double.NaN;
  }

  // Accumulates the effect of injected candidates on fitness. Only written by the main loop
  // thread between generations; readers get immutable summaries.
  public sealed class VariationFeedback {
    private readonly int maxExamples;
    private readonly Queue<VariationOutcome> successes = new();
    private readonly Queue<VariationOutcome> failures = new();

    public int Rounds { get; private set; }
    public int Candidates { get; private set; }
    public int Injected { get; private set; }
    public int Invalid { get; private set; }     // injected but not evaluable (NaN)
    public int Improved { get; private set; }    // child score better than parent score
    public int Survived { get; private set; }    // child survived environmental selection

    public VariationFeedback(int maxExamples = 5) { this.maxExamples = maxExamples; }

    public void RecordRound(int candidateCount) { Rounds++; Candidates += candidateCount; }
    public void RecordInvalid(int count) { Injected += count; Invalid += count; }

    public void Record(VariationOutcome outcome) {
      Injected++;
      if (outcome.Improved) Improved++;
      if (outcome.Survived) Survived++;

      // "Success" = survived selection; these are the most useful examples for the next prompt.
      var queue = outcome.Survived ? successes : failures;
      queue.Enqueue(outcome);
      if (queue.Count > maxExamples) queue.Dequeue();
    }

    public VariationFeedbackSummary Summarize() =>
      new(Rounds, Candidates, Injected, Invalid, Improved, Survived, successes.ToArray(), failures.ToArray());
  }

  public static class Variation {

    // Default part (b): fill roughly VariationInjectionRate of all offspring slots from the pool.
    // Called sequentially for all slots; random decisions must be drawn from alg.Rng.
    public static VariationCandidate? InjectFromPool(NSGAIILLM alg, VariationPool pool) {
      if (pool.Remaining == 0) return null;
      if (alg.Rng.NextDouble() >= alg.Configuration.VariationInjectionRate) return null;

      while (pool.TryTake(out var candidate)) {
        // Staleness guard: the snapshot the candidate was derived from may be many generations
        // old (the variator is slow, the main loop is fast). Drop candidates that are too old.
        int age = alg.CurrentGeneration - candidate.SourceGeneration;
        if (alg.Configuration.VariationMaxAge >= 0 && age > alg.Configuration.VariationMaxAge) continue;
        return candidate;
      }
      return null;
    }
  }
}
