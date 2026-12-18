using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Operators;
using Microsoft.Extensions.AI;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace GPSR.Llm {

  public sealed class LlmVariatorOptions {
    // --- request shaping ---
    public int BatchSize { get; set; } = 50;               // individuals mutated per request
    public int MaxConcurrentRequests { get; set; } = 1;    // keep low for free tiers / rate limits
    public int MaxRequests { get; set; } = 100;            // request budget per variator instance (cost guard)
    public int ContextSize { get; set; } = 20;             // best individuals shown as context in every request
    public int MaxOutputTokens { get; set; } = 8192;
    public float? Temperature { get; set; }
    // With Seed >= 0 of the algorithm, send a seed derived from it, the generation and the batch with
    // every request. Providers that support it (OpenAI-compatible "seed") then try to answer the same
    // way again, ideally together with Temperature = 0; this is best effort, not a guarantee.
    public bool SendSeed { get; set; } = true;
    public bool DeduplicateTargets { get; set; } = true;   // identical programs are mutated only once

    // --- prior knowledge ---
    public string? DomainKnowledge { get; set; }                         // free text, e.g. physical background
    public IReadOnlyList<string> SeedSubformulas { get; set; } = [];     // postfix sub-formulas to build upon

    // --- diversity control ---
    public bool AvoidOverrepresented { get; set; } = true;               // instruct the LLM
    public bool EnforceRepresentationLimits { get; set; } = false;       // additionally reject locally
    public double OverrepresentationFactor { get; set; } = 2.0;
    public double PatternPrevalenceThreshold { get; set; } = 0.3;
    public int MaxPatternSize { get; set; } = 7;

    // --- fitness feedback from previous rounds (VariationFeedback) ---
    public bool IncludeFeedback { get; set; } = true;

    public Action<string>? Log { get; set; }
  }

  public sealed record LlmVariationReport(
    int SnapshotGeneration, int Targets, int Requests, int FailedRequests,
    int Proposed, int Accepted, int Invalid, int Unchanged, int RejectedByRepresentation,
    IReadOnlyList<string> Errors);

  // Part (a) of the population variator, backed by an LLM:
  //   alg.PopulationVariator = new LlmPopulationVariator(chatClient, options).VariateAsync;
  //
  // Sends the population snapshot (in batches) to the LLM, asks for one mutation per individual
  // and returns the locally validated proposals as VariationCandidates. Part (b) is the generic
  // Variation.InjectFromPool of GPSR.Core.
  public sealed class LlmPopulationVariator {
    private readonly IChatClient llm;
    private int requestsSent;
    private readonly object budgetLock = new();

    // Stable per (run seed, generation, batch); the same inputs always give the same request seed.
    private static long RequestSeed(long seed, int generation, int batch) =>
      unchecked((seed * 1_000_003L + generation) * 1_000_003L + batch) & long.MaxValue;

    public LlmVariatorOptions Options { get; }
    public LlmVariationReport? LastReport { get; private set; }
    public int RequestsSent => Volatile.Read(ref requestsSent);

    public LlmPopulationVariator(IChatClient llm, LlmVariatorOptions? options = null) {
      this.llm = llm;
      Options = options ?? new LlmVariatorOptions();
    }

    // Signature matches Algorithm.PopulationVariator.
    public async System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>> VariateAsync(Algorithm alg, PopulationSnapshot snapshot, CancellationToken ct) {
      var grammar = RpnGrammar.FromAlgorithm(alg);
      var population = snapshot.Population;
      var texts = population.Select(p => grammar.Serialize(p)).ToArray();
      var profile = new PopulationProfile(population, grammar, Options.OverrepresentationFactor,
                                          Options.PatternPrevalenceThreshold, Options.MaxPatternSize);
      var seeds = ParseSeeds(grammar, profile);

      // Targets: every individual (or every distinct program), better ones first so that a
      // request budget running out hits the least promising individuals.
      var order = Enumerable.Range(0, population.Length)
        .OrderBy(i => snapshot.Ranks[i]).ThenBy(i => SortableScore(alg, population[i].Score)).ToList();
      var targets = Options.DeduplicateTargets
        ? order.GroupBy(i => texts[i], StringComparer.Ordinal).Select(g => g.First()).ToList()
        : order;

      string systemPrompt = BuildSystemPrompt(alg, grammar);
      string sharedContext = BuildSharedContext(alg, snapshot, texts, order, profile, seeds, grammar);

      var batches = targets.Chunk(Math.Max(1, Options.BatchSize)).ToList();
      using var gate = new SemaphoreSlim(Math.Max(1, Options.MaxConcurrentRequests));
      var counters = new Counters();

      // Reserve the request budget up front and in batch order, so which batches are sent does not
      // depend on which request happens to start first.
      int allowed;
      lock (budgetLock) {
        allowed = Math.Clamp(Options.MaxRequests - requestsSent, 0, batches.Count);
        requestsSent += allowed;
      }
      long? baseSeed = Options.SendSeed && alg.Configuration.Seed >= 0 ? alg.EffectiveSeed : null;

      var tasks = batches.Select(async (batch, b) => {
        if (b >= allowed) {
          counters.AddError("request budget exhausted");
          return new List<VariationCandidate>();
        }
        await gate.WaitAsync(ct).ConfigureAwait(false);
        try {
          Interlocked.Increment(ref counters.Requests);
          var userPrompt = sharedContext + BuildTargetSection(snapshot, texts, batch);
          var response = await llm.GetResponseAsync(
            [new ChatMessage(ChatRole.System, systemPrompt), new ChatMessage(ChatRole.User, userPrompt)],
            new ChatOptions {
              MaxOutputTokens = Options.MaxOutputTokens, Temperature = Options.Temperature,
              Seed = baseSeed is long s ? RequestSeed(s, snapshot.Generation, b) : null
            }, ct).ConfigureAwait(false);
          return ParseBatch(CompletedText(response), batch, snapshot, texts, grammar, profile, counters);
        } catch (Exception ex) when (ex is not OperationCanceledException) {
          // One failing batch (HTTP error, truncated output, ...) must not discard the others.
          Interlocked.Increment(ref counters.FailedRequests);
          counters.AddError($"{ex.GetType().Name}: {ex.Message}");
          return new List<VariationCandidate>();
        } finally {
          gate.Release();
        }
      }).ToList();

      var results = await System.Threading.Tasks.Task.WhenAll(tasks).ConfigureAwait(false);
      var candidates = results.SelectMany(r => r).ToList();

      LastReport = new LlmVariationReport(snapshot.Generation, targets.Count, counters.Requests, counters.FailedRequests,
        counters.Proposed, candidates.Count, counters.Invalid, counters.Unchanged, counters.Rejected, counters.Errors.ToList());
      Options.Log?.Invoke(
        $"LLM variation (snapshot gen {snapshot.Generation}): {targets.Count} targets, {counters.Requests} requests " +
        $"({counters.FailedRequests} failed), {counters.Proposed} proposed, {candidates.Count} accepted, " +
        $"{counters.Invalid} invalid, {counters.Unchanged} unchanged, {counters.Rejected} rejected (representation)" +
        (counters.Errors.IsEmpty ? "" : $"; first error: {counters.Errors.First()}"));

      // Surface total failure to the algorithm (it logs LastVariationError and keeps running).
      if (counters.Requests > 0 && counters.FailedRequests == counters.Requests)
        throw new InvalidOperationException($"All LLM requests failed: {counters.Errors.FirstOrDefault()}");
      return candidates;
    }

    // --- prompts ---------------------------------------------------------------------------------

    private string BuildSystemPrompt(Algorithm alg, RpnGrammar grammar) {
      var task = alg.Task;
      var objectives = new List<string>();
      foreach (var target in task.OptimizationTargets) {
        if (target == task.TargetVariable)
          objectives.Add($"accuracy: {task.Score.Name} of the prediction of '{task.TargetVariable}' ({(task.OptimizationDirection == OptimizationDirection.Minimize ? "lower" : "higher")} is better)");
        else if (target == OptimizationTarget.Complexity)
          objectives.Add("complexity: number of tokens (lower is better)");
        else if (target == OptimizationTarget.Diversity)
          objectives.Add("diversity: phenotypic distance to the other individuals (higher is better)");
        else
          objectives.Add($"accuracy: {task.Score.Name} of the prediction of '{target}' by the same formula ({(task.OptimizationDirection == OptimizationDirection.Minimize ? "lower" : "higher")} is better)");
      }

      var sb = new StringBuilder();
      sb.AppendLine("You are a mutation operator inside a multi-objective genetic programming system for symbolic regression (NSGA-II).");
      sb.AppendLine($"Objectives: {string.Join("; ", objectives)}.");
      sb.AppendLine();
      sb.Append(grammar.Describe());
      sb.AppendLine();
      sb.AppendLine("Task: for EVERY target individual propose exactly one mutated variant.");
      sb.AppendLine("- Make a meaningful structural change (replace, insert, remove or wrap a sub-formula); do not just reformat.");
      sb.AppendLine("- Use the population context: reuse building blocks of good individuals, but do not copy existing individuals.");
      sb.AppendLine("- Constants and variable coefficients are re-fitted numerically afterwards: focus on structure, simple constants (e.g. 1, 2, 0.5) are fine.");
      if (Options.AvoidOverrepresented)
        sb.AppendLine("- Do NOT add operators, variables or sub-formulas listed as over-represented; prefer under-represented ones.");
      if (Options.SeedSubformulas.Count > 0)
        sb.AppendLine("- Prefer grafting the provided seed sub-formulas into the individuals (replace a subtree with a seed, or combine a seed with an existing subtree).");
      sb.AppendLine();
      sb.AppendLine("Answer with ONLY one JSON object, no Markdown and no explanations:");
      sb.AppendLine("{\"mutations\":[{\"id\":<target id>,\"rpn\":\"<space separated tokens>\"}, ...]}");
      return sb.ToString();
    }

    private string BuildSharedContext(Algorithm alg, PopulationSnapshot snapshot, string[] texts, List<int> order,
                                      PopulationProfile profile, IReadOnlyList<(string Text, double Prevalence)> seeds, RpnGrammar grammar) {
      var sb = new StringBuilder();
      var population = snapshot.Population;

      if (!string.IsNullOrWhiteSpace(Options.DomainKnowledge)) {
        sb.AppendLine("Domain knowledge:");
        sb.AppendLine(Options.DomainKnowledge.Trim());
        sb.AppendLine();
      }

      if (seeds.Count > 0) {
        sb.AppendLine("Seed sub-formulas to build upon:");
        foreach (var (text, prevalence) in seeds) {
          bool common = Options.AvoidOverrepresented && prevalence >= Options.PatternPrevalenceThreshold;
          sb.AppendLine(common
            ? $"  {text}   (already in {prevalence:P0} of the population: do NOT insert again)"
            : $"  {text}");
        }
        sb.AppendLine();
      }

      sb.AppendLine($"Population: {population.Length} individuals, {snapshot.Ranks.Count(r => r == 0)} on the Pareto front (rank 0).");
      sb.AppendLine("Operator usage: " + string.Join(", ", profile.OperatorShare.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key} {kv.Value:P0}")));
      if (grammar.Variables.Count > 1)
        sb.AppendLine("Variable usage: " + string.Join(", ", profile.VariableShare.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key} {kv.Value:P0}")));
      if (Options.AvoidOverrepresented) {
        if (profile.OverrepresentedOperators.Count > 0) sb.AppendLine("Over-represented operators: " + string.Join(", ", profile.OverrepresentedOperators));
        if (profile.UnderrepresentedOperators.Count > 0) sb.AppendLine("Under-represented operators: " + string.Join(", ", profile.UnderrepresentedOperators));
        if (profile.OverrepresentedVariables.Count > 0) sb.AppendLine("Over-represented variables: " + string.Join(", ", profile.OverrepresentedVariables));
        if (profile.OverrepresentedPatterns.Count > 0) {
          sb.AppendLine("Over-represented sub-formulas (C = any constant; share of individuals containing it):");
          foreach (var pattern in profile.OverrepresentedPatterns) sb.AppendLine($"  {pattern}   {profile.PatternPrevalence[pattern]:P0}");
        }
      }
      sb.AppendLine();

      if (Options.IncludeFeedback && snapshot.Feedback.Injected > 0) {
        var fb = snapshot.Feedback;
        sb.AppendLine($"Feedback on your earlier proposals: {fb.Injected} evaluated, {fb.Improved} beat their parent's accuracy ({fb.ImprovementRate:P0}), " +
                      $"{fb.Survived} survived selection ({fb.SurvivalRate:P0}), {fb.Invalid} were numerically invalid.");
        AppendExamples(sb, "Proposals that survived:", fb.RecentSuccesses, grammar);
        AppendExamples(sb, "Proposals that were discarded:", fb.RecentFailures, grammar);
        sb.AppendLine();
      }

      int contextSize = Math.Min(Options.ContextSize, population.Length);
      if (contextSize > 0) {
        sb.AppendLine($"Best {contextSize} individuals (context):");
        foreach (var i in order.DistinctBy(i => texts[i]).Take(contextSize)) sb.AppendLine(Describe(snapshot, texts, i));
        sb.AppendLine();
      }
      return sb.ToString();
    }

    private static void AppendExamples(StringBuilder sb, string title, IReadOnlyList<VariationOutcome> outcomes, RpnGrammar grammar) {
      if (outcomes.Count == 0) return;
      sb.AppendLine(title);
      foreach (var o in outcomes) {
        string parent = o.Parent != null ? grammar.Serialize(o.Parent) : "(none)";
        sb.AppendLine($"  {parent}  ->  {grammar.Serialize(o.Child)}   accuracy {Num(o.ParentScore)} -> {Num(o.ChildScore)}");
      }
    }

    private static string BuildTargetSection(PopulationSnapshot snapshot, string[] texts, IEnumerable<int> batch) {
      var sb = new StringBuilder("Target individuals (mutate each one):\n");
      foreach (var i in batch) sb.AppendLine(Describe(snapshot, texts, i));
      return sb.ToString();
    }

    private static string Describe(PopulationSnapshot snapshot, string[] texts, int i) =>
      $"  id {i}: rank {snapshot.Ranks[i]}, accuracy {Num(snapshot.Population[i].Score)}, size {snapshot.Population[i].Count}, rpn: {texts[i]}";

    // --- response handling -----------------------------------------------------------------------

    internal static List<VariationCandidate> ParseResponse(string answer, IReadOnlyCollection<int> batch, PopulationSnapshot snapshot,
                                                          string[] texts, RpnGrammar grammar, PopulationProfile? profile, Counters counters) {
      var result = new List<VariationCandidate>();
      var open = new HashSet<int>(batch);

      using var json = JsonDocument.Parse(ExtractJson(answer));
      if (json.RootElement.ValueKind != JsonValueKind.Object ||
          !json.RootElement.TryGetProperty("mutations", out var mutations) || mutations.ValueKind != JsonValueKind.Array)
        throw new InvalidDataException("Response lacks the 'mutations' array.");

      foreach (var m in mutations.EnumerateArray()) {
        if (m.ValueKind != JsonValueKind.Object ||
            !m.TryGetProperty("id", out var idElement) || !TryGetId(idElement, out int id) ||
            !m.TryGetProperty("rpn", out var rpnElement) || rpnElement.ValueKind != JsonValueKind.String) {
          Interlocked.Increment(ref counters.Invalid);
          continue;
        }
        if (!open.Remove(id)) { Interlocked.Increment(ref counters.Invalid); continue; } // unknown or duplicate id
        Interlocked.Increment(ref counters.Proposed);

        if (!grammar.TryParse(rpnElement.GetString()!, out var symbols, out _)) {
          Interlocked.Increment(ref counters.Invalid);
          continue;
        }
        var parent = snapshot.Population[id];
        if (grammar.Serialize(symbols) == texts[id]) { Interlocked.Increment(ref counters.Unchanged); continue; }
        if (profile != null && profile.IncreasesOverrepresentation(parent, symbols, out _)) {
          Interlocked.Increment(ref counters.Rejected);
          continue;
        }

        result.Add(new VariationCandidate {
          Program = grammar.CreateProgram(symbols),
          Parent = parent,
          ParentScore = parent.Score,
          ParentRank = snapshot.Ranks[id],
          SourceGeneration = snapshot.Generation,
          Origin = "llm"
        });
      }
      return result;
    }

    private List<VariationCandidate> ParseBatch(string answer, int[] batch, PopulationSnapshot snapshot, string[] texts,
                                                   RpnGrammar grammar, PopulationProfile profile, Counters counters) =>
      ParseResponse(answer, batch, snapshot, texts, grammar, Options.EnforceRepresentationLimits ? profile : null, counters);

    private static bool TryGetId(JsonElement e, out int id) {
      id = -1;
      return e.ValueKind switch {
        JsonValueKind.Number => e.TryGetInt32(out id),
        JsonValueKind.String => int.TryParse(e.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out id),
        _ => false
      };
    }

    // Tolerates Markdown fences and text around the JSON object (common with free models).
    internal static string ExtractJson(string answer) {
      int start = answer.IndexOf('{');
      int end = answer.LastIndexOf('}');
      if (start < 0 || end <= start) throw new InvalidDataException("Response contains no JSON object.");
      return answer[start..(end + 1)];
    }

    private static string CompletedText(ChatResponse response) {
      if (response.FinishReason == ChatFinishReason.Length)
        throw new InvalidDataException("LLM output truncated (token limit); reduce BatchSize or raise MaxOutputTokens.");
      if (response.FinishReason == ChatFinishReason.ContentFilter)
        throw new InvalidDataException("LLM response blocked by content filter.");
      if (string.IsNullOrWhiteSpace(response.Text))
        throw new InvalidDataException("LLM returned no text.");
      return response.Text;
    }

    private IReadOnlyList<(string Text, double Prevalence)> ParseSeeds(RpnGrammar grammar, PopulationProfile profile) {
      var seeds = new List<(string, double)>();
      foreach (var seed in Options.SeedSubformulas) {
        if (!grammar.TryParse(seed, out var symbols, out var error))
          throw new ArgumentException($"Seed sub-formula '{seed}' does not match the grammar: {error}");
        seeds.Add((grammar.Serialize(symbols), profile.PrevalenceOf(symbols)));
      }
      return seeds;
    }

    private static double SortableScore(Algorithm alg, double score) =>
      double.IsNaN(score) ? double.PositiveInfinity
        : alg.Task.OptimizationDirection == OptimizationDirection.Minimize ? score : -score;

    private static string Num(double v) => double.IsNaN(v) ? "n/a" : v.ToString("G4", CultureInfo.InvariantCulture);

    internal sealed class Counters {
      public int Requests, FailedRequests, Proposed, Invalid, Unchanged, Rejected;
      public System.Collections.Concurrent.ConcurrentQueue<string> Errors { get; } = new();
      public void AddError(string message) { if (Errors.Count < 20) Errors.Enqueue(message); }
    }
  }
}
