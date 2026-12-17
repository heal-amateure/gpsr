using GPSR.Core;
using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Llm;
using GPSR.Utils;
using Microsoft.Extensions.AI;
using System.Text.RegularExpressions;
using ModelingTask = GPSR.Core.Task;

namespace GPSR.Tests.Llm {

  // Offline tests: a fake IChatClient replaces the network, no API key or costs involved.
  public class LlmPopulationVariatorTests {

    private static RpnGrammar Grammar(bool allowConstants = true, int maxSymbols = 15, int maxDepth = 6) =>
      new RpnGrammar([Functions.Addition, Functions.Subtraction, Functions.Multiplication, Functions.Sine, Functions.Pi],
        new Dictionary<string, int> { ["r"] = 0, ["R"] = 1 }, allowConstants, maxSymbols, maxDepth, evaluationCapacity: 10);

    private static List<Symbol> Parse(RpnGrammar g, string text) {
      Assert.True(g.TryParse(text, out var symbols, out var error), error);
      return symbols;
    }

    // --- grammar ---------------------------------------------------------------------------------

    [Fact]
    public void Grammar_RoundTrip_PreservesProgram() {
      var g = Grammar();
      var symbols = Parse(g, "2.5*r R + sin 3 * r -");
      Assert.Equal("2.5*r R + sin 3 * r -", g.Serialize(symbols));
      Assert.Equal(2.5, symbols[0].Var.Coefficient);
      Assert.Equal(1, symbols[1].Var.Index);
      Assert.Equal(SymbolType.Constant, symbols[4].Type);

      var program = g.CreateProgram(symbols);
      Assert.Equal(10, program.EstimatedResults.Count);
      Assert.Null(program.CompiledDelegate);
      Assert.True(double.IsNaN(program.Score));
    }

    [Fact]
    public void Grammar_AcceptsCoefficientInSymbolToStringOrder() {
      var g = Grammar();
      Assert.Equal("1.5*r", g.Serialize(Parse(g, "r*1.5")));
    }

    [Theory]
    [InlineData("")]
    [InlineData("r R")]                 // final stack size 2
    [InlineData("r +")]                 // missing operand
    [InlineData("r R /")]               // operator not selected
    [InlineData("x")]                   // unknown variable
    [InlineData("3,5")]                 // culture-specific number
    [InlineData("NaN")]
    [InlineData("1e7")]                 // out of range
    [InlineData("r sin sin sin sin sin sin")] // depth 7 > 6
    [InlineData("r r + r + r + r + r + r + r + r +")] // 17 symbols > 15
    public void Grammar_RejectsInvalidPrograms(string text) {
      Assert.False(Grammar().TryParse(text, out _, out _));
    }

    [Fact]
    public void Grammar_RejectsConstantsIfNotSelected() {
      Assert.False(Grammar(allowConstants: false).TryParse("r 2 *", out _, out var error));
      Assert.Contains("constants", error);
    }

    [Fact]
    public void Patterns_NormalizeConstantsAndCoefficients() {
      var g = Grammar();
      var patterns = RpnGrammar.Patterns(Parse(g, "2*r 3.7 * R +"), maxSize: 7);
      Assert.Contains("r C *", patterns);
      Assert.Contains("r C * R +", patterns);
    }

    // --- representation profile -------------------------------------------------------------------

    [Fact]
    public void Profile_DetectsAndEnforcesOverrepresentation() {
      var g = Grammar();
      var population = new[] { "r r *", "r r * R +", "r r * sin", "R r r * *", "r R +" }
        .Select(t => g.CreateProgram(Parse(g, t))).ToList();
      var profile = new PopulationProfile(population, g, factor: 2.0, patternThreshold: 0.5);

      Assert.Contains("*", profile.OverrepresentedOperators);
      Assert.Contains("-", profile.UnderrepresentedOperators);
      Assert.Equal("r r *", profile.OverrepresentedPatterns[0]);
      Assert.Equal(0.8, profile.PrevalenceOf(Parse(g, "r r *")), 3);

      var parent = Parse(g, "r R +");
      Assert.True(profile.IncreasesOverrepresentation(parent, Parse(g, "r r * R +"), out var reason));
      Assert.Contains("*", reason);
      Assert.False(profile.IncreasesOverrepresentation(parent, Parse(g, "r R -"), out _));
    }

    // --- response parsing --------------------------------------------------------------------------

    [Fact]
    public void ParseResponse_ValidatesEveryProposal() {
      var g = Grammar();
      var population = new[] { "r R +", "r sin", "R" }.Select(t => g.CreateProgram(Parse(g, t))).ToArray();
      population[0].Score = 0.5;
      var snapshot = new PopulationSnapshot { Generation = 7, Population = population, Ranks = [0, 1, 2], Feedback = VariationFeedbackSummary.Empty };
      var texts = population.Select(p => g.Serialize(p)).ToArray();
      var counters = new LlmPopulationVariator.Counters();

      const string answer = """
        ```json
        {"mutations":[
          {"id":0,"rpn":"r R -"},
          {"id":0,"rpn":"r R *"},
          {"id":"1","rpn":"r sin"},
          {"id":2,"rpn":"R /"},
          {"id":9,"rpn":"r"}
        ]}
        ```
        """;
      var result = LlmPopulationVariator.ParseResponse(answer, [0, 1, 2], snapshot, texts, g, null, counters);

      var candidate = Assert.Single(result);
      Assert.Equal("r R -", g.Serialize(candidate.Program));
      Assert.Same(population[0], candidate.Parent);
      Assert.Equal(0.5, candidate.ParentScore);
      Assert.Equal(0, candidate.ParentRank);
      Assert.Equal(7, candidate.SourceGeneration);
      Assert.Equal(1, counters.Unchanged);   // id 1
      Assert.Equal(3, counters.Invalid);     // duplicate id 0, bad grammar id 2, unknown id 9
    }

    [Fact]
    public void ParseResponse_RejectsNonJson() {
      var g = Grammar();
      var snapshot = new PopulationSnapshot { Generation = 0, Population = [g.CreateProgram(Parse(g, "r"))], Ranks = [0], Feedback = VariationFeedbackSummary.Empty };
      Assert.Throws<InvalidDataException>(() =>
        LlmPopulationVariator.ParseResponse("sorry", [0], snapshot, ["r"], g, null, new LlmPopulationVariator.Counters()));
    }

    // --- end-to-end with the NSGA-II loop -----------------------------------------------------------

    [Fact]
    public void NSGAII_InjectsLlmCandidatesAndRecordsFeedback() {
      var fake = new FakeChatClient(MutateEveryTarget);
      var variator = new LlmPopulationVariator(fake, new LlmVariatorOptions {
        BatchSize = 10,
        SeedSubformulas = ["r r *"],
        DomainKnowledge = "V is the volume of a torus."
      });

      var alg = CreateAlgorithm(generations: 6);
      alg.PopulationVariator = variator.VariateAsync;
      alg.VariationInjectionRate = 0.3;
      alg.WaitForPopulationVariation = true; // every generation consumes a fresh round
      Fit(alg);

      Assert.Null(alg.LastVariationError);
      var feedback = alg.VariationFeedback.Summarize();
      Assert.True(feedback.Rounds >= 6, $"rounds {feedback.Rounds}");
      Assert.True(feedback.Injected > 0);
      Assert.True(feedback.Survived <= feedback.Injected);
      Assert.NotEmpty(feedback.RecentSuccesses.Concat(feedback.RecentFailures));

      // all individuals are sent (deduplicated), in batches of 10, plus seeds and population statistics
      Assert.True(fake.Prompts.Count >= 6);
      Assert.Contains(fake.Prompts, p => p.Contains("Seed sub-formulas") && p.Contains("r r *"));
      Assert.Contains(fake.Prompts, p => p.Contains("Operator usage:"));
      Assert.Contains(fake.Prompts, p => p.Contains("Feedback on your earlier proposals"));
      Assert.NotNull(variator.LastReport);
      Assert.True(variator.LastReport!.Accepted > 0);
    }

    [Fact]
    public void NSGAII_SurvivesFailingLlm() {
      var alg = CreateAlgorithm(generations: 3);
      alg.PopulationVariator = new LlmPopulationVariator(new FakeChatClient(_ => throw new HttpRequestException("offline"))).VariateAsync;
      alg.WaitForPopulationVariation = true;
      Fit(alg);

      Assert.Contains("All LLM requests failed", alg.LastVariationError);
      Assert.Equal(0, alg.VariationFeedback.Injected);
    }

    [Fact]
    public void NSGAII_EmptyPoolKeepsRunDeterministic() {
      var reference = CreateAlgorithm(generations: 4);
      Fit(reference);

      var withEmptyVariator = CreateAlgorithm(generations: 4);
      withEmptyVariator.PopulationVariator = (_, _, _) => System.Threading.Tasks.Task.FromResult<IReadOnlyList<VariationCandidate>>([]);
      withEmptyVariator.WaitForPopulationVariation = true;
      Fit(withEmptyVariator);

      Assert.Equal(reference.BestProgramRPN, withEmptyVariator.BestProgramRPN);
      Assert.Equal(reference.EvaluationCount, withEmptyVariator.EvaluationCount);
    }

    // --- helpers -----------------------------------------------------------------------------------

    // Fake LLM: answers every "id N: ... rpn: X" target line with "X r +" (or "r r *" if too long).
    private static string MutateEveryTarget(string prompt) {
      var section = prompt[prompt.IndexOf("Target individuals", StringComparison.Ordinal)..];
      var mutations = Regex.Matches(section, @"id (\d+):.*rpn: (.+)")
        .Select(m => {
          var rpn = m.Groups[2].Value.Trim();
          var mutated = RpnGrammar.Tokenize(rpn).Length + 2 <= 15 ? rpn + " r +" : "r r *";
          return $"{{\"id\":{m.Groups[1].Value},\"rpn\":\"{mutated}\"}}";
        });
      return "{\"mutations\":[" + string.Join(",", mutations) + "]}";
    }

    private static Algorithm CreateAlgorithm(int generations) {
      var alg = new Algorithm(new FastRandom(1), generations: generations, populationSize: 30,
        symbolCount: 15, nestingDepth: 6, crossoverRate: 0.9, mutationRate: 0.25, elites: 1) {
        SelectedNonterminals = [Functions.Addition, Functions.Subtraction, Functions.Multiplication, Functions.Sine, Functions.Pi],
        Breed = Creation.BreedConstrained,
        Crossover = Crossing.Cross,
        Mutators = [Mutation.MutateReplaceSubtree, Mutation.MutateTerminateSubtree],
        Evaluate = Evaluation.EvaluateProgram,
        UseParallelization = true,
        UseDeterministicParallelization = true,
        DeterministicSeed = 1,
        OptimizationIterations = 3
      };
      return alg;
    }

    private static void Fit(Algorithm alg) {
      var rng = new FastRandom(7);
      var r = new Series<double> { Name = "r" };
      var R = new Series<double> { Name = "R" };
      var V = new Series<double> { Name = "V" };
      for (int i = 0; i < 100; i++) {
        double ri = 0.5 + rng.NextDouble(), Ri = 2 + rng.NextDouble();
        r.Values.Add(ri);
        R.Values.Add(Ri);
        V.Values.Add(2 * Math.PI * Math.PI * Ri * ri * ri);
      }
      var ds = new DataSet { Series = new Dictionary<string, ISeries> { ["r"] = r, ["R"] = R, ["V"] = V } };

      var task = new ModelingTask("test", ["r", "R"], new HashSet<string> { "V", OptimizationTarget.Complexity }) {
        VariableLimitsDict = ds.GetDoubleSetLimits()
      };
      alg.Fit(task, ds, CancellationToken.None).GetAwaiter().GetResult();
    }

    private sealed class FakeChatClient(Func<string, string> respond) : IChatClient {
      public System.Collections.Concurrent.ConcurrentQueue<string> Prompts { get; } = new();

      public System.Threading.Tasks.Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default) {
        var prompt = messages.Last(m => m.Role == ChatRole.User).Text;
        Prompts.Enqueue(prompt);
        var response = new ChatResponse(new ChatMessage(ChatRole.Assistant, respond(prompt))) { FinishReason = ChatFinishReason.Stop };
        return System.Threading.Tasks.Task.FromResult(response);
      }

      public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();

      public object? GetService(Type serviceType, object? serviceKey = null) => null;
      public void Dispose() { }
    }
  }
}
