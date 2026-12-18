using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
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

      var config = Configure(new NSGAIILLMAlgorithmConfiguration(), generations: 6);
      config.PopulationVariator = variator.VariateAsync;
      config.VariationInjectionRate = 0.3;
      config.WaitForPopulationVariation = true; // every generation consumes a fresh round
      var alg = new NSGAIILLM(config);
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
      var config = Configure(new NSGAIILLMAlgorithmConfiguration(), generations: 3);
      config.PopulationVariator = new LlmPopulationVariator(new FakeChatClient(_ => throw new HttpRequestException("offline"))).VariateAsync;
      config.WaitForPopulationVariation = true;
      var alg = new NSGAIILLM(config);
      Fit(alg);

      Assert.Contains("All LLM requests failed", alg.LastVariationError);
      Assert.Equal(0, alg.VariationFeedback.Injected);
    }

    [Fact]
    public void NSGAII_EmptyPoolKeepsRunDeterministic() {
      var reference = new NSGAII(Configure(new NSGAIIAlgorithmConfiguration(), generations: 4));
      Fit(reference);

      var config = Configure(new NSGAIILLMAlgorithmConfiguration(), generations: 4);
      config.PopulationVariator = (_, _, _) => System.Threading.Tasks.Task.FromResult<IReadOnlyList<VariationCandidate>>([]);
      config.WaitForPopulationVariation = true;
      var withEmptyVariator = new NSGAIILLM(config);
      Fit(withEmptyVariator);

      Assert.Equal(reference.BestProgramRPN, withEmptyVariator.BestProgramRPN);
      Assert.Equal(reference.EvaluationCount, withEmptyVariator.EvaluationCount);
    }

    // With a variator that always gives the same answer, only the seed may matter: with Seed >= 0 the
    // run waits for the (here deliberately slow) variator even without WaitForPopulationVariation.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void NSGAIILLM_IsDeterministicForEveryDegreeOfParallelism(bool waitForPopulationVariation) {
      NSGAIILLM Run(int degreeOfParallelism, int delayMs) {
        var config = Configure(new NSGAIILLMAlgorithmConfiguration(), generations: 6);
        var variator = new LlmPopulationVariator(new FakeChatClient(MutateEveryTarget)).VariateAsync;
        config.PopulationVariator = async (alg, snapshot, ct) => {
          await System.Threading.Tasks.Task.Delay(delayMs, ct);
          return await variator(alg, snapshot, ct);
        };
        config.VariationInjectionRate = 0.3;
        config.WaitForPopulationVariation = waitForPopulationVariation;
        config.MaxDegreeOfParallelism = degreeOfParallelism;
        Assert.True(config.WaitsForPopulationVariation);
        var alg = new NSGAIILLM(config);
        Fit(alg);
        return alg;
      }

      var sequential = Run(1, 0);
      var parallel = Run(-1, 30);
      Assert.True(sequential.VariationFeedback.Injected > 0);
      Assert.Equal(sequential.VariationFeedback.Injected, parallel.VariationFeedback.Injected);
      Assert.Equal(sequential.BestProgramRPN, parallel.BestProgramRPN);
      Assert.Equal(sequential.MeanLength, parallel.MeanLength);
      Assert.Equal(sequential.EvaluationCount, parallel.EvaluationCount);
    }

    [Fact]
    public void Variator_SendsReproducibleSeedsOnlyForFixedAlgorithmSeed() {
      long?[] Seeds(int seed) {
        var fake = new FakeChatClient(MutateEveryTarget);
        var config = Configure(new NSGAIILLMAlgorithmConfiguration(), generations: 3);
        config.Seed = seed;
        config.PopulationVariator = new LlmPopulationVariator(fake, new LlmVariatorOptions { BatchSize = 10 }).VariateAsync;
        config.WaitForPopulationVariation = true;
        Fit(new NSGAIILLM(config));
        return fake.Seeds.Order().ToArray();
      }

      var first = Seeds(5);
      Assert.NotEmpty(first);
      Assert.All(first, s => Assert.NotNull(s));
      Assert.Equal(first.Length, first.Distinct().Count()); // one per generation and batch
      Assert.Equal(first, Seeds(5));
      Assert.All(Seeds(-1), s => Assert.Null(s));
    }

    [Fact]
    public void Variator_RequestBudgetIsSpentInBatchOrder() {
      var fake = new FakeChatClient(MutateEveryTarget);
      var variator = new LlmPopulationVariator(fake, new LlmVariatorOptions { BatchSize = 5, MaxRequests = 2, MaxConcurrentRequests = 4 });
      var config = Configure(new NSGAIILLMAlgorithmConfiguration(), generations: 3);
      config.PopulationVariator = variator.VariateAsync;
      config.WaitForPopulationVariation = true;
      Fit(new NSGAIILLM(config));

      Assert.Equal(2, variator.RequestsSent);
      Assert.Equal(2, fake.Prompts.Count);
    }

    [Fact]
    public void NSGAIILLM_RequiresVariator() {
      Assert.Throws<InvalidOperationException>(() => Fit(new NSGAIILLM(Configure(new NSGAIILLMAlgorithmConfiguration(), generations: 1))));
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

    private static T Configure<T>(T config, int generations) where T : AlgorithmConfiguration {
      config.Generations = generations;
      config.PopulationSize = 30;
      config.SymbolCount = 15;
      config.NestingDepth = 6;
      config.CrossoverRate = 0.9;
      config.SelectedNonterminals = [Functions.Addition, Functions.Subtraction, Functions.Multiplication, Functions.Sine, Functions.Pi];
      config.Mutators = [Mutation.MutateReplaceSubtree, Mutation.MutateTerminateSubtree];
      config.Evaluate = Evaluation.EvaluateProgram;
      config.Seed = 1;
      config.OptimizationIterations = 3;
      return config;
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
      public System.Collections.Concurrent.ConcurrentQueue<long?> Seeds { get; } = new();

      public System.Threading.Tasks.Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default) {
        var prompt = messages.Last(m => m.Role == ChatRole.User).Text;
        Prompts.Enqueue(prompt);
        Seeds.Enqueue(options?.Seed);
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
