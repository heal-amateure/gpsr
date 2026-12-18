using GPSR.Core.Configuration;
using GPSR.Llm;

namespace GPSR.Demo {
  // Optional: LLM-based population variation for NSGAIILLM.
  //   part (a): LlmPopulationVariator.VariateAsync runs in the background after a generation
  //   part (b): Variation.InjectFromPool (default) injects ~5% of the offspring from its result
  // The client is configured via LLM_PROVIDER / LLM_MODEL / <PROVIDER>_API_KEY.
  public static class LlmVariation {

    // The returned object owns the client and must be kept until the run is finished.
    public static IDisposable Attach(NSGAIILLMAlgorithmConfiguration configuration) {
      var http = new HttpClient { Timeout = TimeSpan.FromSeconds(120) };
      var llm = ChatClientFactory.Create(LlmSettings.FromEnvironment(), http);
      configuration.PopulationVariator = new LlmPopulationVariator(llm, new LlmVariatorOptions {
        BatchSize = 50,
        MaxRequests = 40, // cost guard for the whole run
        DomainKnowledge = "V is the volume of a torus with tube radius r and ring radius R.",
        SeedSubformulas = ["r r *", "R pi"],
        AvoidOverrepresented = true,
        Log = Console.WriteLine
      }).VariateAsync;
      return new Client(llm, http);
    }

    private sealed class Client(IDisposable llm, IDisposable http) : IDisposable {
      public void Dispose() { llm.Dispose(); http.Dispose(); }
    }
  }
}
