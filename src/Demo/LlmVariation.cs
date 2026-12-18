using GPSR.Core.Configuration;
using GPSR.Llm;

namespace GPSR.Demo {
  // Optional: LLM-based population variation for NSGAIILLM.
  //   part (a): LlmPopulationVariator.VariateAsync runs in the background after a generation
  //   part (b): Variation.InjectFromPool (default) injects ~5% of the offspring from its result
  // The client comes from algorithm.llm of the configuration file (configuration.Llm) or, if there
  // is none, from the environment variables LLM_PROVIDER / LLM_MODEL / <PROVIDER>_API_KEY.
  public static class LlmVariation {

    // The returned object owns the client and must be kept until the run is finished.
    public static IDisposable Attach(NSGAIILLMAlgorithmConfiguration configuration) {
      var settings = configuration.Llm != null ? LlmSettings.FromConfiguration(configuration.Llm) : LlmSettings.FromEnvironment();
      Console.WriteLine($"LLM:                {settings}"); // without the key
      var connection = ChatClientFactory.Connect(settings);
      configuration.PopulationVariator = new LlmPopulationVariator(connection.Client, new LlmVariatorOptions {
        BatchSize = 50,
        MaxRequests = 40, // cost guard for the whole run
        DomainKnowledge = "V is the volume of a torus with tube radius r and ring radius R.",
        SeedSubformulas = ["r r *", "R pi"],
        AvoidOverrepresented = true,
        Log = Console.WriteLine
      }).VariateAsync;
      return connection;
    }
  }
}
