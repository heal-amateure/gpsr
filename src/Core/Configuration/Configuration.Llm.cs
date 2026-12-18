using GPSR.Utils.Configuration;

namespace GPSR.Core.Configuration {

  public enum LlmProvider { OpenRouter, Groq, Gemini, OpenAI, Custom }

  // Connection to an OpenAI-compatible chat endpoint (algorithm.llm of NSGAIILLM), e.g.
  //   llm:
  //     provider: openrouter                 # openrouter (default), groq, gemini, openai, custom
  //     endpoint: https://example.org/v1     # default: the provider's; required for custom
  //     model: openrouter/free               # default only for openrouter
  //     apiKeyVariable: OPENROUTER_API_KEY   # environment variable with the key (default: the provider's)
  //     # apiKey: ...                        # or the key itself; better keep it out of shared files
  //     timeoutSeconds: 120
  // GPSR.Llm.LlmSettings.FromConfiguration resolves it into endpoint, model and key.
  public class LlmClientConfiguration {
    public LlmProvider Provider { get; set; } = LlmProvider.OpenRouter;
    public string? Endpoint { get; set; }
    public string? Model { get; set; }
    public string? ApiKey { get; set; }
    public string? ApiKeyVariable { get; set; }
    public int TimeoutSeconds { get; set; } = 120;

    public static string? DefaultEndpoint(LlmProvider provider) => provider switch {
      LlmProvider.OpenRouter => "https://openrouter.ai/api/v1",
      LlmProvider.Groq => "https://api.groq.com/openai/v1",
      LlmProvider.Gemini => "https://generativelanguage.googleapis.com/v1beta/openai/",
      LlmProvider.OpenAI => "https://api.openai.com/v1",
      _ => null
    };

    public static string DefaultApiKeyVariable(LlmProvider provider) => provider switch {
      LlmProvider.OpenRouter => "OPENROUTER_API_KEY",
      LlmProvider.Groq => "GROQ_API_KEY",
      LlmProvider.Gemini => "GEMINI_API_KEY",
      LlmProvider.OpenAI => "OPENAI_API_KEY",
      _ => "LLM_API_KEY"
    };

    public static string? DefaultModel(LlmProvider provider) => provider == LlmProvider.OpenRouter ? "openrouter/free" : null;

    public string? ResolvedEndpoint => string.IsNullOrWhiteSpace(Endpoint) ? DefaultEndpoint(Provider) : Endpoint.Trim();
    public string? ResolvedModel => string.IsNullOrWhiteSpace(Model) ? DefaultModel(Provider) : Model.Trim();
    public string ResolvedApiKeyVariable => string.IsNullOrWhiteSpace(ApiKeyVariable) ? DefaultApiKeyVariable(Provider) : ApiKeyVariable.Trim();

    // The key travels with every request, so plain HTTP is only accepted for the local machine
    // (e.g. a local model server).
    public static bool IsAllowedEndpoint(string? url, out Uri? endpoint) =>
      Uri.TryCreate(url, UriKind.Absolute, out endpoint)
      && (endpoint.Scheme == Uri.UriSchemeHttps || (endpoint.Scheme == Uri.UriSchemeHttp && endpoint.IsLoopback));

    // Errors, or empty if the settings are complete (the key itself may still come from the environment).
    public IEnumerable<string> GetErrors(string prefix) {
      if (ResolvedEndpoint == null) yield return $"{prefix}.endpoint is required for provider {Provider}.";
      else if (!IsAllowedEndpoint(ResolvedEndpoint, out _)) yield return $"{prefix}.endpoint must be an absolute HTTPS URL (HTTP only for localhost).";
      if (ResolvedModel == null) yield return $"{prefix}.model is required for provider {Provider}.";
      if (!string.IsNullOrWhiteSpace(ApiKey) && !string.IsNullOrWhiteSpace(ApiKeyVariable))
        yield return $"{prefix}: give either apiKey or apiKeyVariable, not both.";
      if (TimeoutSeconds <= 0) yield return $"{prefix}.timeoutSeconds must be positive.";
    }

    // Never print the key.
    public override string ToString() => $"{Provider}: {ResolvedModel} ({ResolvedEndpoint})";
  }
}
