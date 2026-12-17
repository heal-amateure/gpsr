using Microsoft.Extensions.AI;
using OpenAI;
using System.ClientModel;
using System.ClientModel.Primitives;

namespace GPSR.Llm {

  // Provider configuration from environment variables (ported from Gpsr.LlmDemo).
  public sealed record LlmSettings(string Provider, Uri Endpoint, string Model, string ApiKey) {

    // The getter can be replaced by a dictionary lookup in offline tests.
    public static LlmSettings FromEnvironment(Func<string, string?>? get = null) {
      get ??= Environment.GetEnvironmentVariable;
      string? Read(string name) => string.IsNullOrWhiteSpace(get(name)) ? null : get(name)!.Trim();

      var provider = (Read("LLM_PROVIDER") ?? "openrouter").ToLowerInvariant();
      var (url, keyName) = provider switch {
        "openrouter" => ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
        "groq" => ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
        "gemini" => ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
        "openai" => ("https://api.openai.com/v1", "OPENAI_API_KEY"),
        "custom" => (Read("LLM_BASE_URL") ?? throw new ArgumentException("Set LLM_BASE_URL."), "LLM_API_KEY"),
        _ => throw new ArgumentException("LLM_PROVIDER: openrouter, groq, gemini, openai or custom.")
      };
      if (!Uri.TryCreate(url, UriKind.Absolute, out var endpoint) || endpoint.Scheme != "https")
        throw new ArgumentException("The API endpoint must be an absolute HTTPS URL.");
      var model = Read("LLM_MODEL") ?? (provider == "openrouter" ? "openrouter/free"
        : throw new ArgumentException($"Set LLM_MODEL for {provider}."));
      var key = Read(keyName) ?? throw new ArgumentException($"Set {keyName}.");
      return new LlmSettings(provider, endpoint, model, key);
    }

    // Never print the key via record.ToString().
    public override string ToString() => $"{Provider}: {Model} ({Endpoint})";
  }

  public static class ChatClientFactory {
    // All preconfigured providers speak OpenAI-compatible chat completions. SDK retries are
    // disabled: a failed request costs one request, and the variator simply skips that batch.
    public static IChatClient Create(LlmSettings settings, HttpClient http) =>
      new OpenAIClient(new ApiKeyCredential(settings.ApiKey), new OpenAIClientOptions {
        Endpoint = settings.Endpoint,
        Transport = new HttpClientPipelineTransport(http),
        RetryPolicy = new ClientRetryPolicy(maxRetries: 0)
      }).GetChatClient(settings.Model).AsIChatClient();
  }
}
