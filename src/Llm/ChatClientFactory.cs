using GPSR.Core.Configuration;
using Microsoft.Extensions.AI;
using OpenAI;
using System.ClientModel;
using System.ClientModel.Primitives;

namespace GPSR.Llm {

  // Resolved connection settings: from the configuration file (algorithm.llm) or from environment variables.
  public sealed record LlmSettings(string Provider, Uri Endpoint, string Model, string ApiKey) {

    public TimeSpan Timeout { get; init; } = TimeSpan.FromSeconds(120);

    // Endpoint and model from the configuration (or the provider's defaults); the key is the configured
    // apiKey or else the value of the environment variable apiKeyVariable (default: the provider's,
    // e.g. OPENROUTER_API_KEY). The getter can be replaced by a dictionary lookup in offline tests.
    public static LlmSettings FromConfiguration(LlmClientConfiguration configuration, Func<string, string?>? get = null) {
      ArgumentNullException.ThrowIfNull(configuration);
      get ??= Environment.GetEnvironmentVariable;

      var error = configuration.GetErrors("llm").FirstOrDefault();
      if (error != null) throw new ArgumentException(error);
      LlmClientConfiguration.IsAllowedEndpoint(configuration.ResolvedEndpoint, out var endpoint);

      var keyVariable = configuration.ResolvedApiKeyVariable;
      var key = !string.IsNullOrWhiteSpace(configuration.ApiKey) ? configuration.ApiKey.Trim()
        : get(keyVariable) is { } value && !string.IsNullOrWhiteSpace(value) ? value.Trim()
        : throw new ArgumentException($"No API key for {configuration.Provider}: set the environment variable {keyVariable} or llm.apiKey.");
      return new LlmSettings(configuration.Provider.ToString().ToLowerInvariant(), endpoint!, configuration.ResolvedModel!, key) {
        Timeout = TimeSpan.FromSeconds(configuration.TimeoutSeconds)
      };
    }

    // LLM_PROVIDER (openrouter, groq, gemini, openai, custom; default openrouter), LLM_MODEL,
    // LLM_BASE_URL (custom only) and the provider's key variable, e.g. OPENROUTER_API_KEY.
    public static LlmSettings FromEnvironment(Func<string, string?>? get = null) {
      get ??= Environment.GetEnvironmentVariable;
      string? Read(string name) => string.IsNullOrWhiteSpace(get(name)) ? null : get(name)!.Trim();

      var name = Read("LLM_PROVIDER") ?? "openrouter";
      if (!Enum.TryParse<LlmProvider>(name, ignoreCase: true, out var provider) || int.TryParse(name, out _))
        throw new ArgumentException("LLM_PROVIDER: openrouter, groq, gemini, openai or custom.");
      if (provider == LlmProvider.Custom && Read("LLM_BASE_URL") == null) throw new ArgumentException("Set LLM_BASE_URL.");
      if (LlmClientConfiguration.DefaultModel(provider) == null && Read("LLM_MODEL") == null)
        throw new ArgumentException($"Set LLM_MODEL for {name.ToLowerInvariant()}.");

      return FromConfiguration(new LlmClientConfiguration {
        Provider = provider,
        Endpoint = provider == LlmProvider.Custom ? Read("LLM_BASE_URL") : null,
        Model = Read("LLM_MODEL")
      }, get);
    }

    // Never print the key via record.ToString().
    public override string ToString() => $"{Provider}: {Model} ({Endpoint})";
  }

  public static class ChatClientFactory {
    // Client plus the HttpClient it uses (timeout from the settings); dispose it after the run.
    public static LlmConnection Connect(LlmSettings settings) {
      var http = new HttpClient { Timeout = settings.Timeout };
      return new LlmConnection(Create(settings, http), http);
    }

    // All preconfigured providers speak OpenAI-compatible chat completions. SDK retries are
    // disabled: a failed request costs one request, and the variator simply skips that batch.
    public static IChatClient Create(LlmSettings settings, HttpClient http) =>
      new OpenAIClient(new ApiKeyCredential(settings.ApiKey), new OpenAIClientOptions {
        Endpoint = settings.Endpoint,
        Transport = new HttpClientPipelineTransport(http),
        RetryPolicy = new ClientRetryPolicy(maxRetries: 0)
      }).GetChatClient(settings.Model).AsIChatClient();
  }

  public sealed class LlmConnection(IChatClient client, HttpClient http) : IDisposable {
    public IChatClient Client { get; } = client;
    public void Dispose() { Client.Dispose(); http.Dispose(); }
  }
}
