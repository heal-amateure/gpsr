using GPSR.Core.Configuration;
using GPSR.Llm;
using GPSR.Utils.Configuration;

namespace GPSR.Tests.Llm {
  public class LlmSettingsTests {
    private static Func<string, string?> Env(params (string Name, string Value)[] vars) =>
      name => vars.FirstOrDefault(v => v.Name == name).Value;

    private static NSGAIILLMAlgorithmConfiguration ParseAlgorithm(string llmSection) =>
      (NSGAIILLMAlgorithmConfiguration)Parser.Parse<AlgorithmConfiguration>($"""
        algorithm:
          type: NSGAIILLM
          llm:
        {llmSection}
        """);

    [Fact]
    public void File_ProviderDefaults_KeyFromProviderVariable() {
      var config = ParseAlgorithm("    provider: OpenRouter");
      var settings = LlmSettings.FromConfiguration(config.Llm!, Env(("OPENROUTER_API_KEY", " secret ")));
      Assert.Equal(new Uri("https://openrouter.ai/api/v1"), settings.Endpoint);
      Assert.Equal("openrouter/free", settings.Model);
      Assert.Equal("secret", settings.ApiKey);
      Assert.Equal(TimeSpan.FromSeconds(120), settings.Timeout);
    }

    [Fact]
    public void File_AllSettings() {
      var config = ParseAlgorithm("""
            provider: custom
            endpoint: http://localhost:11434/v1
            model: llama3
            apiKeyVariable: MY_KEY
            timeoutSeconds: 30
        """);
      var settings = LlmSettings.FromConfiguration(config.Llm!, Env(("MY_KEY", "k"), ("LLM_API_KEY", "wrong")));
      Assert.Equal(new Uri("http://localhost:11434/v1"), settings.Endpoint);
      Assert.Equal("llama3", settings.Model);
      Assert.Equal("k", settings.ApiKey);
      Assert.Equal(TimeSpan.FromSeconds(30), settings.Timeout);
    }

    [Fact]
    public void File_LiteralKeyWinsOverEnvironment_AndIsNotPrinted() {
      var config = ParseAlgorithm("""
            provider: groq
            model: llama-3.3-70b-versatile
            apiKey: from-file
        """);
      var settings = LlmSettings.FromConfiguration(config.Llm!, Env(("GROQ_API_KEY", "from-env")));
      Assert.Equal("from-file", settings.ApiKey);
      Assert.Equal(new Uri("https://api.groq.com/openai/v1"), settings.Endpoint);
      Assert.DoesNotContain("from-file", settings.ToString());
      Assert.DoesNotContain("from-file", config.Llm!.ToString());
    }

    [Theory]
    [InlineData("    provider: groq", "model is required")]
    [InlineData("    provider: custom\n    model: m", "endpoint is required")]
    [InlineData("    endpoint: http://example.org/v1", "HTTPS")]
    [InlineData("    apiKey: a\n    apiKeyVariable: B", "not both")]
    [InlineData("    timeoutSeconds: 0", "timeoutSeconds")]
    [InlineData("    modell: x", "modell")]
    public void File_InvalidSettings_AreRejectedWhenParsing(string section, string message) {
      var ex = Assert.Throws<ConfigurationException>(() => ParseAlgorithm(section));
      Assert.Contains(message, ex.Message);
    }

    [Fact]
    public void MissingKey_NamesTheVariable() {
      var ex = Assert.Throws<ArgumentException>(() => LlmSettings.FromConfiguration(new LlmClientConfiguration(), Env()));
      Assert.Contains("OPENROUTER_API_KEY", ex.Message);
    }

    [Fact]
    public void Environment_StillWorks() {
      var settings = LlmSettings.FromEnvironment(Env(("LLM_PROVIDER", "Gemini"), ("LLM_MODEL", "gemini-2.5-flash"), ("GEMINI_API_KEY", "g")));
      Assert.Equal("gemini", settings.Provider);
      Assert.Equal("gemini-2.5-flash", settings.Model);
      Assert.Equal("g", settings.ApiKey);

      Assert.Throws<ArgumentException>(() => LlmSettings.FromEnvironment(Env(("LLM_PROVIDER", "foo"))));
      Assert.Throws<ArgumentException>(() => LlmSettings.FromEnvironment(Env(("LLM_PROVIDER", "custom"), ("LLM_MODEL", "m"), ("LLM_API_KEY", "k"))));
      Assert.Throws<ArgumentException>(() => LlmSettings.FromEnvironment(Env(("LLM_PROVIDER", "openai"), ("OPENAI_API_KEY", "k"))));
    }

    [Fact]
    public void SampleConfiguration_HasLlmSection() {
      var config = Parser.ParseFile(Path.Combine(AppContext.BaseDirectory, "sample-configs", "geo-torus-volume-nsgaiillm.yaml"));
      var llm = Assert.IsType<NSGAIILLMAlgorithmConfiguration>(config.Algorithm).Llm!;
      Assert.Equal(LlmProvider.OpenRouter, llm.Provider);
      Assert.Equal("OPENROUTER_API_KEY", llm.ResolvedApiKeyVariable);
    }
  }
}
