using GPSR.Core.Algorithms;
using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Data.Configuration;
using GPSR.Utils.Configuration;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace GPSR.Core.Configuration {
  // Turns the format-independent tree of a configuration file into validated configuration objects.
  // Settings that are not given keep the default of the configuration class; unknown settings are
  // errors, so that typos do not go unnoticed. Names are not case-sensitive.
  internal static class ConfigurationBinder {
    private const string AlgorithmSection = "algorithm", TaskSection = "task", DataSourceSection = "dataSource", TypeKey = "type";
    private static readonly string[] sections = [AlgorithmSection, TaskSection, DataSourceSection];

    private static readonly JsonSerializerOptions options = new() {
      PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
      PropertyNameCaseInsensitive = true,
      UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
      RespectNullableAnnotations = true,
      Converters = {
        new JsonStringEnumConverter(namingPolicy: null, allowIntegerValues: false),
        new TextConverter(),
        new FunctionConverter(),
        new RangeConverter(),
        new OperatorConverter<Func<Algorithm, RPN<Symbol>>>(typeof(Creation)),
        new OperatorConverter<Func<GA, RPN<Symbol>[], Task, int>>(typeof(Selection)),
        new OperatorConverter<Func<Algorithm, RPN<Symbol>, RPN<Symbol>, RPN<Symbol>>>(typeof(Crossing)),
        new OperatorConverter<Func<Algorithm, RPN<Symbol>, RPN<Symbol>>>(typeof(Mutation)),
        new OperatorConverter<Func<Algorithm, RPN<Symbol>, Task, DataRecord, double>>(typeof(Evaluation)),
        new OperatorConverter<Func<Algorithm, RPN<Symbol>, Task, DataRecord, Tuple<RPN<Symbol>, double>>>(typeof(Optimization))
      }
    };

    public static T Bind<T>(JsonNode? tree, string? url) where T : IConfiguration {
      var root = AsObject(tree, "The configuration");

      IConfiguration result;
      if (typeof(AlgorithmConfiguration).IsAssignableFrom(typeof(T))) result = BindAlgorithm(SelectPart(root, AlgorithmSection), url);
      else if (typeof(TaskConfiguration).IsAssignableFrom(typeof(T))) result = BindTask(SelectPart(root, TaskSection), url);
      else if (typeof(DataSourceConfiguration).IsAssignableFrom(typeof(T))) result = BindDataSource(SelectPart(root, DataSourceSection), url);
      else result = BindAll(root, url);

      if (result is not T typed) throw new ConfigurationException($"The configuration is a {result.GetType().Name}, expected {typeof(T).Name}.");
      typed.Validate();
      return typed;
    }

    private static GpsrConfiguration BindAll(Dictionary<string, JsonNode?> root, string? url) {
      var unknown = root.Keys.Except(sections, StringComparer.OrdinalIgnoreCase).ToList();
      if (unknown.Count > 0) throw new ConfigurationException($"Unknown section '{unknown[0]}' (known: {string.Join(", ", sections)}).");

      return new GpsrConfiguration {
        Url = url,
        Algorithm = BindAlgorithm(SelectSection(root, AlgorithmSection), url),
        Task = BindTask(SelectSection(root, TaskSection), url),
        DataSource = BindDataSource(SelectSection(root, DataSourceSection), url)
      };
    }

    private static AlgorithmConfiguration BindAlgorithm(Dictionary<string, JsonNode?> section, string? url) {
      var type = TakeType<AlgorithmType>(section, AlgorithmSection)
        ?? throw new ConfigurationException($"{AlgorithmSection}.{TypeKey} is missing ({string.Join(", ", Enum.GetNames<AlgorithmType>())}).");
      return type switch {
        AlgorithmType.GA => Deserialize<GAAlgorithmConfiguration>(section, AlgorithmSection, url),
        AlgorithmType.NSGAII => Deserialize<NSGAIIAlgorithmConfiguration>(section, AlgorithmSection, url),
        AlgorithmType.NSGAIILLM => Deserialize<NSGAIILLMAlgorithmConfiguration>(section, AlgorithmSection, url),
        _ => throw new ConfigurationException($"{AlgorithmSection}.{TypeKey}: {type} is not supported yet.")
      };
    }

    private static TaskConfiguration BindTask(Dictionary<string, JsonNode?> section, string? url) =>
      Deserialize<TaskConfiguration>(section, TaskSection, url);

    private static DataSourceConfiguration BindDataSource(Dictionary<string, JsonNode?> section, string? url) =>
      (TakeType<DataSourceType>(section, DataSourceSection) ?? DataSourceType.DataSet) switch {
        DataSourceType.DataSet => Deserialize<DataSetConfiguration>(section, DataSourceSection, url),
        var type => throw new ConfigurationException($"{DataSourceSection}.{TypeKey}: {type} is not supported yet.")
      };

    #region Helper

    private static T Deserialize<T>(Dictionary<string, JsonNode?> section, string name, string? url) where T : IConfiguration {
      try {
        var node = new JsonObject(section.Select(x => KeyValuePair.Create(x.Key, x.Value?.DeepClone())));
        var result = node.Deserialize<T>(options)!;
        result.Url = url;
        return result;
      } catch (JsonException ex) {
        throw new ConfigurationException($"{name}{ex.Path?.TrimStart('$')}: {ex.Message}", ex);
      }
    }

    // A part without sections may be the whole document.
    private static Dictionary<string, JsonNode?> SelectPart(Dictionary<string, JsonNode?> root, string section) =>
      sections.Any(root.ContainsKey) ? SelectSection(root, section) : root;

    private static Dictionary<string, JsonNode?> SelectSection(Dictionary<string, JsonNode?> root, string section) =>
      root.TryGetValue(section, out var node) ? AsObject(node, $"Section '{section}'") : throw new ConfigurationException($"Section '{section}' is missing.");

    private static Dictionary<string, JsonNode?> AsObject(JsonNode? node, string description) {
      if (node is not JsonObject obj) throw new ConfigurationException($"{description} must consist of named settings.");
      try {
        return new Dictionary<string, JsonNode?>(obj, StringComparer.OrdinalIgnoreCase);
      } catch (ArgumentException ex) {
        throw new ConfigurationException($"{description} contains a name twice: {ex.Message}", ex);
      }
    }

    private static TEnum? TakeType<TEnum>(Dictionary<string, JsonNode?> section, string name) where TEnum : struct, Enum {
      if (!section.Remove(TypeKey, out var node)) return null;
      string text = node?.ToString() ?? "";
      string? match = Enum.GetNames<TEnum>().FirstOrDefault(x => x.Equals(text, StringComparison.OrdinalIgnoreCase));
      return match != null ? Enum.Parse<TEnum>(match)
        : throw new ConfigurationException($"{name}.{TypeKey}: unknown type '{text}' (known: {string.Join(", ", Enum.GetNames<TEnum>())}).");
    }

    #endregion Helper
  }
}
