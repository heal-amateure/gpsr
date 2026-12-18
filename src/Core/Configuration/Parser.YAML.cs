using GPSR.Utils.Configuration;
using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using YamlDotNet.Core;
using YamlDotNet.RepresentationModel;

namespace GPSR.Core.Configuration {
  // Plain scalars are typed like in the YAML 1.2 core schema: null, true/false and numbers; everything
  // else (also yes/no/y/n, which are possible variable names) and everything quoted is a string.
  public partial class YamlParser : ParserBase {

    protected override JsonNode? ParseTree(string text) {
      try {
        var stream = new YamlStream();
        stream.Load(new StringReader(text));
        return stream.Documents.Count switch {
          0 => null,
          1 => Convert(stream.Documents[0].RootNode),
          _ => throw new ConfigurationException("The YAML file contains more than one document.")
        };
      } catch (YamlException ex) {
        throw new ConfigurationException($"Invalid YAML ({ex.Start}): {ex.Message}", ex);
      }
    }

    private static JsonNode? Convert(YamlNode node) {
      switch (node) {
        case YamlMappingNode mapping:
          var obj = new JsonObject();
          foreach (var (key, value) in mapping.Children) {
            if (key is not YamlScalarNode { Value: { } name }) throw new ConfigurationException($"Invalid YAML ({key.Start}): keys must be simple names.");
            obj.Add(name, Convert(value));
          }
          return obj;
        case YamlSequenceNode sequence:
          return new JsonArray(sequence.Children.Select(Convert).ToArray());
        case YamlScalarNode scalar:
          return ConvertScalar(scalar);
        default:
          throw new ConfigurationException($"Unsupported YAML node at {node.Start}.");
      }
    }

    private static JsonNode? ConvertScalar(YamlScalarNode scalar) {
      string value = scalar.Value ?? "";
      if (scalar.Style != ScalarStyle.Plain) return JsonValue.Create(value);

      switch (value) {
        case "" or "~" or "null" or "Null" or "NULL": return null;
        case "true" or "True" or "TRUE": return JsonValue.Create(true);
        case "false" or "False" or "FALSE": return JsonValue.Create(false);
      }
      // Valid JSON numbers keep their notation, so that e.g. version: 1.0 is still "1.0" as a string.
      if (JsonNumber().IsMatch(value)) return JsonNode.Parse(value);
      if (OtherNumber().IsMatch(value)) return JsonValue.Create(double.Parse(value, CultureInfo.InvariantCulture));
      return JsonValue.Create(value);
    }

    [GeneratedRegex(@"^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?$")]
    private static partial Regex JsonNumber();

    [GeneratedRegex(@"^[-+]?(\.[0-9]+|(0|[1-9][0-9]*)(\.[0-9]*)?)([eE][-+]?[0-9]+)?$")] // e.g. .5, +1, 1.
    private static partial Regex OtherNumber();
  }
}
