using GPSR.Utils.Configuration;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace GPSR.Core.Configuration {
  // JSON, additionally allowing comments and trailing commas.
  public class JsonParser : ParserBase {
    protected override JsonNode? ParseTree(string text) {
      try {
        return JsonNode.Parse(text, documentOptions: new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
      } catch (JsonException ex) {
        throw new ConfigurationException($"Invalid JSON: {ex.Message}", ex);
      }
    }
  }
}
