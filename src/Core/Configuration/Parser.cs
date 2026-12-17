using System;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core.Configuration {
  public static class Parser {

    public static IConfiguration Parse(Uri uri) {
      throw new NotImplementedException();

      // TODO
    }

    public static IConfiguration Parse(string text) {
      throw new NotImplementedException();

      // TODO
    }

    public static T Parse<T>(Uri uri) where T : IConfiguration {
      throw new NotImplementedException();
      
      // TODO
    }

    public static T Parse<T>(string text) where T : IConfiguration {
      throw new NotImplementedException();

      // TODO
    }

    #region Helper

    private static YamlParser yamlParser = null;
    private static JsonParser jsonParser = null;

    private static Dictionary<string, Type> ExtensionDict = new Dictionary<string, Type> {
      { ".yaml", typeof(YamlParser) }
      ,{ ".yml", typeof(YamlParser) }
      ,{ ".json", typeof(JsonParser) }
    };

    private static IParser GetParser(Uri uri) {
      if (uri == null) throw new ArgumentNullException("The provided argument does not point to a valid configuration file.");

      IParser parser = null;

      if (File.Exists(uri.AbsolutePath)) {
        string ext = Path.GetExtension(uri.AbsolutePath);
        if (ext == ".yaml" || ext == ".yml") {
          if (yamlParser == null) yamlParser = new YamlParser();
          parser = yamlParser;
        } else if (ext == ".json") {
          if (jsonParser == null) jsonParser = new JsonParser();
          parser = jsonParser;
        }
      } else {
        // TODO: handle http(s) URI
      }

      return parser;
    }

    private static IParser GetParser(string text) {
      if (string.IsNullOrEmpty(text)) throw new ArgumentNullException("The provided argument does not contain a configuration text.");

      IParser parser = null;

      // TODO: check if text is JSON or YAML and return the appropriate parser

      return parser;
    }

    #endregion Helper Methods

  }
}
