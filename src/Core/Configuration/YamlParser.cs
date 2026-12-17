using System;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core.Configuration {
  public class YamlParser : IParser {
    public IConfiguration Parse(Uri uri) {
      throw new NotImplementedException();
    }

    public T Parse<T>(Uri uri) where T : IConfiguration {
      throw new NotImplementedException();
    }

    public IConfiguration Parse(string text) {
      throw new NotImplementedException();
    }

    public T Parse<T>(string text) where T : IConfiguration {
      throw new NotImplementedException();
    }
  }
}
