using GPSR.Utils;
using System;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core.Configuration {
  public class DataSourceConfiguration : IConfiguration {
    public string Url { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }

    public event EventHandler<EventArgs<IConfiguration>> Updated;

    public void Update(IConfiguration newConfiguration) {
      throw new NotImplementedException();
    }
  }
}
