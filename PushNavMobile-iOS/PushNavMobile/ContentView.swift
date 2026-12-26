import SwiftUI

struct ContentView: View {
    @EnvironmentObject var model: PushNavModel

    var body: some View {
        NavigationStack {
            Form {
                Section("PushNav connection") {
                    TextField("http://192.168.x.x:8765/i/TOKEN", text: $model.endpoint)
                        .textInputAutocapitalization(.never)
                        .keyboardType(.URL)
                        .autocorrectionDisabled()
                    Text("Enter the complete PushNav iPhone push URL, including its token. Find the current URL/token in PushNav's iPhone IMU configuration/status.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }

                Section("Sensor stream") {
                    LabeledContent("Status", value: model.status)
                    LabeledContent("Orientation rate", value: String(format: "%.1f Hz", model.rateHz))
                    LabeledContent("Records accepted", value: "\(model.sent)")
                    LabeledContent("Network errors", value: "\(model.errors)")
                    LabeledContent("Last response", value: model.lastResponse)
                }

                Section {
                    Button(model.isStreaming ? "Stop streaming" : "Start streaming") {
                        if model.isStreaming { model.stop() } else { model.start() }
                    }
                    .frame(maxWidth: .infinity)
                    .foregroundStyle(model.isStreaming ? .red : .blue)
                }

                Section("Important") {
                    Text("Keep this app open during initial testing. iOS may suspend sensor/network activity when another app, such as SkySafari, moves to the foreground. Background continuity must be tested on the actual iPhone.")
                        .font(.footnote)
                }
            }
            .navigationTitle("PushNav Mobile")
        }
    }
}
