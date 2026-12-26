import SwiftUI

@main
struct PushNavMobileApp: App {
    @StateObject private var model = PushNavModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
        }
    }
}
