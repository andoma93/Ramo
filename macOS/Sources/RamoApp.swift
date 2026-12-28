import AppKit
import SwiftUI

@main
struct RamoApp: App {
    @StateObject private var model = DiscoveryModel()
    @StateObject private var updates = UpdateCenter()
    private let testing = CommandLine.arguments.contains("--wifi-test")
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate

    var body: some Scene {
        Window("Ramo", id: "nearby") {
            NearbyView(model: model)
                .disabled(model.restartingForUpdate)
                .onAppear {
                    updates.start(model)
                    model.start(wifiTest: testing)
                    if testing {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 900) {
                            model.reset("Wi-Fi test finished.")
                        }
                    }
                }
                .onDisappear { model.stop() }
        }
        .defaultSize(width: 940, height: 670)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(after: .appInfo) {
                Button("Check for Updates…", action: updates.check)
                    .disabled(!updates.canCheck || updates.remoteActive)
            }
        }
        Settings { UpdateSettings(updates: updates, model: model) }
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
