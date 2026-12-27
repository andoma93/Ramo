import AppKit
import SwiftUI

@main
struct RamoApp: App {
    @StateObject private var model = DiscoveryModel(
        diagnostics: CommandLine.arguments.contains("--wifi-test")
    )
    @StateObject private var updates = UpdateCenter()
    private let testing = CommandLine.arguments.contains("--wifi-test")
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate

    var body: some Scene {
        Window("Ramo", id: "nearby") {
            NearbyView(model: model)
                .onAppear {
                    updates.start(model)
                    model.start(wifiTest: testing)
                    if testing {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 900) {
                            model.setOffering(false)
                            model.setBrowsing(false)
                        }
                    }
                }
                .onDisappear { model.stop() }
        }
        .defaultSize(width: 860, height: 600)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(after: .appInfo) {
                Button("Check for Updates…", action: updates.check)
                    .disabled(!updates.canCheck)
            }
        }
        Settings { UpdateSettings(updates: updates) }
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
