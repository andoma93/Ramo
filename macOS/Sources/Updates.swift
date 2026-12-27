import Combine
import Sparkle
import SwiftUI

/// Sparkle owns the check and download preferences. Ramo stores only the
/// separate choice to relaunch when both local discovery switches are off.
@MainActor
final class UpdateCenter: NSObject, ObservableObject, SPUUpdaterDelegate {
    private var controller: SPUStandardUpdaterController!
    private var observations = Set<AnyCancellable>()
    private var install: (() -> Void)?
    private weak var discovery: DiscoveryModel?
    private static let restartKey = "RestartForUpdatesWhenIdle"

    @Published private(set) var canCheck = false
    @Published private(set) var automaticChecks = false
    @Published private(set) var automaticDownloads = false
    @Published private(set) var pendingRestart = false
    @Published private(set) var automaticRestart = UserDefaults.standard.bool(forKey: restartKey)

    func start(_ model: DiscoveryModel) {
        guard controller == nil else { return }
        discovery = model
        controller = SPUStandardUpdaterController(startingUpdater: false,
                                                 updaterDelegate: self, userDriverDelegate: nil)
        let updater = controller.updater
        updater.publisher(for: \.canCheckForUpdates).assign(to: &$canCheck)
        updater.publisher(for: \.automaticallyChecksForUpdates).assign(to: &$automaticChecks)
        updater.publisher(for: \.automaticallyDownloadsUpdates).assign(to: &$automaticDownloads)
        model.$browsing.combineLatest(model.$offering, model.$checkingAddress)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.restartIfIdle() }
            .store(in: &observations)
        controller.startUpdater()
    }

    func check() {
        guard canCheck else { return }
        controller.checkForUpdates(nil)
    }

    func setChecks(_ on: Bool) {
        if !on { setDownloads(false) }
        controller.updater.automaticallyChecksForUpdates = on
    }

    func setDownloads(_ on: Bool) {
        if !on { setRestart(false) }
        controller.updater.automaticallyDownloadsUpdates = on && automaticChecks
    }

    func setRestart(_ on: Bool) {
        automaticRestart = on && automaticChecks && automaticDownloads
        UserDefaults.standard.set(automaticRestart, forKey: Self.restartKey)
        restartIfIdle()
    }

    func updater(_ updater: SPUUpdater, willInstallUpdateOnQuit item: SUAppcastItem,
                 immediateInstallationBlock immediateInstallHandler: @escaping () -> Void) -> Bool {
        guard automaticChecks, automaticDownloads, automaticRestart else { return false }
        install = immediateInstallHandler
        pendingRestart = true
        DispatchQueue.main.async { [weak self] in self?.restartIfIdle() }
        return true
    }

    private func restartIfIdle() {
        guard let discovery, let callback = install, automaticRestart,
              automaticChecks, automaticDownloads, !discovery.browsing,
              !discovery.offering, !discovery.checkingAddress else { return }
        install = nil
        pendingRestart = false
        callback()
    }
}

struct UpdateSettings: View {
    @ObservedObject var updates: UpdateCenter
    var body: some View {
        Form {
            Section("Software updates") {
                Toggle("Check daily for updates", isOn: Binding(
                    get: { updates.automaticChecks }, set: updates.setChecks))
                Toggle("Automatically download and install updates", isOn: Binding(
                    get: { updates.automaticDownloads }, set: updates.setDownloads))
                    .disabled(!updates.automaticChecks)
                Toggle("Restart Ramo when discovery is idle", isOn: Binding(
                    get: { updates.automaticRestart }, set: updates.setRestart))
                    .disabled(!updates.automaticDownloads || !updates.automaticChecks)
                Text("Automatic restarts wait until browsing, offering and address checks have stopped. Otherwise, Sparkle can install a downloaded update when you quit.")
                    .font(.callout).foregroundStyle(.secondary)
                if updates.pendingRestart {
                    Label("Update ready. Quit Ramo to install now.", systemImage: "arrow.down.circle")
                }
                Button("Check for Updates…", action: updates.check)
                    .disabled(!updates.canCheck)
            }
            Text("Updates use GitHub over HTTPS. Ramo verifies the signed feed and update before installation. Local discovery works offline.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .formStyle(.grouped)
        .frame(width: 480, height: 340)
    }
}
