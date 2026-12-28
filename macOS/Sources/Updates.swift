import Combine
import Sparkle
import SwiftUI

/// A single updater owns manual, scheduled and trusted checks. Only the
/// last kind can use the local agent's explicit restart authorization.
@MainActor
final class UpdateCenter: NSObject, ObservableObject, SPUUpdaterDelegate {
    private var updater: SPUUpdater!
    private var remote: RemoteUpdateCycle?
    private var checking = false
    private var lastRequest: String?
    private var watchdog: Timer?
    private var observations = Set<AnyCancellable>()
    private var install: (() -> Void)?
    private weak var discovery: DiscoveryModel?
    private static let restartKey = "RestartForUpdatesWhenIdle"

    @Published private(set) var canCheck = false
    @Published private(set) var automaticChecks = false
    @Published private(set) var automaticDownloads = false
    @Published private(set) var pendingRestart = false
    @Published private(set) var remoteActive = false
    @Published fileprivate(set) var status = ""
    @Published private(set) var automaticRestart = UserDefaults.standard.bool(forKey: restartKey)

    func start(_ model: DiscoveryModel) {
        guard updater == nil else { return }
        discovery = model
        let driver = UpdateDriver(hostBundle: .main, delegate: nil)
        driver.center = self
        let updater = SPUUpdater(hostBundle: .main, applicationBundle: .main, userDriver: driver, delegate: self)
        self.updater = updater
        updater.publisher(for: \.canCheckForUpdates).assign(to: &$canCheck)
        updater.publisher(for: \.automaticallyChecksForUpdates).assign(to: &$automaticChecks)
        updater.publisher(for: \.automaticallyDownloadsUpdates).assign(to: &$automaticDownloads)
        model.$idle.removeDuplicates()
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.restartIfIdle() }
            .store(in: &observations)
        model.objectWillChange.receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.observeRequest() }
            .store(in: &observations)
        do { try updater.start() } catch { status = "Could not start the updater. Reopen Ramo and try again." }
    }

    func check() {
        guard canCheck, !remoteActive else { return }
        updater.checkForUpdates()
    }

    fileprivate var cycle: RemoteUpdateCycle? { checking ? remote : nil }

    private var canStart: Bool {
        canCheck && !updater.sessionInProgress && !pendingRestart &&
            updater.feedURL?.absoluteString == RemoteRelease.feed
    }

    private func observeRequest() {
        guard let model = discovery else { return }
        if let snapshot = model.snapshot, let request = snapshot.remoteUpdate,
           request.state == "requested", request.id != lastRequest {
            lastRequest = request.id
            let candidate = RemoteUpdateCycle(request, owner: snapshot.fingerprint, model: model)
            guard remote == nil, canStart, candidate.begin() else {
                candidate.finish()
                if remote == nil { status = "Remote update unavailable. Check for updates locally." }
                return
            }
            remote = candidate
            remoteActive = true
            status = "Checking permission for a trusted update…"
            watchdog = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.observeRequest() }
            }
        }
        guard let remote, !remote.finished else { return }
        if !remote.observe(start: {
            guard canStart else { return false }
            checking = true
            status = "A trusted computer requested an update. Checking the signed feed…"
            updater.checkForUpdates()
            return true
        }) {
            endRequest("Remote update stopped. Check local activity and permissions.")
        }
    }

    fileprivate func endRequest(_ message: String) {
        guard let remote, !remote.finished else { return }
        status = message
        watchdog?.invalidate()
        watchdog = nil
        remote.finish()
        // Keep remote callbacks isolated until Sparkle has fully dismissed
        // this cycle, including callbacks arriving after a revocation.
        if !checking { clearCycle() }
    }

    private func clearCycle() {
        checking = false
        remote = nil
        remoteActive = false
    }

    func updater(_ updater: SPUUpdater, didFinishUpdateCycleFor updateCheck: SPUUpdateCheck, error: Error?) {
        guard checking else { return }
        endRequest(error == nil ? "Update check completed." : "Check for updates locally to review the error.")
        clearCycle()
    }

    func setChecks(_ on: Bool) {
        if !on { setDownloads(false) }
        updater.automaticallyChecksForUpdates = on
    }

    func setDownloads(_ on: Bool) {
        if !on { setRestart(false) }
        updater.automaticallyDownloadsUpdates = on && automaticChecks
    }

    func setRestart(_ on: Bool) {
        automaticRestart = on && automaticChecks && automaticDownloads
        UserDefaults.standard.set(automaticRestart, forKey: Self.restartKey)
        restartIfIdle()
    }

    func updater(_ updater: SPUUpdater, willInstallUpdateOnQuit item: SUAppcastItem,
                 immediateInstallationBlock immediateInstallHandler: @escaping () -> Void) -> Bool {
        guard !remoteActive, automaticChecks, automaticDownloads, automaticRestart else { return false }
        install = immediateInstallHandler
        pendingRestart = true
        DispatchQueue.main.async { [weak self] in self?.restartIfIdle() }
        return true
    }

    private func restartIfIdle() {
        guard let discovery, let callback = install, automaticRestart,
              automaticChecks, automaticDownloads, discovery.idle else { return }
        install = nil
        pendingRestart = false
        callback()
    }
}

struct UpdateSettings: View {
    @ObservedObject var updates: UpdateCenter
    @ObservedObject var model: DiscoveryModel
    var body: some View {
        Form {
            Section("Software updates") {
                Toggle("Check daily for updates", isOn: Binding(
                    get: { updates.automaticChecks }, set: updates.setChecks))
                Toggle("Automatically download and install updates", isOn: Binding(
                    get: { updates.automaticDownloads }, set: updates.setDownloads))
                    .disabled(!updates.automaticChecks)
                Toggle("Restart Ramo when idle", isOn: Binding(
                    get: { updates.automaticRestart }, set: updates.setRestart))
                    .disabled(!updates.automaticDownloads || !updates.automaticChecks)
                Text("Automatic restarts wait until discovery and all requests, checks, model transfers, local model runs and sessions have stopped. Otherwise, Sparkle can install a downloaded update when you quit.")
                    .font(.callout).foregroundStyle(.secondary)
                if updates.pendingRestart {
                    Label("Update ready. Quit Ramo to install now.", systemImage: "arrow.down.circle")
                }
                Button("Check for Updates…", action: updates.check)
                    .disabled(!updates.canCheck || updates.remoteActive)
            }
            Section("Trusted computers") {
                if let state = model.snapshot, let on = state.remoteUpdatesEnabled {
                    Toggle("Allow signed updates and relaunch", isOn: Binding(
                        get: { on },
                        set: { _ = model.setRemoteUpdates($0, fingerprint: state.fingerprint) }))
                        .disabled(!model.canSetRemoteUpdates(!on, fingerprint: state.fingerprint))
                } else {
                    Text("Open Ramo with a saved computer identity to manage this permission.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                Text("With Offer memory on, any computer you trust can ask this Mac to install the latest signed Ramo update and reopen the app when free. This permission stays on until you turn it off.")
                    .font(.callout).foregroundStyle(.secondary)
                if !updates.status.isEmpty { Text(updates.status).font(.callout) }
            }
            Text("Updates use GitHub over HTTPS. Ramo verifies the signed feed and update before installation. Local discovery works offline.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .formStyle(.grouped)
        .frame(width: 500, height: 530)
    }
}

/// Preserve Sparkle's normal dialogs for all checks initiated locally. A
/// remote action can only advance the cycle already bound to this driver.
@MainActor
private final class UpdateDriver: SPUStandardUserDriver {
    weak var center: UpdateCenter?

    override func showUserInitiatedUpdateCheck(cancellation: @escaping () -> Void) {
        guard let cycle = center?.cycle else { return super.showUserInitiatedUpdateCheck(cancellation: cancellation) }
        cycle.cancellation(cancellation)
    }

    override func showUpdateFound(with item: SUAppcastItem, state: SPUUserUpdateState,
                                  reply: @escaping (SPUUserUpdateChoice) -> Void) {
        guard let cycle = center?.cycle else { return super.showUpdateFound(with: item, state: state, reply: reply) }
        cycle.cancellation(nil)
        guard cycle.canDownload, state.userInitiated,
              let current = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
              RemoteRelease.allowed(version: item.displayVersionString, build: item.versionString,
                                    current: current, url: item.fileURL?.absoluteString,
                                    signed: item.signingValidationStatus == .succeeded,
                                    interactiveOnly: item.isInformationOnlyUpdate || item.isMajorUpgrade) else {
            center?.endRequest("This update requires a local check.")
            reply(.dismiss)
            return
        }
        if state.stage == .installing {
            // In this stage an install reply can terminate Ramo immediately.
            center?.status = "Checking whether Ramo can restart…"
            cycle.prepare { reply($0 ? .install : .dismiss) }
        } else {
            center?.status = "Downloading and verifying Ramo \(item.displayVersionString)…"
            reply(.install)
        }
    }

    override func showDownloadInitiated(cancellation: @escaping () -> Void) {
        guard let cycle = center?.cycle else { return super.showDownloadInitiated(cancellation: cancellation) }
        cycle.cancellation(cancellation)
    }

    override func showDownloadDidReceiveExpectedContentLength(_ length: UInt64) {
        if center?.cycle == nil { super.showDownloadDidReceiveExpectedContentLength(length) }
    }

    override func showDownloadDidReceiveData(ofLength length: UInt64) {
        if center?.cycle == nil { super.showDownloadDidReceiveData(ofLength: length) }
    }

    override func showDownloadDidStartExtractingUpdate() {
        guard let cycle = center?.cycle else { return super.showDownloadDidStartExtractingUpdate() }
        cycle.cancellation(nil)
    }

    override func showExtractionReceivedProgress(_ progress: Double) {
        if center?.cycle == nil { super.showExtractionReceivedProgress(progress) }
    }

    override func showReady(toInstallAndRelaunch reply: @escaping (SPUUserUpdateChoice) -> Void) {
        guard let cycle = center?.cycle else { return super.showReady(toInstallAndRelaunch: reply) }
        if !cycle.finished { center?.status = "Checking whether Ramo can restart…" }
        // At this prompt .skip cancels this installation. Dismissing it can
        // leave an install queued for the next quit.
        cycle.prepare { reply($0 ? .install : .skip) }
    }

    override func showUpdateNotFoundWithError(_ error: Error, acknowledgement: @escaping () -> Void) {
        guard let cycle = center?.cycle else {
            return super.showUpdateNotFoundWithError(error, acknowledgement: acknowledgement)
        }
        cycle.cancellation(nil)
        center?.endRequest("No newer compatible Ramo update is available.")
        acknowledgement()
    }

    override func showUpdaterError(_ error: Error, acknowledgement: @escaping () -> Void) {
        guard let cycle = center?.cycle else { return super.showUpdaterError(error, acknowledgement: acknowledgement) }
        cycle.cancellation(nil)
        center?.endRequest("Remote update failed. Check for updates locally.")
        acknowledgement()
    }

    override func showInstallingUpdate(withApplicationTerminated terminated: Bool,
                                       retryTerminatingApplication retry: @escaping () -> Void) {
        if center?.cycle == nil {
            super.showInstallingUpdate(withApplicationTerminated: terminated, retryTerminatingApplication: retry)
        } else {
            center?.status = "Installing Ramo. If the app stays open, quit it to finish."
        }
    }

    override func showUpdateInstalledAndRelaunched(_ relaunched: Bool, acknowledgement: @escaping () -> Void) {
        if center?.cycle == nil {
            super.showUpdateInstalledAndRelaunched(relaunched, acknowledgement: acknowledgement)
        } else {
            acknowledgement()
        }
    }
}
