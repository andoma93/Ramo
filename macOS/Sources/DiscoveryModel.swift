import Combine
import Darwin
import Foundation

@MainActor
final class DiscoveryModel: ObservableObject {
    @Published private(set) var snapshot: Snapshot?
    @Published private(set) var resetting = false
    @Published private(set) var pressure = false
    @Published private(set) var idle = false
    @Published private(set) var localRunActive = false
    @Published private(set) var review = 0
    @Published var notificationWarning = false
    @Published private var message = ""
    @Published private var desired: AgentCommand?
    private var configID = 0

    private let agent: AgentConnection
    private let canApprove: @MainActor () -> Bool
    private let canApproveSettings: @MainActor () -> Bool
    private let canApproveFromSheet: @MainActor () -> Bool
    private let availableMiB: () -> Int
    let metalName: String?
    private let macOSMajor: Int
    private let expertHelperAvailable: () -> Bool
    static let minimumExpertMacOS = 15
    private var events: DesktopEvents?
    private var started = false
    private var wifiTest = false
    private var diagnosticLaunch = false
    private var lastSnapshotTime = 0.0
    private var canceledUpdateID: String?
    @Published private(set) var restartingForUpdate = false
    // A single identification can be in flight while earlier providers remain
    // connected. Bind each subsequent confirmation to its own local selection.
    private struct Review {
        let session: Session
        let permissions: ComputeConsent
        let requestedUnlimited: Bool
        var confirmed = false
        // A card is rebuilt on active → testing → active. Keep its benchmark
        // choice for exactly the lifetime of this reviewed provider session.
        var repetitions = DiscoveryModel.defaultRepetitions

        func covers(_ current: Session) -> Bool {
            session.id == current.id && session.fingerprint == current.fingerprint &&
            (current.requestedUnlimited != true || requestedUnlimited) &&
            (current.unlimited != true || (requestedUnlimited && current.trusted == true)) &&
            session.peer == current.peer && session.workload == current.workload &&
            session.adaptive == current.adaptive && current.mib >= current.workload.minimumMiB &&
            current.mib <= session.mib && current.seconds > 0 && current.seconds <= session.seconds
        }
    }

    private var requested: AgentCommand?
    private var pairingRequest: String?
    @Published private var reviews: [String: Review] = [:]
    private var interfaceNames: [String: String] = [:]

    init(agent: AgentConnection? = nil, canApprove: @escaping @MainActor () -> Bool = { MacSafety.canApprove },
         canApproveFromSheet: @escaping @MainActor () -> Bool = { MacSafety.canApproveFromSheet },
         canApproveSettings: @escaping @MainActor () -> Bool = { MacSafety.canApproveSettings },
         availableMiB: @escaping () -> Int = { MacSafety.availableMiB }, metalName: String? = MacSafety.metalName,
         macOSMajor: Int = ProcessInfo.processInfo.operatingSystemVersion.majorVersion,
         expertHelperAvailable: @escaping () -> Bool = { AgentBridge.hasExpertHelper(for: Bundle.main.executableURL) }) {
        self.agent = agent ?? AgentBridge()
        self.canApprove = canApprove
        self.canApproveSettings = canApproveSettings
        self.canApproveFromSheet = canApproveFromSheet
        self.availableMiB = availableMiB
        self.metalName = metalName
        self.macOSMajor = macOSMajor
        self.expertHelperAvailable = expertHelperAvailable
    }

    var alias: String { snapshot?.alias ?? "Ramo" }
    // Consecutive edits compose against the last local choice, even when the
    // agent coalesces updates or a previous snapshot arrives between clicks.
    var configuring: Bool { desired != nil }
    var remembersSettings: Bool {
        !diagnosticLaunch && snapshot?.persistent == true && accessError == nil && snapshot?.retryAccess != true
    }
    var browsing: Bool { desired?.browse ?? (snapshot?.browse == true) }
    var offering: Bool { desired?.offer ?? (snapshot?.offer == true) }
    var sharingLimit: Int? { desired?.limit ?? snapshot?.limit }
    var networks: [LinkInfo] {
        let links = snapshot?.links ?? []
        guard let selection = desired?.links else { return links }
        return links.map {
            LinkInfo(id: $0.id, title: $0.title, address: $0.address, enabled: selection.contains($0.id),
                     port: 0, auto: $0.auto)
        }
    }
    var enabled: [LinkInfo] { networks.filter { $0.enabled && !$0.address.isEmpty } }
    var peers: [PeerInfo] { snapshot?.peers ?? [] }
    static let providerLimit = 8
    var providers: [Session] { snapshot?.outgoings ?? [] }
    var budget: MemoryBudget { snapshot?.budget ?? .unavailable }
    var hasMetal: Bool { metalName?.isEmpty == false }
    var expertIssue: String? {
        guard hasMetal else { return "Qwen3 sharing requires Metal on Apple silicon." }
        guard macOSMajor >= Self.minimumExpertMacOS else {
            return "Qwen3 sharing requires macOS \(Self.minimumExpertMacOS) or later. This Mac runs macOS \(macOSMajor)."
        }
        guard expertHelperAvailable() else {
            return "The built-in Metal helper is unavailable. Reinstall the complete Ramo app to run Qwen3 requests."
        }
        return nil
    }
    var savedPermissions: [DeviceInfo] { snapshot?.known.filter { !$0.blocked && $0.access != nil } ?? [] }
    var trustedComputers: [DeviceInfo] { savedPermissions.filter(\.trusted) }

    var providingBenchmark: Bool { snapshot?.incoming?.wholeJob == true }

    private static func validFingerprint(_ value: String) -> Bool {
        value.utf8.count == 64 && value.uppercased() == value && value.allSatisfy { $0.isASCII && $0.isHexDigit }
    }

    // A remembered workload and a nearby advertisement are not trust grants.
    // Ignore ambiguous, malformed and local identities in trust checks.
    private var trustedRequesters: [String] {
        guard let snapshot else { return [] }
        let byKey = Dictionary(grouping: snapshot.known, by: { $0.fingerprint.lowercased() })
        return trustedComputers.map(\.fingerprint).filter {
            Self.validFingerprint($0) && $0.lowercased() != snapshot.fingerprint.lowercased() &&
                byKey[$0.lowercased()]?.count == 1
        }.sorted()
    }

    var cluster: ClusterState? { snapshot?.cluster }
    var activeCluster: ClusterGroup? {
        guard let cluster, !cluster.activeID.isEmpty else { return nil }
        return cluster.groups.first { $0.id == cluster.activeID }
    }

    var clusterNodes: [ClusterNode] {
        let nodes = cluster?.nodes ?? []
        // A recently paired computer can be offline before we learn its name.
        // Match membership by the verified persistent identity only.
        return trustedRequesters.map { fingerprint in
            nodes.first { $0.fingerprint == fingerprint } ??
                ClusterNode(fingerprint: fingerprint, name: "", peer: "", online: false, capacityMiB: 0, os: "", gpu: false)
        }
    }

    func node(_ fingerprint: String) -> ClusterNode? {
        clusterNodes.first { $0.fingerprint == fingerprint }
    }

    func candidates(for modelID: String?) -> [PeerInfo] {
        let compatible = peers.filter { $0.supportsLargeModel(modelID) }
        guard let cluster else { return compatible }
        let group = activeCluster
        guard cluster.activeID.isEmpty || group != nil else { return [] }
        let live = clusterNodes.filter { (group?.members.contains($0.id) ?? true) && $0.online && !$0.peer.isEmpty }
        return compatible.filter { peer in live.contains { $0.peer == peer.id } }
    }

    // Files found at launch still require verification. The agent checks
    // their contents, current memory and peer permissions before execution.
    func automaticGenerationHint(for item: ClusterModel) -> String? {
        guard let cluster, remembersSettings, cluster.activeID.isEmpty || activeCluster != nil else {
            return "Check your saved settings and selected cluster."
        }
        guard browsing, !enabled.isEmpty else { return "Select a network and start browsing." }
        guard item.large, item.enabled, item.state == "ready" || item.state == "idle",
              let matches = snapshot?.clusterModels?.filter({ $0.id == item.id }),
              matches.count == 1, matches.first == item else {
            return "Finish setting up this model before asking a question."
        }
        if item.state == "ready" || item.filesPresent == true || !candidates(for: item.id).isEmpty {
            return nil
        }
        return "Choose Prepare now in the model’s options or connect a trusted computer with this model."
    }

    var canEditCluster: Bool {
        ready && remembersSettings && cluster != nil && !configuring && !localRunActive &&
            !providingBenchmark && snapshot?.generation?.running != true
    }

    static func checkedName(_ value: String) -> String? {
        let name = value.trimmingCharacters(in: .whitespacesAndNewlines).precomposedStringWithCanonicalMapping
        guard (1...32).contains(name.unicodeScalars.count),
              name.unicodeScalars.allSatisfy({ scalar in
                  if scalar == "\u{fffd}" { return false }
                  switch scalar.properties.generalCategory {
                  case .control, .format, .privateUse, .surrogate, .unassigned, .lineSeparator, .paragraphSeparator: return false
                  case .spaceSeparator: return scalar == " "
                  default: return true
                  }
              }) else { return nil }
        return name
    }

    @discardableResult
    func setNodeName(_ value: String, fingerprint: String) -> Bool {
        guard canEditCluster, snapshot?.fingerprint == fingerprint, let name = Self.checkedName(value),
              name != cluster?.nodeName, canApproveFromSheet() else { return false }
        send(AgentCommand(op: "setNodeName", fingerprint: fingerprint, nodeName: name))
        return true
    }

    @discardableResult
    func setRisk(_ risk: ClusterRisk) -> Bool {
        guard canEditCluster, let snapshot, cluster?.managed == true, cluster?.risk != risk.rawValue,
              canApproveSettings() else { return false }
        send(AgentCommand(op: "setRisk", fingerprint: snapshot.fingerprint, risk: risk.rawValue))
        return true
    }

    func uniqueClusterName(_ name: String, editing group: ClusterGroup?) -> Bool {
        guard let cluster, let name = Self.checkedName(name) else { return false }
        return !cluster.groups.contains { $0.id != group?.id && $0.name.caseInsensitiveCompare(name) == .orderedSame }
    }

    @discardableResult
    func saveCluster(_ group: ClusterGroup?, name: String, members: Set<String>, fingerprint: String) -> Bool {
        guard canEditCluster, let cluster, snapshot?.fingerprint == fingerprint,
              let name = Self.checkedName(name), uniqueClusterName(name, editing: group), (1...8).contains(members.count),
              group != nil || cluster.groups.count < 16, members.isSubset(of: Set(trustedRequesters)),
              group.map({ cluster.groups.contains($0) }) ?? true, canApproveFromSheet() else { return false }
        send(AgentCommand(op: "saveCluster", fingerprint: fingerprint, clusterID: group?.id ?? "",
                          clusterName: name, members: members.sorted()))
        return true
    }

    @discardableResult
    func selectCluster(_ group: ClusterGroup?) -> Bool {
        let id = group?.id ?? ""
        guard canEditCluster, let snapshot, let cluster, cluster.activeID != id,
              group.map({ cluster.groups.contains($0) }) ?? true, canApproveSettings() else { return false }
        send(AgentCommand(op: "selectCluster", fingerprint: snapshot.fingerprint, clusterID: id))
        return true
    }

    @discardableResult
    func deleteCluster(_ group: ClusterGroup, fingerprint: String) -> Bool {
        guard canEditCluster, snapshot?.fingerprint == fingerprint, cluster?.groups.contains(group) == true,
              canApproveFromSheet() else { return false }
        send(AgentCommand(op: "deleteCluster", fingerprint: fingerprint, clusterID: group.id))
        return true
    }

    var canTestCluster: Bool {
        guard canEditCluster, canRequest, browsing, !hasSessions, let group = activeCluster else { return false }
        return clusterNodes.contains { group.members.contains($0.id) && $0.online && !$0.peer.isEmpty }
    }

    func testCluster(_ group: ClusterGroup) {
        guard canTestCluster, group == activeCluster, let snapshot, canApprove() else { return }
        send(AgentCommand(op: "borrowCluster", mib: 1, fingerprint: snapshot.fingerprint, clusterID: group.id))
    }

    var canPair: Bool {
        canEditCluster && !providers.contains { pairing($0) }
    }

    func pair(_ peer: PeerInfo) {
        guard canPair, canRequest(peer), canApprove() else { return }
        let old = requested?.id
        request(peer.id, link: "", mib: 1, seconds: 60)
        guard requested?.id != old else { return }
        pairingRequest = requested?.id
    }

    func pairing(_ session: Session) -> Bool {
        guard let pairingRequest, let review = reviews[session.id] else { return false }
        return session.requestID == pairingRequest && review.session.requestID == pairingRequest && review.covers(session) &&
            session.workload == .memory && session.mib == 1
    }

    // Only the explicit foreground action on a paired, authenticated session
    // can upgrade a permission. Pairing alone never establishes trust.
    @discardableResult
    func finishPairing(_ session: Session) -> Bool {
        guard canEditCluster, pairing(session), session.granted, currentProvider(session),
              reviews[session.id]?.confirmed == true, canApprove(),
              let devices = snapshot?.known.filter({ $0.id == session.fingerprint }),
              devices.count == 1, let device = devices.first, canTrust(device) else { return false }
        send(AgentCommand(op: "trust", fingerprint: session.fingerprint))
        close(session)
        return true
    }

    func benchmarkIssue(fingerprint: String) -> String? {
        guard ready, let snapshot, Self.validFingerprint(fingerprint), snapshot.fingerprint == fingerprint,
              remembersSettings else { return "Check this Mac’s identity and saved access settings." }
        if let issue = WholeBenchmark.issue(self, fingerprint: fingerprint) { return issue }
        guard snapshot.offer, enabled.contains(where: { $0.port > 0 }) else {
            return "Choose a network in Settings to connect trusted computers."
        }
        if let issue = budget.benchmarkIssue(savedLimitMiB: snapshot.limit) { return issue }
        guard !trustedRequesters.isEmpty else { return "No trusted computers. Review Fingerprint & devices." }
        return nil
    }

    @discardableResult
    func stopWholeBenchmark(fingerprint: String, id: String) -> Bool {
        // Stop only the displayed run. A new job can arrive under the same trust.
        guard ready, providingBenchmark, snapshot?.fingerprint == fingerprint, snapshot?.incoming?.id == id else {
            return false
        }
        send(AgentCommand(op: "stopWholeBenchmark", id: id, fingerprint: fingerprint))
        return true
    }

    func canTrust(_ device: DeviceInfo) -> Bool {
        guard ready, !configuring, !localRunActive, let snapshot, snapshot.persistent,
              accessError == nil, snapshot.retryAccess != true,
              !device.blocked, !device.trusted, device.fingerprint != snapshot.fingerprint,
              device.fingerprint.utf8.count == 64, device.fingerprint.allSatisfy(\.isHexDigit),
              snapshot.known.contains(device) else { return false }
        return true
    }

    @discardableResult
    func trust(_ device: DeviceInfo) -> Bool {
        guard canTrust(device), canApproveFromSheet() else { return false }
        send(AgentCommand(op: "trust", fingerprint: device.fingerprint))
        return true
    }

    @discardableResult
    func setCoder(_ enabled: Bool, fingerprint: String) -> Bool {
        guard ready, let snapshot, snapshot.persistent, let access = snapshot.openCode,
              let current = access.coder, current != enabled,
              snapshot.fingerprint == fingerprint, Self.validFingerprint(fingerprint),
              !enabled || (access.enabled && remembersSettings && !configuring &&
                           !localRunActive && !providingBenchmark && canApproveFromSheet()) else { return false }
        send(AgentCommand(op: "setCoder", fingerprint: fingerprint, modelEnabled: enabled))
        return true
    }

    func canSetOpenCode(_ enabled: Bool, fingerprint: String) -> Bool {
        guard ready, let snapshot, snapshot.persistent, let current = snapshot.openCode,
              current.enabled != enabled, snapshot.fingerprint == fingerprint,
              Self.validFingerprint(fingerprint) else { return false }
        return !enabled || (remembersSettings && !configuring && !localRunActive && !providingBenchmark)
    }

    @discardableResult
    func setOpenCode(_ enabled: Bool, fingerprint: String) -> Bool {
        guard canSetOpenCode(enabled, fingerprint: fingerprint),
              !enabled || canApproveFromSheet() else { return false }
        send(AgentCommand(op: "setOpenCode", fingerprint: fingerprint, openCodeEnabled: enabled))
        return true
    }

    func canSetSDK(_ enabled: Bool, fingerprint: String) -> Bool {
        guard ready, let snapshot, snapshot.persistent, let current = snapshot.sdkEnabled, current != enabled,
              fingerprint == snapshot.fingerprint, fingerprint.utf8.count == 64,
              fingerprint.allSatisfy(\.isHexDigit) else { return false }
        // Keep the off switch available even if saving permissions failed.
        return !enabled || (remembersSettings && !configuring && !localRunActive)
    }

    @discardableResult
    func setSDK(_ enabled: Bool, fingerprint: String) -> Bool {
        guard canSetSDK(enabled, fingerprint: fingerprint), !enabled || canApproveFromSheet() else { return false }
        send(AgentCommand(op: "setSDK", fingerprint: fingerprint, sdkEnabled: enabled))
        return true
    }

    func canSetDiagnostics(_ enabled: Bool, fingerprint: String) -> Bool {
        guard ready, let snapshot, snapshot.persistent, let current = snapshot.diagnosticsEnabled,
              current != enabled, snapshot.fingerprint == fingerprint, Self.validFingerprint(fingerprint) else {
            return false
        }
        // Revocation remains available if a preference write fails.
        return !enabled || (remembersSettings && !configuring)
    }

    @discardableResult
    func setDiagnostics(_ enabled: Bool, fingerprint: String) -> Bool {
        guard canSetDiagnostics(enabled, fingerprint: fingerprint), !enabled || canApproveFromSheet() else { return false }
        send(AgentCommand(op: "setDiagnostics", fingerprint: fingerprint, diagnosticsEnabled: enabled))
        return true
    }

    func canSetRemoteUpdates(_ enabled: Bool, fingerprint: String) -> Bool {
        guard ready, let snapshot, snapshot.persistent, let current = snapshot.remoteUpdatesEnabled,
              current != enabled, snapshot.fingerprint == fingerprint, Self.validFingerprint(fingerprint) else {
            return false
        }
        return !enabled || (remembersSettings && !configuring)
    }

    @discardableResult
    func setRemoteUpdates(_ enabled: Bool, fingerprint: String) -> Bool {
        guard canSetRemoteUpdates(enabled, fingerprint: fingerprint), !enabled || canApproveSettings() else { return false }
        if !enabled { canceledUpdateID = snapshot?.remoteUpdate?.id }
        send(AgentCommand(op: "setRemoteUpdates", fingerprint: fingerprint, remoteUpdatesEnabled: enabled))
        return true
    }

    // Offering a selected route is required for a peer request. Normal automatic
    // updates keep their stricter idle rule with discovery turned off.
    func allowsUpdate(_ request: RemoteUpdateRequest, owner: String) -> Bool {
        guard ready, remembersSettings, !configuring, !localRunActive, !hasSessions,
              let snapshot, snapshot.fingerprint == owner, Self.validFingerprint(owner),
              snapshot.remoteUpdate == request, snapshot.remoteUpdatesEnabled == true,
              snapshot.offer, !enabled.isEmpty, snapshot.connecting != true,
              snapshot.clusterModels?.contains(where: \.busy) != true,
              request.id != canceledUpdateID, request.id.utf8.count == 32,
              request.id.allSatisfy({ $0.isASCII && $0.isHexDigit && !$0.isLowercase }),
              trustedRequesters.contains(request.fingerprint) else { return false }
        return ProcessInfo.processInfo.systemUptime - lastSnapshotTime < 10
    }

    enum UpdateAction: String {
        case begin = "beginRemoteUpdate", prepare = "prepareRemoteRestart", finish = "finishRemoteUpdate"
    }

    func advanceUpdate(_ action: UpdateAction, id: String, owner: String) {
        guard let request = snapshot?.remoteUpdate, request.id == id, snapshot?.fingerprint == owner,
              action == .finish || allowsUpdate(request, owner: owner) else { return }
        send(AgentCommand(op: action.rawValue, id: id, fingerprint: owner))
    }

    func setRestartingForUpdate(_ active: Bool) { restartingForUpdate = active }

    func canChangeClusterModel(_ item: ClusterModel, _ action: ClusterModelAction, fingerprint: String) -> Bool {
        guard ready, let snapshot, snapshot.persistent,
              fingerprint == snapshot.fingerprint, fingerprint.utf8.count == 64,
              fingerprint.allSatisfy(\.isHexDigit),
              let entries = snapshot.clusterModels?.filter({ $0.id == item.id }), entries.count == 1,
              let current = entries.first, current.bytes == item.bytes, current.bytes > 0,
              current.enabled == item.enabled, current.state == item.state else { return false }
        // Progress changes do not prevent stopping an in-flight transfer.
        if action == .cancel { return current.state == "preparing" }
        if action == .disable { return current.enabled && current.state != "removing" }
        guard remembersSettings, !configuring, !localRunActive, !providingBenchmark, current.purpose != nil,
              ["idle", "ready", "failed"].contains(current.state) else { return false }
        switch action {
        case .enable, .enableAndPrepare: return !current.enabled
        case .prepare, .importFolder: return current.enabled
        case .remove: return !current.enabled
        case .cancel, .disable: return false
        }
    }

    @discardableResult
    func changeClusterModel(_ item: ClusterModel, _ action: ClusterModelAction, fingerprint: String,
                            source: URL? = nil) -> Bool {
        guard (action == .importFolder) == (source != nil) else { return false }
        if let source, !LocalModelRunner.validCheckpoint(source, for: .mlx) { return false }
        guard canChangeClusterModel(item, action, fingerprint: fingerprint),
              action == .disable || action == .cancel || canApproveFromSheet() else { return false }
        let enabled: Bool? = action == .enable || action == .enableAndPrepare ? true : action == .disable ? false : nil
        send(AgentCommand(op: action.operation, fingerprint: fingerprint, catalogID: item.id,
                          modelEnabled: enabled, importFolder: source?.path))
        return true
    }

    @discardableResult
    func generateCluster(_ item: ClusterModel, peer: String, prompt: String) -> Bool {
        let input = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let automatic = cluster != nil
        guard ready, browsing, !configuring, !localRunActive, !providingBenchmark, let snapshot,
              snapshot.generation?.running != true, snapshot.persistent,
              automatic ? (peer.isEmpty && automaticGenerationHint(for: item) == nil)
                        : candidates(for: item.id).contains(where: { $0.id == peer }),
              item.large, item.enabled, !item.busy, snapshot.clusterModels?.contains(item) == true,
              !input.isEmpty, input.utf8.count <= 4096, canApproveFromSheet() else { return false }
        let text = item.id.hasPrefix("qwen3-") ? input.precomposedStringWithCanonicalMapping : input
        send(AgentCommand(op: "generateCluster", peer: automatic ? nil : peer, fingerprint: snapshot.fingerprint,
                          catalogID: item.id, prompt: text, clusterID: activeCluster?.id))
        return true
    }

    func stopGeneration() { send(AgentCommand(op: "stopGeneration")) }
    func clearGeneration() { send(AgentCommand(op: "clearGeneration")) }

    func grantLimit(_ request: Session) -> Int {
        min(request.mib, sharingLimit ?? 0, budget.ceiling)
    }

    func canRemember(_ session: Session) -> Bool {
        session.workload != .catalog && accessError == nil && snapshot?.retryAccess != true && snapshot?.persistent == true &&
        session.matches(pending) && session.automatic != true && session.canSaveCaller &&
        enabled.contains(where: { $0.id == session.route }) && (!session.workload.usesMetalHelper || expertIssue == nil)
    }

    var borrowedMiB: Int { providers.filter(\.granted).reduce(0) { $0 + $1.mib } }
    var hasSessions: Bool { snapshot?.incoming != nil || !providers.isEmpty || snapshot?.generation?.running == true }
    func canRequest(_ peer: PeerInfo) -> Bool {
        canRequest && peer.available && peer.compatible && !peer.links.isEmpty &&
        !providers.contains { $0.peer == peer.id }
    }
    func providerName(_ session: Session) -> String {
        let alias = node(session.fingerprint)?.title ?? peers.first { $0.id == session.peer }?.name ?? "Provider"
        return "\(alias) · \(session.fingerprint.prefix(8))"
    }
    var ready: Bool { started && snapshot != nil && !resetting && !pressure && !restartingForUpdate }
    var canRequest: Bool { ready && !configuring && !providingBenchmark && !enabled.isEmpty && providers.count < Self.providerLimit && snapshot?.connecting != true }
    var accessError: String? { snapshot?.accessError.flatMap { $0.isEmpty ? nil : $0 } }
    var notice: String { accessError ?? (message.isEmpty ? (snapshot?.notice ?? "") : message) }
    var pending: Session? {
        guard ready, !configuring, let request = snapshot?.incoming, request.state == "pending", validTime(request) else { return nil }
        return request
    }

    func label(_ id: String) -> String {
        if let name = interfaceNames[id] { return "\(name) · \(id)" }
        return networks.first { $0.id == id }?.title ?? id
    }

    func isWiFi(_ id: String) -> Bool { interfaceNames[id] == "Wi-Fi" }

    func start(wifiTest: Bool = false, monitorSystem: Bool = true,
               makeEvents: @MainActor () -> DesktopEvents? = { DesktopEvents() },
               canRestore: @MainActor () -> Bool = { MacSafety.canRestore }) {
        guard !started else { return }
        started = true
        diagnosticLaunch = wifiTest
        self.wifiTest = wifiTest
        if monitorSystem {
            events = makeEvents()
            events?.start(self)
        }
        do {
            try agent.start { [weak self] value in self?.receive(value) }
            if started, monitorSystem, !wifiTest, !pressure, !resetting, canRestore() {
                agent.send(AgentCommand(op: "restore"))
                events?.checkNotificationAccess()
            }
        } catch { receive(nil) }
    }

    func stop() {
        guard started else { return }
        started = false
        events?.stop()
        events = nil
        agent.stop()
        desired = nil
        configID = 0
        requested = nil
        reviews.removeAll()
        snapshot = nil
        idle = !localRunActive
    }

    private func receive(_ next: Snapshot?) {
        guard started else { return }
        guard let next else {
            stop()
            message = "The local Ramo agent stopped. Reopen Ramo to try again."
            return
        }
        // A matching set of values is insufficient after on/off/on. Accept
        // only snapshots produced after the latest configure or safety reset.
        guard (next.configID ?? 0) == configID else { return }
        if resetting {
            guard next.networkIdle, !next.links.contains(where: \.enabled) else { return }
            resetting = false
        }
        if events != nil, networks.map(\.id) != next.links.map(\.id) { interfaceNames = MacSafety.linkNames() }
        lastSnapshotTime = ProcessInfo.processInfo.systemUptime
        let previous = snapshot
        snapshot = next
        if configuring { desired = nil }
        idle = next.idle && !localRunActive
        if previous?.incoming?.id != next.incoming?.id || (previous?.outgoings ?? []).map(\.id) != next.outgoings.map(\.id) {
            message = ""
        }
        updateReviews(previous, next)
        events?.updatePending(pending)
        // The explicit diagnostic flag opts in once, never after a safety reset.
        if wifiTest {
            wifiTest = false
            if let link = networks.first(where: { isWiFi($0.id) && !$0.address.isEmpty }) {
                configure(browse: true, offer: true, links: [link.id])
            } else {
                message = "Wi-Fi test unavailable. Connect to Wi-Fi before starting the test."
            }
        }
    }

    func setLocalRunActive(_ active: Bool) {
        localRunActive = active
        idle = !active && (!started || (ready && !configuring && snapshot?.idle == true))
    }

    func setPressure(_ high: Bool) {
        pressure = high
        if high { reset("Memory pressure is high. Ramo has paused all sharing.") }
        else { message = "Memory pressure eased. Select a network to start again." }
    }

    func reset(_ reason: String = "All sessions stopped. Select a network to start again.", saveSettings: Bool = false) {
        guard started else { return }
        wifiTest = false
        resetting = true
        desired = nil
        configID += 1
        requested = nil
        reviews.removeAll()
        snapshot = nil
        events?.updatePending(nil)
        // Let the agent report whether an explicit stop was saved. Safety
        // resets keep their local explanation and leave saved choices alone.
        let persist = saveSettings && !diagnosticLaunch
        message = persist ? "" : reason
        agent.send(AgentCommand(op: "reset", configID: configID, saveSettings: persist ? true : nil))
    }

    private func send(_ command: AgentCommand) {
        guard ready else { return }
        if ["block", "forget", "revokeAccess"].contains(command.op),
           let request = snapshot?.remoteUpdate, command.fingerprint == request.fingerprint {
            canceledUpdateID = request.id
        }
        idle = false
        message = ""
        agent.send(command)
    }

    private func configure(browse: Bool? = nil, offer: Bool? = nil, links: [String]? = nil, limit: Int? = nil) {
        guard ready, let quota = limit ?? sharingLimit else { return }
        let selected = links ?? enabled.map(\.id)
        guard (1...MemoryBudget.protocolLimit).contains(quota) else { return }
        configID += 1
        // Restore can be skipped at login for safety. An explicit network
        // selection also opts the desktop into its saved risk policy.
        let risk = remembersSettings ? cluster.flatMap { ClusterRisk(rawValue: $0.risk) } : nil
        let managed = risk != nil || cluster?.managed == true
        let connected = !selected.isEmpty && (browse ?? (managed || browsing))
        if managed, connected, !offering { events?.requestPermission() }
        let command = AgentCommand(op: "configure", browse: connected,
                                   offer: managed ? connected : (!selected.isEmpty && (offer ?? offering)), links: selected,
                                   limit: quota, configID: configID, saveSettings: diagnosticLaunch ? nil : true,
                                   risk: risk?.rawValue)
        desired = command
        requested = nil
        reviews.removeAll()
        events?.updatePending(nil)
        send(command)
    }

    func setBrowsing(_ on: Bool) { configure(browse: on) }

    func setOffering(_ on: Bool) {
        guard cluster?.managed != true, ready, !on || !enabled.isEmpty else { return }
        if on { events?.requestPermission() }
        configure(offer: on)
    }

    func setLimit(_ mib: Int) {
        guard cluster?.managed != true, mib > 0, mib <= budget.ceiling else { return }
        configure(limit: mib)
    }

    var additionalLANs: [LinkInfo] {
        networks.filter { !$0.enabled && !$0.address.isEmpty && $0.auto == true }
    }

    // One edit, even when adding multiple links. Keep manual selections and
    // both switches exactly as configured. Older agents expose no auto links.
    func selectAllLANs() {
        let added = additionalLANs.map(\.id)
        guard ready, !added.isEmpty else { return }
        configure(links: (enabled.map(\.id) + added).sorted())
    }

    func setEnabled(_ id: String, _ on: Bool) {
        guard networks.contains(where: { $0.id == id && (!$0.address.isEmpty || !on) }) else { return }
        let links = enabled.map(\.id).filter { $0 != id } + (on ? [id] : [])
        configure(links: links.sorted())
    }

    static func numeric(_ ip: String, on link: String) -> Bool {
        guard !ip.utf8.contains(0), ip.utf8.count <= 128 else { return false }
        let parts = ip.split(separator: "%", omittingEmptySubsequences: false)
        var v4 = in_addr(), v6 = in6_addr()
        if parts.count == 1, inet_pton(AF_INET, ip, &v4) == 1 {
            let address = UInt32(bigEndian: v4.s_addr)
            return address >> 24 == 10 || address >> 20 == 0xAC1 ||
                   address >> 16 == 0xC0A8 || address >> 16 == 0xA9FE
        }
        guard parts.count == 1 || (parts.count == 2 && !link.isEmpty && parts[1] == link),
              inet_pton(AF_INET6, String(parts[0]), &v6) == 1 else { return false }
        return withUnsafeBytes(of: v6) { bytes in
            let local = bytes[0] == 0xFE && bytes[1] & 0xC0 == 0x80
            return local || (parts.count == 1 && bytes[0] & 0xFE == 0xFC)
        }
    }

    private func updateReviews(_ old: Snapshot?, _ next: Snapshot) {
        reviews = reviews.filter { id, review in
            next.outgoings.contains { $0.id == id && review.covers($0) }
        }
        guard let command = requested else { return }
        let existing = Set(old?.outgoings.map(\.id) ?? [])
        if let session = next.outgoings.first(where: { !existing.contains($0.id) && $0.state == "verify" }) {
            requested = nil
            let permissions = ComputeConsent(cpu: command.cpu == true, model: command.model == true,
                                             adaptive: command.adaptive == true)
            guard command.mib == session.mib, command.seconds == session.seconds, command.workload == session.workload,
                  session.requestID == nil || session.requestID == command.id,
                  session.unlimited != true, (session.requestedUnlimited == true) == (command.unlimited == true),
                  command.peer == nil || command.peer == session.peer,
                  command.link == "" || command.link == session.route,
                  permissions.allows(session.workload, adaptive: session.adaptive) else { return }
            reviews[session.id] = Review(session: session, permissions: permissions, requestedUnlimited: command.unlimited == true)
            // Only the freshly submitted request can skip a second click.
            // The agent sets reconnect after TLS. A discovery record cannot.
            guard session.reconnect == true, session.known, session.requestID != nil,
                  next.persistent, !localRunActive, accessError == nil, next.retryAccess != true,
                  next.fingerprint != session.fingerprint,
                  next.known.contains(where: { $0.fingerprint == session.fingerprint && !$0.blocked }),
                  enabled.contains(where: { $0.id == session.route }) else { return }
            if let peer = command.peer {
                guard next.browse, next.peers.contains(where: {
                    $0.id == peer && $0.available && $0.compatible && $0.links.contains(session.route)
                }) else { return }
            }
            confirm(session, compared: false)
        } else if old?.connecting == true && next.connecting != true {
            requested = nil
        }
    }

    private func validRequest(_ mib: Int, _ seconds: Int, _ workload: Workload, _ permissions: ComputeConsent) -> Bool {
        canRequest && workload.desktopRequestable && (workload.minimumMiB...MemoryBudget.protocolLimit).contains(mib) &&
        (1...600).contains(seconds) && permissions.allows(workload, adaptive: permissions.adaptive)
    }

    func manual(_ ip: String, port: UInt16, on link: String, mib: Int, seconds: Int,
                workload: Workload = .memory, permissions: ComputeConsent = ComputeConsent(), unlimited: Bool = false) {
        guard validRequest(mib, seconds, workload, permissions), port > 0, enabled.contains(where: { $0.id == link }),
              Self.numeric(ip, on: link) else { return }
        let command = AgentCommand(op: "manual", link: link, address: ip, port: port, id: UUID().uuidString,
                                   mib: mib, seconds: seconds,
                                   workload: workload, cpu: permissions.cpu, model: permissions.model,
                                   adaptive: permissions.adaptive, unlimited: unlimited ? true : nil)
        requested = command
        send(command)
    }

    func request(_ id: String, link: String, mib: Int, seconds: Int,
                 workload: Workload = .memory, permissions: ComputeConsent = ComputeConsent(), unlimited: Bool = false) {
        guard validRequest(mib, seconds, workload, permissions), let peer = peers.first(where: { $0.id == id }),
              canRequest(peer), enabled.contains(where: {
                  (link.isEmpty || link == $0.id) && peer.links.contains($0.id)
              }) else { return }
        let command = AgentCommand(op: "request", peer: id, link: link, id: UUID().uuidString, mib: mib, seconds: seconds,
                                   workload: workload, cpu: permissions.cpu, model: permissions.model,
                                   adaptive: permissions.adaptive, unlimited: unlimited ? true : nil)
        requested = command
        send(command)
    }

    private func validTime(_ session: Session) -> Bool {
        session.noTimeLimit || ProcessInfo.processInfo.systemUptime - lastSnapshotTime < Double(session.remaining)
    }

    private func consent(_ session: Session, compared: Bool) -> Bool {
        guard ready, !configuring, validTime(session), let snapshot, !session.id.isEmpty,
              [session.fingerprint, snapshot.fingerprint].allSatisfy({
                  $0.utf8.count == 64 && $0.allSatisfy(\.isHexDigit)
              }), session.known || compared,
              !snapshot.known.contains(where: { $0.blocked && $0.fingerprint == session.fingerprint }) else {
            return false
        }
        guard canApprove() else {
            message = "Unlock this Mac and bring the Ramo window to the front to continue."
            return false
        }
        return true
    }

    private func currentProvider(_ session: Session) -> Bool {
        providers.contains { session.matches($0) && validTime($0) }
    }

    func submitted(_ session: Session) -> Bool {
        guard let review = reviews[session.id] else { return false }
        return review.confirmed && review.session.matches(session)
    }

    func canConfirm(_ session: Session) -> Bool {
        guard let review = reviews[session.id], !review.confirmed else { return false }
        return session.workload.desktopRequestable && session.state == "verify" &&
            currentProvider(session) && review.session.matches(session)
    }

    func confirm(_ session: Session, compared: Bool) {
        guard canConfirm(session), let review = reviews[session.id],
              consent(session, compared: compared) else { return }
        reviews[session.id]?.confirmed = true
        send(AgentCommand(op: "confirm", id: session.id, workload: session.workload,
                          cpu: review.permissions.cpu, model: review.permissions.model, adaptive: session.adaptive))
    }

    func allow(_ session: Session, mib: Int, seconds: Int, compared: Bool,
               permissions: ComputeConsent = ComputeConsent(), remember: Bool = false, trust: Bool = false) {
        guard offering, !localRunActive, let snapshot, session.matches(pending),
              session.automatic != true, session.unlimited != true, !remember || canRemember(session),
              !trust || (remember && (session.requestedUnlimited != true || seconds == session.seconds)),
              permissions.allows(session.workload, adaptive: session.adaptive),
              mib >= session.workload.minimumMiB, mib <= min(snapshot.limit, session.mib, MemoryBudget.protocolLimit),
              seconds > 0, seconds <= min(600, session.seconds) else { return }
        if session.workload.usesMetalHelper, let issue = expertIssue {
            message = issue
            return
        }
        guard consent(session, compared: compared) else { return }
        guard budget.ceiling > 0 else {
            message = budget.pauseAdvice
            return
        }
        let available = availableMiB()
        guard available > 0 else {
            message = MemoryBudget.unavailable.pauseAdvice
            return
        }
        guard mib <= budget.ceiling, available >= mib + budget.reserveMiB else {
            message = "Free memory or reduce the grant. Keep \(Hardware.memory(budget.reserveMiB)) available for this Mac."
            return
        }
        send(AgentCommand(op: "allow", id: session.id, mib: mib, seconds: seconds, workload: session.workload,
                          cpu: permissions.cpu, model: permissions.model, adaptive: permissions.adaptive,
                          gpu: session.workload.usesMetalHelper ? permissions.gpu : nil,
                          remember: remember, trust: trust ? true : nil))
    }

    func canAccept(_ session: Session) -> Bool {
        guard ready, session.workload.desktopRequestable, session.state == "offer", currentProvider(session),
              let review = reviews[session.id] else { return false }
        return review.confirmed && review.covers(session)
    }

    func accept(_ session: Session) {
        guard canAccept(session), let review = reviews[session.id], consent(session, compared: true) else { return }
        send(AgentCommand(op: "accept", id: session.id, workload: session.workload,
                          cpu: review.permissions.cpu, model: review.permissions.model, adaptive: session.adaptive))
    }

    nonisolated static let defaultRepetitions = 3
    static let repetitionRange = 1...20

    func benchmarkRepetitions(for session: Session) -> Int {
        guard session.workload == .moe, let review = reviews[session.id], review.confirmed,
              review.covers(session) else { return Self.defaultRepetitions }
        return review.repetitions
    }

    func setBenchmarkRepetitions(_ count: Int, for session: Session) {
        guard Self.repetitionRange.contains(count), session.state == "active", session.workload == .moe,
              currentProvider(session), let review = reviews[session.id], review.confirmed,
              review.covers(session) else { return }
        reviews[session.id]?.repetitions = count
    }

    func reviewedProvider(_ session: Session) -> Bool {
        if session.clusterBorrow == true {
            // The desktop agent already pinned and verified this memory lease.
            // Recheck local trust and the selected scope on every action.
            guard ready, remembersSettings, !configuring, let cluster, currentProvider(session),
                  session.granted, session.workload == .memory, !session.adaptive, session.known,
                  session.caller == "desktop", session.reconnect == true, session.trusted == true,
                  session.requestedUnlimited == true, session.noTimeLimit,
                  trustedRequesters.contains(session.fingerprint) else { return false }
            return cluster.activeID.isEmpty || activeCluster?.members.contains(session.fingerprint) == true
        }
        guard let review = reviews[session.id] else { return false }
        return review.confirmed && Self.repetitionRange.contains(review.repetitions) && review.covers(session)
    }

    func test(_ session: Session) {
        guard session.state == "active", currentProvider(session), session.workload.desktopRequestable,
              reviewedProvider(session), consent(session, compared: true) else { return }
        let repetitions = session.workload == .moe ? reviews[session.id]?.repetitions : nil
        send(AgentCommand(op: "test", id: session.id, repetitions: repetitions))
    }

    func schedule(_ session: Session, goal: ScheduleGoal) {
        guard session.state == "active", session.workload == .moe, currentProvider(session),
              let review = reviews[session.id], review.confirmed, review.covers(session),
              review.permissions.allows(.moe, adaptive: session.adaptive),
              consent(session, compared: true) else { return }
        send(AgentCommand(op: "schedule", id: session.id, workload: .moe,
                          cpu: review.permissions.cpu, model: review.permissions.model,
                          adaptive: session.adaptive, goal: goal))
    }

    func close(_ session: Session) {
        guard session.matches(snapshot?.incoming) || providers.contains(where: { session.matches($0) }) else { return }
        send(AgentCommand(op: "close", id: session.id))
    }

    func reviewPending() {
        if pending != nil { review += 1 }
    }

    func decline(_ id: String) {
        guard let request = pending, request.id == id else { return }
        close(request)
    }

    func block(_ fingerprint: String) {
        guard !fingerprint.isEmpty, snapshot?.incoming?.fingerprint == fingerprint ||
                providers.contains(where: { $0.fingerprint == fingerprint }) ||
                snapshot?.known.contains(where: { $0.fingerprint == fingerprint }) == true else { return }
        send(AgentCommand(op: "block", fingerprint: fingerprint))
    }

    func forget(_ fingerprint: String) {
        guard snapshot?.known.contains(where: { $0.fingerprint == fingerprint }) == true else { return }
        send(AgentCommand(op: "forget", fingerprint: fingerprint))
    }

    func revokeAccess(_ fingerprint: String) {
        guard savedPermissions.contains(where: { $0.fingerprint == fingerprint }) else { return }
        send(AgentCommand(op: "revokeAccess", fingerprint: fingerprint))
    }

    func retryAccess() {
        guard snapshot?.retryAccess == true else { return }
        send(AgentCommand(op: "retryAccess"))
    }
}
