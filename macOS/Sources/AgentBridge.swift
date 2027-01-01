import Foundation

// Only value types cross the pipe. The agent owns identities, sockets and memory.
struct LinkInfo: Decodable, Identifiable {
    let id, title, address: String
    let enabled: Bool
    let port: Int
    var auto: Bool?
}

struct PeerInfo: Decodable, Identifiable {
    let id, name: String
    let links: [String]
    let available, compatible: Bool
    // The agent filters discovery metadata and determines protocol compatibility.
    // These optional hints never identify the computer or authorize a session.
    var appVersion, os, osVersion, protocolVersion: String?

    // Discovery hints only filter incompatible entries in the model picker.
    // The local agent verifies trust and the actual protocol before use.
    var canRunLargeModel: Bool {
        guard available, compatible, os == nil || os == "macOS" else { return false }
        if let version = osVersion, version.compare("15", options: .numeric) == .orderedAscending { return false }
        if let appVersion, appVersion.compare("0.34.0", options: .numeric) == .orderedAscending { return false }
        return true
    }

    func supportsLargeModel(_ id: String?) -> Bool {
        if os == "Linux" {
            guard available, compatible, let appVersion,
                  appVersion.compare("0.37.0", options: .numeric) != .orderedAscending else { return false }
            return id == nil || id == "deepseek-v2-lite-chat-bf16"
        }
        return canRunLargeModel
    }

    var softwareSummary: String {
        let app = appVersion.map { "Ramo \($0)" } ?? "App version unknown"
        let system = os.map { $0 + (osVersion.map { " \($0)" } ?? "") } ?? "OS unknown"
        return "\(app) · \(system)"
    }

    var protocolStatus: String {
        let version = protocolVersion.map { "Protocol v\($0)" } ?? "Protocol version unknown"
        return "\(version) · \(compatible ? "Compatible" : "Incompatible")"
    }
}

struct DeviceInfo: Decodable, Identifiable, Equatable {
    let fingerprint: String
    let blocked: Bool
    var access: DeviceAccess?
    var id: String { fingerprint }
    var trusted: Bool { !blocked && access?.trusted == true }
}

struct DeviceAccess: Decodable, Equatable {
    let workload: Workload
    let adaptive: Bool
    let mib, seconds: Int
    let link: String
    var trusted: Bool?

    func covers(_ session: Session) -> Bool {
        if trusted == true { return true }
        return session.unlimited != true && session.trusted != true &&
            workload == session.workload && adaptive == session.adaptive && link == session.route &&
            mib >= session.mib && seconds >= session.seconds
    }
}

struct MemoryBudget: Decodable, Equatable {
    static let protocolLimit = 65_536
    let availableMiB, totalMiB, lowMiB, recommendedMiB, maximumMiB, reserveMiB: Int
    var pauseReason: String?

    static let unavailable = Self(availableMiB: 0, totalMiB: 0, lowMiB: 0,
                                  recommendedMiB: 0, maximumMiB: 0, reserveMiB: 0)

    var ceiling: Int {
        guard pauseReason?.isEmpty != false, availableMiB > reserveMiB, totalMiB >= availableMiB,
              reserveMiB >= max(512, totalMiB / 8), maximumMiB > 0 else { return 0 }
        return min(maximumMiB, availableMiB - reserveMiB, Self.protocolLimit)
    }

    enum Risk { case unavailable, exceedsLimit, low, moderate, high }

    func risk(_ amount: Int) -> Risk {
        guard ceiling > 0 else { return .unavailable }
        guard amount > 0 && amount <= ceiling else { return .exceedsLimit }
        if amount > recommendedMiB { return .high }
        return amount <= lowMiB ? .low : .moderate
    }

    var pauseLabel: String {
        switch pauseReason {
        case "pressure": "Paused · Memory pressure"
        case "reserve": "Paused · Low memory"
        default: "Paused · No memory reading"
        }
    }

    var pauseAdvice: String {
        switch pauseReason {
        case "pressure":
            "macOS reports memory pressure. Wait for pressure to return to normal before sharing."
        case "reserve":
            "Sharing even 1 MiB would dip into this Mac’s \(Hardware.memory(reserveMiB)) reserve. Close unused apps to free memory."
        default:
            "Ramo cannot read available memory on this Mac. Sharing pauses until a valid reading arrives."
        }
    }

}

enum MemoryUnit: String {
    case mib = "MiB", gib = "GiB"

    func format(_ amount: Int) -> String {
        if self == .mib { return String(amount) }
        if amount.isMultiple(of: 1024) { return String(amount / 1024) }
        // Display the shortest decimal that parses back to the exact MiB quota.
        for scale in [10, 100, 1_000, 10_000] {
            let units = (amount * scale + 1023) / 1024
            if units * 1024 / scale == amount {
                return String(Double(units) / Double(scale))
            }
        }
        return String(Double(amount) / 1024)
    }

    // Keep the wire amount in whole MiB. Never round a user-entered limit up.
    func parse(_ text: String) -> Int? {
        guard !text.isEmpty, text.utf8.count <= 16 else { return nil }
        let digits = text.replacingOccurrences(of: ",", with: ".")
        guard digits.utf8.allSatisfy({ (48...57).contains($0) || (self == .gib && $0 == 46) }),
              let value = Double(digits) else { return nil }
        let amount = value * (self == .gib ? 1024 : 1)
        guard amount >= 1 && amount <= Double(MemoryBudget.protocolLimit) else { return nil }
        return Int(amount)
    }
}

struct Hardware: Decodable {
    let os, arch, cpu, gpu: String?
    let threads, totalMiB, availableMiB: Int?

    static func memory(_ mib: Int?) -> String {
        guard let mib, mib > 0 else { return "Unknown" }
        if mib.isMultiple(of: 1024) { return "\(mib / 1024) GiB" }
        return "\(mib.formatted()) MiB"
    }

    var system: String {
        switch os {
        case "darwin": "macOS"
        case "linux": "Linux"
        case "windows": "Windows"
        case nil, "": "Unknown"
        default: os ?? "Unknown"
        }
    }
}

struct LinkMetric: Decodable {
    let link: String
    let rttMs, p95Ms, mibPerSec: Double
    let samples: Int
    let selected: Bool
}

enum ScheduleGoal: String, CaseIterable, Encodable {
    case speed, capacity, throughput
}

enum Workload: String, Codable {
    case memory = ""
    case blocks
    case moe
    case qwen
    case stage
    case catalog

    var desktopRequestable: Bool { self == .memory || self == .moe }
    var usesMetalHelper: Bool { self == .qwen || self == .stage || self == .catalog }

    // The grant bounds the number of layers. The requester chooses the actual range.
    static let stageMinimums = [448, 768, 1120, 1440]

    static func maxStageLayers(mib: Int) -> Int {
        stageMinimums.prefix { $0 <= mib }.count
    }

    static func stageScope(mib: Int) -> String {
        switch maxStageLayers(mib: mib) {
        case 0: "Requires at least \(stageMinimums[0]) MiB"
        case 1: "One decoder layer"
        case let count: "Up to \(count) consecutive decoder layers"
        }
    }

    var minimumMiB: Int {
        switch self {
        case .memory, .blocks: 1
        case .moe: 16
        case .qwen, .catalog: 384
        case .stage: Self.stageMinimums[0]
        }
    }

    var title: String {
        switch self {
        case .memory: "Synthetic memory test"
        case .blocks: "Application data · SDK"
        case .moe: "Ramo Mini MoE v1"
        case .qwen: "Qwen3 · 4-bit expert bank"
        case .stage: "Qwen3 · Complete decoder layers"
        case .catalog: "Cluster model · Resident experts"
        }
    }

    var notificationTitle: String {
        switch self {
        case .memory: "Memory request"
        case .blocks: "Application data storage request"
        case .moe: "CPU benchmark request"
        case .qwen: "CPU and Metal GPU request"
        case .stage: "Qwen3 decoder request · CPU and Metal GPU"
        case .catalog: "Cluster model request · CPU and Metal GPU"
        }
    }
}

struct ComputeConsent: Equatable {
    var cpu = false
    var model = false
    var adaptive = false
    var gpu = false

    func allows(_ workload: Workload, adaptive: Bool) -> Bool {
        switch workload {
        case .memory, .blocks: self == ComputeConsent() && !adaptive
        case .moe: cpu && model && !gpu && self.adaptive == adaptive
        case .qwen, .stage: cpu && model && gpu && !self.adaptive && !adaptive
        case .catalog: false // No per-session approval can substitute for trust and local model access.
        }
    }
}

struct Session: Decodable, Identifiable {
    let id, state, fingerprint: String
    let known: Bool
    let mib, seconds, remaining, used, progress: Int
    let route, reason, result: String
    let workload: Workload
    let adaptive: Bool
    let peer: String
    var hardware: Hardware?
    var metrics: [LinkMetric]?
    var automatic: Bool?
    var workerRSSBytes: Int?
    var wholeJob: Bool?
    var requestedUnlimited: Bool?
    var trusted: Bool?
    var unlimited: Bool?
    var caller: String?
    var reconnect: Bool?
    var requestID: String?
    var clusterBorrow: Bool?

    // Older agents omit the caller hint. The authenticated fingerprint always
    // determines which permission applies, including for SDK requests.
    var canSaveCaller: Bool { caller == nil || caller == "desktop" || caller == "sdk" }

    var callerDescription: String? {
        switch caller {
        case "temporary":
            "Temporary identity · One-time approval only. Request again with a persistent Ramo identity to save access."
        case "sdk":
            "Ramo SDK · Integrated tools use the desktop fingerprint. Older clients may use a different fingerprint."
        case "desktop": "Ramo desktop · Saved app identity"
        case nil: nil
        default: "Unknown identity type · One-time approval only"
        }
    }

    var workerMemory: String? {
        guard granted, let bytes = workerRSSBytes, bytes > 0 else { return nil }
        return "Worker resident memory · \((Double(bytes) / 1_048_576).formatted(.number.precision(.fractionLength(1)))) MiB"
    }

    var granted: Bool { state == "active" || state == "testing" }
    var noTimeLimit: Bool { granted && unlimited == true }
    // An offer can propose an open-ended grant while its review still expires.
    var offersNoTimeLimit: Bool { state == "offer" && unlimited == true }

    // Consent survives progress and countdown updates. Any change to the terms
    // also replaces the SwiftUI card, clearing its identity and permission checks.
    struct ReviewKey: Hashable {
        let id, state, fingerprint, peer, route: String
        let caller, requestID: String?
        let reconnect, clusterBorrow: Bool
        let mib, seconds: Int
        let known, adaptive, automatic, requestedUnlimited, trusted, unlimited: Bool
        let workload: Workload
    }

    var reviewKey: ReviewKey {
        ReviewKey(id: id, state: state, fingerprint: fingerprint, peer: peer, route: route,
                  caller: caller, requestID: requestID, reconnect: reconnect == true, clusterBorrow: clusterBorrow == true,
                  mib: mib, seconds: seconds, known: known, adaptive: adaptive,
                  automatic: automatic == true, requestedUnlimited: requestedUnlimited == true,
                  trusted: trusted == true, unlimited: unlimited == true, workload: workload)
    }

    func matches(_ other: Session?) -> Bool { reviewKey == other?.reviewKey }

    var notificationBody: String {
        let terms = "\(mib) MiB for \(seconds) seconds" +
            (requestedUnlimited == true ? " or no time limit if trusted" : "")
        switch workload {
        case .memory: return "A nearby computer requested \(terms)."
        case .blocks: return "An app wants to store application data on this Mac using \(terms)."
        case .moe:
            return adaptive ? "A synthetic CPU benchmark requests adaptive placement and \(terms)." :
                              "A synthetic CPU benchmark requests \(terms)."
        case .qwen:
            return "A nearby app requests \(terms) to run Qwen3 experts with Ramo’s built-in Metal helper."
        case .catalog:
            return "A cluster model requires a trusted computer and permission for that model on this Mac."
        case .stage:
            return "\(Workload.stageScope(mib: mib)) · \(terms). Early hidden states can reveal input tokens."
        }
    }
}

struct OpenCodeStatus: Decodable, Equatable {
    let enabled, active: Bool
    let status: String
    var coder: Bool?
    var coderPeers: Int?
    var coderModel: String?
}

struct ClusterGeneration: Decodable, Equatable {
    let model, status, text: String
    var details: String?
    let running: Bool
    let tokens: Int
}

struct ClusterModel: Decodable, Identifiable, Equatable {
    let id: String
    let bytes: Int
    let enabled: Bool
    let state: String
    let done: Int
    // A launch-time size hint. Only the agent's ready state means verified.
    var filesPresent: Bool?

    var displayName: String {
        switch id {
        case "qwen3-30b-a3b-instruct-2507-8bit": "Qwen3 30B"
        case "deepseek-v2-lite-chat-bf16": "DeepSeek V2 Lite"
        default: title
        }
    }

    var large: Bool {
        id == "qwen3-30b-a3b-instruct-2507-8bit" || id == "deepseek-v2-lite-chat-bf16"
    }

    var title: String {
        switch id {
        case "qwen3-30b-a3b-instruct-2507-8bit": "Qwen3 30B A3B Instruct · 8-bit"
        case "deepseek-v2-lite-chat-bf16": "DeepSeek V2 Lite Chat · BF16"
        case "qwen3-30b-a3b-4bit": "Qwen3 30B A3B · 4-bit"
        case "deepseek-v2-lite-chat-4bit": "DeepSeek V2 Lite Chat · 4-bit"
        default: id
        }
    }

    var purpose: String? {
        switch id {
        case "qwen3-30b-a3b-instruct-2507-8bit": "Two-Mac generation · Preview"
        case "deepseek-v2-lite-chat-bf16": "Mac or Linux GPU · Preview"
        case "qwen3-30b-a3b-4bit": "Qwen3 inference"
        case "deepseek-v2-lite-chat-4bit": "Experimental expert computation only"
        default: nil
        }
    }

    var size: String {
        (Double(bytes) / 1_073_741_824).formatted(.number.precision(.fractionLength(1))) + " GiB"
    }
    var busy: Bool { state == "preparing" || state == "removing" }
    var status: String {
        switch state {
        case "idle":
            if filesPresent == true {
                enabled ? "On this Mac · Checks on first use" : "On this Mac · Off"
            } else {
                enabled ? "On demand" : "Off"
            }
        case "preparing": "Preparing"
        case "ready": enabled ? "Verified" : "Saved on disk"
        case "failed": "Stopped · Check storage and connection"
        case "removing": "Removing files"
        default: "Unavailable"
        }
    }
}

enum ClusterModelAction {
    case enable, enableAndPrepare, disable, prepare, importFolder, cancel, remove

    var operation: String {
        switch self {
        case .enableAndPrepare: "enableAndPrepare"
        case .enable, .disable: "setClusterModel"
        case .prepare: "prepareClusterModel"
        case .importFolder: "importClusterModel"
        case .cancel: "cancelClusterModel"
        case .remove: "removeClusterModel"
        }
    }
}

struct RemoteUpdateRequest: Decodable, Equatable {
    let id, fingerprint, state: String
}

enum ClusterRisk: String, CaseIterable {
    case low, medium, mediumHigh = "medium-high", high

    var title: String { rawValue.capitalized.replacingOccurrences(of: "-High", with: "-high") }
    var percent: Int {
        switch self {
        case .low: 40
        case .medium: 65
        case .mediumHigh: 85
        case .high: 100
        }
    }
}

struct ClusterGroup: Decodable, Equatable, Identifiable {
    let id, name: String
    let members: [String]
}

struct ClusterNode: Decodable, Identifiable {
    let fingerprint, name, peer: String
    let online: Bool
    let capacityMiB: Int
    let os: String
    let gpu: Bool
    var id: String { fingerprint }
    var title: String { name.isEmpty ? "Computer \(fingerprint.prefix(8))" : name }
    var details: String {
        guard online else { return "Offline" }
        return ["Online", os, gpu ? "GPU" : "", capacityMiB > 0 ? Hardware.memory(capacityMiB) : ""]
            .filter { !$0.isEmpty }.joined(separator: " · ")
    }
}

struct ClusterState: Decodable {
    let nodeName, risk: String
    let capacityMiB: Int
    let activeID: String
    let groups: [ClusterGroup]
    let nodes: [ClusterNode]
    let managed: Bool
}

struct Snapshot: Decodable {
    let alias, fingerprint: String
    let persistent, browse, offer: Bool
    let limit: Int
    let connecting: Bool?
    let links: [LinkInfo]
    let peers: [PeerInfo]
    let known: [DeviceInfo]
    let notice: String
    let incoming: Session?
    let outgoings: [Session]
    var hardware: Hardware?
    var budget: MemoryBudget?
    var configID: Int?
    var accessError: String?
    var retryAccess: Bool?
    // Absent on agents without the local SDK integration. A saved opt-in
    // alone does not mean that the agent is accepting requests.
    var sdkEnabled: Bool?
    var sdkActive: Bool?
    // Missing on older agents and temporary identities. Only the agent's
    // explicit true value can turn on diagnostics in the interface.
    var diagnosticsEnabled: Bool?
    var remoteUpdatesEnabled: Bool?
    var remoteUpdate: RemoteUpdateRequest?
    var clusterModels: [ClusterModel]?
    var generation: ClusterGeneration?
    var openCode: OpenCodeStatus?
    var cluster: ClusterState?

    // A network reset leaves an owner's independent local download running.
    // Keep Cancel reachable while still blocking update-driven relaunch.
    var networkIdle: Bool {
        generation?.running != true && !browse && !offer && connecting != true &&
            incoming == nil && outgoings.isEmpty && remoteUpdate == nil
    }

    var idle: Bool { networkIdle && clusterModels?.contains(where: \.busy) != true }
}

struct AgentCommand: Encodable {
    let op: String
    var browse: Bool?
    var offer: Bool?
    var links: [String]?
    var limit: Int?
    var peer: String?
    var link: String?
    var address: String?
    var port: UInt16?
    var id: String?
    var mib: Int?
    var seconds: Int?
    var fingerprint: String?
    var workload: Workload?
    var cpu: Bool?
    var model: Bool?
    var adaptive: Bool?
    var repetitions: Int?
    var goal: ScheduleGoal?
    // Only a local Qwen approval carries a GPU decision.
    var gpu: Bool?
    var remember: Bool?
    var trust: Bool?
    var unlimited: Bool?
    var configID: Int?
    var saveSettings: Bool?
    var sdkEnabled: Bool?
    var diagnosticsEnabled: Bool?
    var remoteUpdatesEnabled: Bool?
    var catalogID: String?
    var modelEnabled: Bool?
    var importFolder: String?
    var prompt: String?
    var openCodeEnabled: Bool?
    var nodeName, risk, clusterID, clusterName: String?
    var members: [String]?
}

@MainActor
protocol AgentConnection: AnyObject {
    func start(_ receive: @escaping @MainActor (Snapshot?) -> Void) throws
    func send(_ command: AgentCommand)
    func stop()
}

/// Receiving nil means the channel has failed. No launch, parse or I/O error
/// may leave the UI showing an actionable snapshot from an earlier connection.
@MainActor
final class AgentBridge: AgentConnection {
    // The provider accepts only the nested native helper in the app's bundle.
    // Recheck at approval. Starting the helper is the agent's responsibility.
    nonisolated static func hasExpertHelper(for executable: URL?) -> Bool {
        guard let directory = executable?.deletingLastPathComponent(), directory.isFileURL,
              directory.lastPathComponent == "MacOS",
              directory.deletingLastPathComponent().lastPathComponent == "Contents",
              directory.deletingLastPathComponent().deletingLastPathComponent().pathExtension == "app" else {
            return false
        }
        let contents = directory.deletingLastPathComponent().resolvingSymlinksInPath()
        let helper = contents.appendingPathComponent("Helpers/RamoExpert.app/Contents/MacOS/ramo-expert")
        guard helper.resolvingSymlinksInPath().path == helper.path,
              let values = try? helper.resourceValues(forKeys: [.isRegularFileKey]),
              values.isRegularFile == true else { return false }
        return FileManager.default.isExecutableFile(atPath: helper.path)
    }

    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let writer = DispatchQueue(label: "Ramo.CommandWriter")
    private var receiver: (@MainActor (Snapshot?) -> Void)?

    func start(_ receive: @escaping @MainActor (Snapshot?) -> Void) throws {
        guard let executable = Bundle.main.executableURL else { throw CocoaError(.fileNoSuchFile) }
        process.executableURL = executable.deletingLastPathComponent().appendingPathComponent("ramo-agent")
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        // A helper exit during a write should report a failed connection, not kill Ramo.
        guard fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
            throw CocoaError(.fileWriteUnknown)
        }
        try process.run()
        receiver = receive
        let stream = output.fileHandleForReading
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            var buffer = Data()
            let decoder = JSONDecoder()
            defer { DispatchQueue.main.async { [weak self] in self?.fail() } }
            do {
                // One POSIX read returns as soon as a partial line is available.
                // Waiting to fill a large Foundation read can stall an interactive pipe.
                var bytes = [UInt8](repeating: 0, count: 65536)
                while true {
                    let n = Darwin.read(stream.fileDescriptor, &bytes, bytes.count)
                    if n < 0 && errno == EINTR { continue }
                    guard n > 0 else { return }
                    buffer.append(contentsOf: bytes[..<n])
                    while let newline = buffer.firstIndex(of: 10) {
                        let value = try decoder.decode(Snapshot.self, from: buffer[..<newline])
                        buffer.removeSubrange(...newline)
                        DispatchQueue.main.async { [weak self] in self?.receiver?(value) }
                    }
                    guard buffer.count < 2 * 1024 * 1024 else { return }
                }
            } catch { return }
        }
    }

    func send(_ command: AgentCommand) {
        guard receiver != nil else { return }
        let stream = input.fileHandleForWriting
        writer.async { [weak self] in
            do {
                var line = try JSONEncoder().encode(command)
                line.append(10)
                try stream.write(contentsOf: line)
            } catch {
                DispatchQueue.main.async { [weak self] in self?.fail() }
            }
        }
    }

    private func fail() {
        let callback = receiver
        stop()
        callback?(nil)
    }

    func stop() {
        receiver = nil
        // EOF asks the agent to release both directions and its worker.
        let stream = input.fileHandleForWriting
        writer.async { try? stream.close() }
        let child = process
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
            if child.isRunning { child.terminate() }
        }
    }
}
