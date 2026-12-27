import Foundation

// Only value types cross the pipe. The agent owns identities, sockets and memory.
struct LinkInfo: Decodable, Identifiable {
    let id, title, address: String
    let enabled: Bool
    let port: Int
}

struct PeerInfo: Decodable, Identifiable {
    let id, name: String
    let links: [String]
    let available, compatible: Bool
}

struct DeviceInfo: Decodable, Identifiable {
    let fingerprint: String
    let blocked: Bool
    var id: String { fingerprint }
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

    var desktopRequestable: Bool { self == .memory || self == .moe }

    var minimumMiB: Int {
        switch self {
        case .memory, .blocks: 1
        case .moe: 16
        case .qwen: 384
        }
    }

    var title: String {
        switch self {
        case .memory: "Synthetic memory test"
        case .blocks: "Application data · SDK"
        case .moe: "Ramo Mini MoE v1"
        case .qwen: "Qwen3 · 4-bit MLX expert bank"
        }
    }

    var notificationTitle: String {
        switch self {
        case .memory: "Memory request"
        case .blocks: "Application data storage request"
        case .moe: "CPU benchmark request"
        case .qwen: "CPU and Metal GPU request"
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
        case .qwen: cpu && model && gpu && !self.adaptive && !adaptive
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

    var granted: Bool { state == "active" || state == "testing" }

    // Consent survives progress and countdown updates. Any change to the terms
    // also replaces the SwiftUI card, clearing its identity and permission checks.
    struct ReviewKey: Hashable {
        let id, state, fingerprint, peer, route: String
        let mib, seconds: Int
        let known, adaptive: Bool
        let workload: Workload
    }

    var reviewKey: ReviewKey {
        ReviewKey(id: id, state: state, fingerprint: fingerprint, peer: peer, route: route,
                  mib: mib, seconds: seconds, known: known, adaptive: adaptive, workload: workload)
    }

    func matches(_ other: Session?) -> Bool { reviewKey == other?.reviewKey }

    var notificationBody: String {
        let terms = "\(mib) MiB for \(seconds) seconds"
        switch workload {
        case .memory: return "A nearby computer requested \(terms)."
        case .blocks: return "An app wants to store application data on this Mac using \(terms)."
        case .moe:
            return adaptive ? "A synthetic CPU benchmark requests adaptive placement and \(terms)." :
                              "A synthetic CPU benchmark requests \(terms)."
        case .qwen:
            return "An app wants to run uploaded Qwen3 experts on this Mac using \(terms). Review before allowing."
        }
    }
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

    var idle: Bool { !browse && !offer && connecting != true && incoming == nil && outgoings.isEmpty }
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
    // Only a local Qwen approval carries a GPU decision and interpreter folder.
    var gpu: Bool?
    var environment: String?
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
