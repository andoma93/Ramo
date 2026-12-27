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

struct Session: Decodable, Identifiable {
    let id, state, fingerprint: String
    let known: Bool
    let mib, seconds, remaining, used, progress: Int
    let route, reason, result: String

    // A view or notification may still refer to the previous request.
    func matches(_ other: Session?) -> Bool {
        guard let other else { return false }
        return id == other.id && state == other.state && fingerprint == other.fingerprint &&
            known == other.known && mib == other.mib && seconds == other.seconds && route == other.route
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
    let incoming, outgoing: Session?

    var idle: Bool { !browse && !offer && connecting != true && incoming == nil && outgoing == nil }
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
