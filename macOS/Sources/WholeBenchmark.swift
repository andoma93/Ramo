import AppKit
import Combine
import Darwin
import SwiftUI

// Only the packaged public benchmark can produce a shareable report. Never
// forward the raw pipe contents, prompts, local identifiers or helper errors.
struct WholeBenchmarkReport: Codable {
    static let modelID = "qwen3-30b-a3b-4bit"
    static let revisionID = "d388dead1515f5e085ef7a0431dd8fadf0886c57"
    static let maxBytes = 16_384
    private static let kvSizes = [[18284544, 18874368, 18284544], [17596416, 17006592, 16023552]]

    struct Group: Codable {
        let kvBytes, peakBytes, firstTokenNs, elapsedNs: Int
    }
    struct Order: Codable {
        let order, reserveMib, headroomMib, minHeadroomMib, observedPeakBytes: Int
        let verifyNs, setupNs, closeNs, sessionNs: Int
        let released: Bool
        let groups: [Group]
    }
    let model, revision: String
    let processBudgetMib, cacheMib, matched: Int
    let orders: [Order]
    var totalNs: Int { orders.reduce(0) { $0 + $1.sessionNs } }

    var sanitizedJSON: String? {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = .sortedKeys
        guard let data = try? encoder.encode(self) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func parse(_ data: Data) -> Self? {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard data.count <= maxBytes, let value = try? decoder.decode(Self.self, from: data),
              value.model == modelID, value.revision == revisionID,
              value.processBudgetMib == 4096, value.cacheMib == 2048, value.matched == 24,
              value.orders.count == 2, let clean = value.sanitizedJSON,
              let original = try? JSONSerialization.jsonObject(with: data) as? NSDictionary,
              let expected = try? JSONSerialization.jsonObject(with: Data(clean.utf8)) as? NSDictionary,
              original == expected else { return nil }
        let limit = value.processBudgetMib * 1_048_576
        for (index, item) in value.orders.enumerated() {
            guard item.order == index, item.released, item.reserveMib >= 2048,
                  item.headroomMib >= value.processBudgetMib, (0...item.headroomMib).contains(item.minHeadroomMib),
                  (1...limit).contains(item.observedPeakBytes), (1...660_000_000_000).contains(item.sessionNs),
                  [item.verifyNs, item.setupNs, item.closeNs].allSatisfy({ (1...item.sessionNs).contains($0) }),
                  item.groups.count == 3 else { return nil }
            var sum = item.verifyNs + item.setupNs + item.closeNs
            for (i, group) in item.groups.enumerated() {
                guard group.kvBytes == kvSizes[index][i], (group.kvBytes...limit).contains(group.peakBytes),
                      group.firstTokenNs > 0, group.firstTokenNs <= group.elapsedNs,
                      group.elapsedNs <= item.sessionNs else { return nil }
                sum += group.elapsedNs
            }
            guard sum <= item.sessionNs else { return nil }
        }
        return value
    }
}

@MainActor
final class WholeBenchmark: ObservableObject {
    @Published private(set) var running = false
    @Published private(set) var stopping = false
    @Published private(set) var report: WholeBenchmarkReport?
    @Published private(set) var error: String?
    private var child: Process?
    private var monitors = Set<AnyCancellable>()
    private let foreground: @MainActor () -> Bool
    private let timeout: TimeInterval
    static let memoryIssue = "Not enough available memory. Free 4 GiB beyond the host reserve and try again."
    static let failure = "Benchmark incomplete. Verify Qwen3 again and check the bundled Metal helper."

    init(timeout: TimeInterval = 660, foreground: @escaping @MainActor () -> Bool = { MacSafety.canApproveFromSheet }) {
        self.timeout = min(660, max(0, timeout))
        self.foreground = foreground
    }

    static func eligible(_ item: ClusterModel) -> Bool {
        item.id == WholeBenchmarkReport.modelID && item.enabled && item.state == "ready" && item.bytes > 0
    }

    static func permitted(_ snapshot: Snapshot?, fingerprint: String) -> Bool {
        guard let snapshot, snapshot.persistent, snapshot.fingerprint == fingerprint,
              snapshot.incoming == nil, snapshot.outgoings.isEmpty, snapshot.connecting != true,
              snapshot.budget?.pauseReason != "pressure", let items = snapshot.clusterModels,
              !items.contains(where: \.busy) else { return false }
        let qwen = items.filter { $0.id == WholeBenchmarkReport.modelID }
        return qwen.count == 1 && eligible(qwen[0])
    }

    static func issue(_ model: DiscoveryModel, fingerprint: String) -> String? {
        if model.pressure || model.snapshot?.budget?.pauseReason == "pressure" { return memoryIssue }
        guard model.ready, !model.configuring, !model.localRunActive, permitted(model.snapshot, fingerprint: fingerprint)
        else { return "Keep Qwen3 enabled and verified. Finish any active sessions or model transfers first." }
        return model.expertIssue
    }

    private static var bundledAgent: URL? {
        guard let dir = Bundle.main.executableURL?.deletingLastPathComponent().resolvingSymlinksInPath(),
              dir.lastPathComponent == "MacOS", dir.deletingLastPathComponent().lastPathComponent == "Contents",
              dir.deletingLastPathComponent().deletingLastPathComponent().pathExtension == "app" else { return nil }
        let url = dir.appendingPathComponent("ramo-agent")
        guard url.resolvingSymlinksInPath().path == url.path,
              (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
              FileManager.default.isExecutableFile(atPath: url.path) else { return nil }
        return url
    }

    func start(_ model: DiscoveryModel, fingerprint: String) {
        guard !running else { return }
        report = nil
        error = Self.issue(model, fingerprint: fingerprint)
        guard error == nil else { return }
        guard foreground() else { error = "Keep the Ramo window in front to start."; return }
        guard let agent = Self.bundledAgent else { error = Self.failure; return }
        let process = Process(), pipe = Pipe()
        process.executableURL = agent
        process.arguments = ["--benchmark-qwen", "--allow-public-prompts"]
        process.environment = ["HOME": FileManager.default.homeDirectoryForCurrentUser.path]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = pipe.fileHandleForWriting
        process.standardError = pipe.fileHandleForWriting
        do { try process.run() } catch { self.error = Self.failure; return }
        try? pipe.fileHandleForWriting.close()
        child = process
        running = true
        model.setLocalRunActive(true)
        model.$snapshot.dropFirst().sink { [weak self] value in
            if !Self.permitted(value, fingerprint: fingerprint) {
                self?.cancel(value?.budget?.pauseReason == "pressure" ? Self.memoryIssue : "The session or model changed.")
            }
        }.store(in: &monitors)
        model.$pressure.dropFirst().sink { [weak self] high in
            if high { self?.cancel(Self.memoryIssue) }
        }.store(in: &monitors)
        NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)
            .sink { [weak self] _ in self?.cancel() }.store(in: &monitors)
        DispatchQueue.main.asyncAfter(deadline: .now()+timeout) { [weak self, weak process] in
            guard let self, let process, self.child === process else { return }
            self.cancel("The benchmark timed out.")
        }
        // Keep ownership of the local run until the agent has reaped its helper.
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            let data = Self.read(pipe.fileHandleForReading)
            process.waitUntilExit()
            DispatchQueue.main.async {
                guard self.child === process else { return }
                if !self.stopping {
                    if process.terminationStatus == 0, let data, let valid = WholeBenchmarkReport.parse(data) {
                        self.report = valid
                    } else {
                        self.error = Self.diagnostic(data)
                    }
                }
                self.monitors.removeAll()
                self.child = nil
                self.running = false
                self.stopping = false
                model.setLocalRunActive(false)
            }
        }
    }

    nonisolated static func read(_ reader: FileHandle) -> Data? {
        defer { try? reader.close() }
        var result = Data()
        do {
            while let part = try reader.read(upToCount: WholeBenchmarkReport.maxBytes + 1 - result.count),
                  !part.isEmpty {
                result.append(part)
                guard result.count <= WholeBenchmarkReport.maxBytes else { return nil }
            }
        } catch { return nil }
        return result
    }

    static func diagnostic(_ data: Data?) -> String {
        if data == Data("insufficient memory for the native Qwen worker\n".utf8) { return memoryIssue }
        if data == Data("native Qwen output did not match the public reference\n".utf8) {
            return "The generated tokens differed from the public references. No result was saved."
        }
        return failure
    }

    func cancel(_ reason: String = "Benchmark cancelled.") {
        guard let process = child, !stopping else { return }
        stopping = true
        error = reason
        if process.isRunning { process.terminate() }
        DispatchQueue.main.asyncAfter(deadline: .now()+3) { [weak self, weak process] in
            if let process, self?.child === process, process.isRunning, process.processIdentifier > 0 {
                _ = Darwin.kill(process.processIdentifier, SIGKILL)
            }
        }
    }
}

@MainActor
struct WholeBenchmarkPane: View {
    @ObservedObject var model: DiscoveryModel
    let fingerprint: String
    let back: () -> Void
    @StateObject private var runner = WholeBenchmark()
    @State private var copied = false

    private func seconds(_ ns: Int) -> String {
        (Double(ns) / 1e9).formatted(.number.precision(.fractionLength(2))) + " s"
    }

    private func memory(_ bytes: Int) -> String {
        (Double(bytes) / 1_048_576).formatted(.number.precision(.fractionLength(1))) + " MiB"
    }

    private func orderCard(_ item: WholeBenchmarkReport.Order) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Order \(item.order + 1)").fontWeight(.semibold)
                Spacer()
                Text("\(seconds(item.sessionNs)) including \(seconds(item.verifyNs)) to verify files")
            }
            Text("Available after reserve · \(item.headroomMib) MiB at start · \(item.minHeadroomMib) MiB minimum")
                .foregroundStyle(.secondary)
            ForEach(item.groups.indices, id: \.self) { i in
                let group = item.groups[i]
                HStack {
                    Text("Group \(i+1)")
                    Spacer()
                    Text(seconds(group.elapsedNs))
                    Spacer()
                    Text("\(memory(group.peakBytes)) peak · \(memory(group.kvBytes)) KV")
                }
            }
        }
        .font(.callout).monospacedDigit()
        .padding(12).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("Qwen3 benchmark", systemImage: "speedometer")
                .font(.system(.title2, design: .rounded).bold())
            if let report = runner.report {
                Label("24 of 24 replies matched · \(seconds(report.totalNs)) total", systemImage: "checkmark.circle.fill")
                    .fontWeight(.medium).foregroundStyle(.green)
                ForEach(report.orders, id: \.order) { item in orderCard(item) }
                Text("Each group includes four replies. Total time includes both file checks, startup and shutdown.")
                    .font(.callout).foregroundStyle(.secondary)
            } else {
                Text("Run 24 public prompts on this Mac with the CPU and Metal GPU. Ramo checks each 32-token reply against its reference.")
                Text("Uses the verified local files offline. This test runs two orders of three groups and requires 4 GiB beyond the host reserve. Allow up to 11 minutes.")
                    .foregroundStyle(.secondary)
                if runner.running {
                    HStack {
                        ProgressView().controlSize(.small)
                        Text(runner.stopping ? "Releasing memory…" : "Verifying files and running both orders…")
                    }
                } else if let issue = runner.error ?? WholeBenchmark.issue(model, fingerprint: fingerprint) {
                    Text(issue).foregroundStyle(.orange)
                }
            }
            Divider()
            HStack {
                if runner.running {
                    Spacer()
                    Button("Cancel benchmark") { runner.cancel() }
                        .keyboardShortcut(.cancelAction).disabled(runner.stopping)
                } else {
                    Button("Back to models", action: back).keyboardShortcut(.cancelAction)
                    Spacer()
                    if let json = runner.report?.sanitizedJSON {
                        Button(copied ? "Copied" : "Copy report JSON") {
                            NSPasteboard.general.clearContents()
                            copied = NSPasteboard.general.setString(json, forType: .string)
                        }
                    } else {
                        Button("Run 24 public prompts") { runner.start(model, fingerprint: fingerprint) }
                            .buttonStyle(.borderedProminent)
                            .disabled(WholeBenchmark.issue(model, fingerprint: fingerprint) != nil)
                    }
                }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .onDisappear { runner.cancel() }
    }
}
