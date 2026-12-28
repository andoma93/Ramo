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
              value.processBudgetMib == MemoryBudget.benchmarkMiB, value.cacheMib == 2048, value.matched == 24,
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

extension MemoryBudget {
    static let benchmarkMiB = 4096

    // The local worker protects at least 2 GiB, even on a small computer
    // whose ordinary sharing reserve is lower.
    var benchmarkMemoryIssue: String? {
        guard availableMiB > 0, availableMiB <= totalMiB,
              pauseReason?.isEmpty != false || pauseReason == "reserve" else { return pauseAdvice }
        let reserve = max(2048, totalMiB / 8)
        let room = min(ceiling, availableMiB - reserve)
        guard room < Self.benchmarkMiB else { return nil }
        let missing = Self.benchmarkMiB - room
        return "Live memory is \(missing.formatted()) MiB short. Keep \(reserve.formatted()) MiB in reserve."
    }

    func benchmarkIssue(savedLimitMiB: Int) -> String? {
        let missing = Self.benchmarkMiB - max(0, savedLimitMiB)
        guard missing > 0 else { return benchmarkMemoryIssue }
        let limit = "Saved limit is \(missing.formatted()) MiB short. Set Sharing limit to at least 4,096 MiB and save."
        return [limit, benchmarkMemoryIssue].compactMap { $0 }.joined(separator: " ")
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
        guard let snapshot, snapshot.persistent, snapshot.fingerprint == fingerprint, snapshot.wholeBenchmark == nil,
              snapshot.incoming == nil, snapshot.outgoings.isEmpty, snapshot.connecting != true,
              snapshot.budget?.pauseReason != "pressure", let items = snapshot.clusterModels,
              !items.contains(where: \.busy) else { return false }
        let qwen = items.filter { $0.id == WholeBenchmarkReport.modelID }
        return qwen.count == 1 && eligible(qwen[0])
    }

    static func issue(_ model: DiscoveryModel, fingerprint: String) -> String? {
        if model.providingBenchmark { return "End peer benchmark access before starting a local run." }
        if model.pressure || model.snapshot?.budget?.pauseReason == "pressure" {
            return "macOS reports memory pressure. Wait for normal pressure before running this benchmark."
        }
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
        let mismatch = "native Qwen output did not match the public reference"
        if data == Data("\(mismatch)\n".utf8) {
            return "The generated tokens differed from the public references. No result was saved."
        }
        // The helper uses zero-based coordinates. Never display arbitrary process output.
        for order in 0..<2 {
            for group in 0..<3 where data == Data("\(mismatch) at order \(order) group \(group)\n".utf8) {
                return "Order \(order + 1), group \(group + 1) produced different tokens from the public references. No result was saved."
            }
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
    @State private var provide = false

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
            if !runner.running && runner.report == nil && !model.providingBenchmark {
                Picker("Benchmark mode", selection: $provide) {
                    Text("Run locally").tag(false)
                    Text("Allow a peer").tag(true)
                }
                .pickerStyle(.segmented).labelsHidden()
            }
            if model.providingBenchmark || provide {
                WholeBenchmarkProvider(model: model, fingerprint: fingerprint)
            } else if let report = runner.report {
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
                    if !provide && !model.providingBenchmark {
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
        }
        .fixedSize(horizontal: false, vertical: true)
        .onAppear { if model.providingBenchmark { provide = true } }
        .onDisappear { runner.cancel() }
    }
}

@MainActor
struct WholeBenchmarkStatus: View {
    @ObservedObject var model: DiscoveryModel

    var body: some View {
        if let snapshot = model.snapshot {
            HStack(spacing: 10) {
                Image(systemName: "desktopcomputer")
                    .foregroundStyle(Color.accentColor)
                VStack(alignment: .leading, spacing: 2) {
                    if let permit = snapshot.wholeBenchmark {
                        Text("Qwen3 benchmark · \(permit.fingerprint.prefix(8))…")
                            .fontWeight(.semibold)
                        Text(permit.orders == 2 ? "Ready · \(permit.status)" : permit.status)
                            .monospacedDigit().foregroundStyle(.secondary)
                    } else {
                        Text("Waiting for benchmark approval…")
                    }
                }
                Spacer(minLength: 4)
                Button("Revoke", role: .destructive) {
                    model.stopWholeBenchmark(fingerprint: snapshot.fingerprint)
                }
                .buttonStyle(.bordered)
                .accessibilityLabel("Revoke Qwen3 benchmark access")
            }
            .font(.callout)
        }
    }
}

@MainActor
private struct WholeBenchmarkProvider: View {
    @ObservedObject var model: DiscoveryModel
    let fingerprint: String
    @State private var selected = ""
    @State private var approvedKey: String?
    @State private var failed = false

    private var issue: String? { model.benchmarkIssue(fingerprint: fingerprint) }
    private var approved: Bool { !selected.isEmpty && selected == approvedKey }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if model.providingBenchmark {
                WholeBenchmarkStatus(model: model)
                if let permit = model.snapshot?.wholeBenchmark {
                    Fingerprint(title: "Approved requester", value: permit.fingerprint)
                    Text("Access stays active when you close this sheet. Revoke here or in the main window.")
                }
            } else {
                Picker("Trusted requester", selection: $selected) {
                    Text("Choose a fingerprint").tag("")
                    ForEach(model.benchmarkRequesters, id: \.self) { key in
                        Text(verbatim: "\(key.prefix(16))…\(key.suffix(12))").tag(key)
                    }
                }
                if !selected.isEmpty { Fingerprint(title: "Check against the requesting Mac", value: selected) }
            }
            Text("Only published benchmark IDs are accepted. This Mac runs Qwen3 on CPU and Metal with up to 4,096 MiB. Each of two orders has three groups of four public prompts.")
            Text("The peer receives verified public replies, timings, peak memory, reserve, headroom and KV cache size. It can identify a worker or memory stop and the first mismatched public prompt.")
                .foregroundStyle(.secondary)
            if !model.providingBenchmark {
                Text("Allow before the peer connects. Access ends after 10 minutes, both orders, revocation or disabling the model or offer. Existing trust stays unchanged.")
                    .foregroundStyle(.secondary)
                if let issue {
                    Text(issue).foregroundStyle(.orange)
                } else if failed {
                    Text("Check the selected requester and keep this sheet in front to approve.").foregroundStyle(.orange)
                }
                if let notice = model.snapshot?.notice, notice.hasPrefix("Qwen3 ") || notice.hasPrefix("The Qwen3 ") {
                    Text(verbatim: notice).fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled).foregroundStyle(.secondary)
                } else if issue == nil && !failed && !model.notice.isEmpty {
                    Text(verbatim: model.notice).lineLimit(2).foregroundStyle(.secondary)
                }
                Toggle("I approve only these public groups for this requester.",
                       isOn: Binding(get: { approved }, set: { approvedKey = $0 ? selected : nil }))
                    .toggleStyle(.checkbox)
                    .disabled(issue != nil || !model.benchmarkRequesters.contains(selected))
                HStack {
                    Spacer()
                    Button("Allow for 10 minutes") {
                        failed = !model.armWholeBenchmark(fingerprint: fingerprint, targetFingerprint: selected,
                                                          approved: approved)
                        approvedKey = nil
                        if !failed { selected = "" }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(issue != nil || !approved || !model.benchmarkRequesters.contains(selected))
                }
            }
        }
        .onChange(of: selected) { _, _ in approvedKey = nil; failed = false }
        .onChange(of: issue) { _, reason in if reason != nil { approvedKey = nil } }
        .onChange(of: model.benchmarkRequesters) { _, keys in
            if !keys.contains(selected) { selected = ""; approvedKey = nil }
        }
    }
}
