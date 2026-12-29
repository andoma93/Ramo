import SwiftUI

// This report is a projection of the app's latest snapshot. It never contacts
// a peer, samples a process or treats a discovered computer as a connection.
struct ClusterReport {
    static let mebibyte = 1_048_576

    struct Connection: Identifiable {
        let session: Session
        let sharing: Bool
        var id: String { (sharing ? "in-" : "out-") + session.id }
        var direction: String { sharing ? "Sharing" : "Borrowing" }
        var symbol: String { sharing ? "arrow.up.right" : "arrow.down.left" }

        // A compute budget has no allocation counter. A Metal grant reports
        // reserved weight bytes, separate from the local worker's sampled RSS.
        var allocation: Int? {
            guard session.workload != .moe, session.used >= 0,
                  session.used <= session.mib * ClusterReport.mebibyte else { return nil }
            return session.used
        }

        var measurements: [LinkMetric] {
            (session.metrics ?? []).filter {
                !$0.link.isEmpty && $0.samples > 0 && $0.rttMs >= 0 && $0.p95Ms >= $0.rttMs && $0.mibPerSec > 0
            }
        }
    }

    struct Totals {
        var grantedMiB = 0
        var trackedMiB = 0
        var allocatedBytes = 0

        var fraction: Double? {
            guard trackedMiB > 0 else { return nil }
            return Double(allocatedBytes) / Double(trackedMiB * ClusterReport.mebibyte)
        }

        mutating func add(_ connection: Connection) {
            grantedMiB += connection.session.mib
            if let bytes = connection.allocation {
                trackedMiB += connection.session.mib
                allocatedBytes += bytes
            }
        }
    }

    private(set) var connections: [Connection] = []
    private(set) var borrowing = Totals()
    private(set) var sharing = Totals()
    private(set) var setupCount = 0
    private(set) var storageCount = 0
    private(set) var cpuCount = 0
    private(set) var metalCount = 0
    var peerCount: Int { Set(connections.map(\.session.fingerprint).filter { !$0.isEmpty }).count }

    init(snapshot: Snapshot?) {
        guard let snapshot else { return }
        if snapshot.connecting == true { setupCount += 1 }
        if let incoming = snapshot.incoming { record(incoming, sharing: true) }
        for session in snapshot.outgoings { record(session, sharing: false) }
    }

    private mutating func record(_ session: Session, sharing: Bool) {
        guard session.remaining > 0 || session.noTimeLimit else { return }
        guard session.granted else {
            setupCount += 1
            return
        }
        guard (session.workload.minimumMiB...MemoryBudget.protocolLimit).contains(session.mib) else { return }
        let connection = Connection(session: session, sharing: sharing)
        connections.append(connection)
        if sharing { self.sharing.add(connection) } else { borrowing.add(connection) }
        switch session.workload {
        case .memory, .blocks: storageCount += 1
        case .moe: cpuCount += 1
        case .stage, .qwen, .catalog: metalCount += 1
        }
    }

    static func bytes(_ value: Int) -> String {
        if value == 0 { return "0 MiB" }
        if value < 1024 { return "\(value) B" }
        if value < mebibyte { return "\((Double(value) / 1024).formatted(.number.precision(.fractionLength(0...1)))) KiB" }
        if value.isMultiple(of: mebibyte) { return Hardware.memory(value / mebibyte) }
        return "\((Double(value) / Double(mebibyte)).formatted(.number.precision(.fractionLength(0...1)))) MiB"
    }
}

@MainActor
struct ClusterDashboard: View {
    @ObservedObject var model: DiscoveryModel
    let openSession: (Session?) -> Void
    @Environment(\.colorScheme) private var scheme
    private var accent: Color { scheme == .dark ? RamoStyle.mint : RamoStyle.teal }
    private var ink: Color { scheme == .dark ? .primary : RamoStyle.pine }
    private var heading: Font { .system(.headline, design: .rounded, weight: .semibold) }

    var body: some View {
        let report = ClusterReport(snapshot: model.snapshot)
        VStack(alignment: .leading, spacing: 18) {
            if model.ready {
                if report.connections.isEmpty {
                    idleActivity(report)
                } else {
                    overview(report)
                    connections(report)
                }
                DisclosureGroup("This Mac’s hardware") {
                    localResources.padding(.top, 8)
                }
                Text("Only this app’s sessions are shown. Separate SDK connections are excluded.")
                    .font(.callout).foregroundStyle(.secondary)
            } else {
                Label(model.pressure ? "Sharing paused for memory pressure" : "Waiting for a live snapshot",
                      systemImage: "pause.circle")
                    .font(heading).foregroundStyle(ink)
                Text("Session and memory figures will appear when the local agent is ready.")
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func idleActivity(_ report: ClusterReport) -> some View {
        let waiting = report.setupCount > 0
        let generating = model.snapshot?.generation?.running == true
        return VStack(spacing: 12) {
            Image(systemName: waiting ? "hourglass" : "waveform.path.ecg")
                .font(.system(size: 24, weight: .medium)).foregroundStyle(accent)
                .frame(width: 50, height: 50).background(accent.opacity(0.1), in: Circle())
                .accessibilityHidden(true)
            Text(waiting ? "Connection pending" : generating ? "Generating on two computers" : "No active sessions")
                .font(RamoStyle.title).foregroundStyle(ink).accessibilityAddTraits(.isHeader)
            Text(waiting ? "Check the connection request on the home screen." :
                 generating ? "Open View progress above to follow your question." :
                 "Memory use and connection speeds appear here during a session.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center)
            Button(waiting ? "Review connections" : "Show nearby computers") { openSession(nil) }
                .controlSize(.large).padding(.top, 4)
        }
        .padding(24).frame(maxWidth: .infinity)
        .background(accent.opacity(0.045), in: RoundedRectangle(cornerRadius: 16))
    }

    private func overview(_ report: ClusterReport) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 18) {
                grant("Borrowed RAM", symbol: "arrow.down.left", report.borrowing)
                grant("Shared RAM", symbol: "arrow.up.right", report.sharing)
            }
            Rectangle().fill(.white.opacity(0.16)).frame(height: 1)
            HStack(spacing: 10) {
                workload("Memory", icon: "memorychip", count: report.storageCount)
                workload("CPU", icon: "cpu", count: report.cpuCount)
                workload("Metal", icon: "square.stack.3d.up", count: report.metalCount)
            }
            if report.sharing.trackedMiB > 0 || report.borrowing.trackedMiB > 0 {
                Text("Usage includes allocated blocks and reserved weights. CPU sessions don’t report usage.")
                    .font(.callout).foregroundStyle(.white.opacity(0.78))
            }
        }
        .monospacedDigit().foregroundStyle(.white).padding(18)
        .background(LinearGradient(colors: [RamoStyle.pine, Color(red: 0.06, green: 0.30, blue: 0.25)],
                                   startPoint: .topLeading, endPoint: .bottomTrailing),
                    in: RoundedRectangle(cornerRadius: 16))
    }

    private func grant(_ label: String, symbol: String, _ totals: ClusterReport.Totals) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Label(label, systemImage: symbol).font(heading).foregroundStyle(RamoStyle.mint)
            Text(totals.grantedMiB == 0 ? "0 MiB" : Hardware.memory(totals.grantedMiB))
                .font(RamoStyle.heading).lineLimit(1).minimumScaleFactor(0.75)
            bar(totals.fraction ?? 0, color: RamoStyle.mint, track: .white.opacity(0.16))
            Group {
                if let fraction = totals.fraction {
                    let percent = fraction.formatted(.percent.precision(.fractionLength(0...1)))
                    let denominator = totals.trackedMiB == totals.grantedMiB ? "" :
                        " of \(Hardware.memory(totals.trackedMiB)) tracked"
                    Text("\(ClusterReport.bytes(totals.allocatedBytes))\(denominator) · \(percent) occupied")
                } else {
                    Text(totals.grantedMiB == 0 ? "No active grants" : "Occupancy unavailable")
                }
            }
            .font(.callout).foregroundStyle(.white.opacity(0.85))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    private func bar(_ fraction: Double, color: Color, track: Color) -> some View {
        GeometryReader { area in
            Capsule().fill(track)
                .overlay(alignment: .leading) {
                    if fraction > 0 {
                        Capsule().fill(color).frame(width: area.size.width * min(1, fraction))
                    }
                }
        }
        .frame(height: 6).accessibilityHidden(true)
    }

    private func workload(_ name: String, icon: String, count: Int) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon).foregroundStyle(RamoStyle.mint)
            Text(name).font(.callout)
            Text("\(count)").font(heading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(name) sessions").accessibilityValue("\(count)")
    }

    private var localResources: some View {
        let hardware = model.snapshot?.hardware
        let total = hardware?.totalMiB ?? model.budget.totalMiB
        let available = model.budget.availableMiB
        let threads = hardware?.threads ?? 0
        return VStack(alignment: .leading, spacing: 9) {
            HStack(alignment: .top, spacing: 14) {
                resource("RAM", icon: "memorychip", value: Hardware.memory(total),
                         detail: available > 0 ? "\(Hardware.memory(available)) available" : "Availability unknown")
                resource("CPU", icon: "cpu", value: threads > 0 ? "\(threads) logical cores" : "Unknown",
                         detail: hardware?.cpu ?? "Model unknown")
                resource("GPU", icon: "square.stack.3d.up", value: model.hasMetal ? "Metal available" : "Metal unavailable",
                         detail: model.metalName ?? hardware?.gpu ?? "Device unknown")
            }
            if model.budget.ceiling == 0 {
                Label(model.budget.pauseLabel, systemImage: "pause.circle")
                    .font(.callout.weight(.medium)).foregroundStyle(.orange)
            }
            Text("CPU and GPU load isn’t reported. Peer RAM shows Ramo grants only.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .padding(14).background(accent.opacity(0.055), in: RoundedRectangle(cornerRadius: 13))
    }

    private func resource(_ label: String, icon: String, value: String, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Label(label, systemImage: icon).font(.callout.weight(.medium)).foregroundStyle(accent)
            Text(value).fontWeight(.semibold)
            Text(detail.isEmpty ? "Unknown" : detail).font(.callout).foregroundStyle(.secondary)
        }
        .monospacedDigit().frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    private func connections(_ report: ClusterReport) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Connections").font(heading).foregroundStyle(ink).accessibilityAddTraits(.isHeader)
                Spacer()
                if report.setupCount > 0 {
                    Button { openSession(nil) } label: {
                        Label("\(report.setupCount) pending", systemImage: "arrow.right.circle")
                    }
                    .buttonStyle(.plain).foregroundStyle(accent)
                    .help("Review pending connections on the home screen")
                }
            }
            ForEach(report.connections) { connection in
                connectionRow(connection)
            }
        }
    }

    private func connectionRow(_ connection: ClusterReport.Connection) -> some View {
        let session = connection.session
        let requester = model.node(session.fingerprint)?.title ?? "Requester"
        let name = connection.sharing ? "\(requester) · \(session.fingerprint.prefix(8))" : model.providerName(session)
        let timing = session.noTimeLimit ? "No time limit" : "\(session.remaining) sec left"
        return VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 10) {
                Image(systemName: connection.symbol).font(heading).foregroundStyle(accent)
                    .frame(width: 34, height: 34).background(accent.opacity(0.1), in: Circle())
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text(verbatim: name).font(heading).foregroundStyle(ink).lineLimit(2)
                    Text("\(connection.direction) · \(Hardware.memory(session.mib)) · \(timing)")
                        .font(.callout).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                Button("Manage") { openSession(session) }.help("Open this session on the home screen")
                    .accessibilityLabel("Manage session with \(name)")
            }
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(session.workload.title).fontWeight(.medium)
                Spacer(minLength: 0)
                if let amount = connection.allocation {
                    Text("\(ClusterReport.bytes(amount)) \(session.workload.usesMetalHelper ? "in weights" : "allocated")")
                } else if session.workload == .moe {
                    Text(session.adaptive ? "Adaptive placement" : "Fixed placement")
                }
            }
            if session.state == "testing" {
                if (1...100).contains(session.progress) {
                    Text("Test in progress · \(session.progress)%")
                    bar(Double(session.progress) / 100, color: accent, track: accent.opacity(0.15))
                } else {
                    Label("Test in progress", systemImage: "timer")
                }
            }
            DisclosureGroup("Details · \(model.label(session.route))") {
                diagnostics(connection).padding(.top, 6)
            }
        }
        .monospacedDigit().font(.callout).padding(14)
        .background(accent.opacity(0.025), in: RoundedRectangle(cornerRadius: 13))
        .overlay(RoundedRectangle(cornerRadius: 13).stroke(accent.opacity(0.2)))
    }

    private func diagnostics(_ connection: ClusterReport.Connection) -> some View {
        let session = connection.session
        let metrics = connection.measurements
        return VStack(alignment: .leading, spacing: 9) {
            if connection.sharing, let rss = session.workerMemory {
                Text(rss).foregroundStyle(.secondary)
                    .help("Sampled on this Mac. Includes process overhead and can differ from reserved bytes.")
            }
            if let profile = session.hardware {
                let cpu = profile.threads.flatMap { $0 > 0 ? "\($0) logical cores" : nil }
                let description = [profile.system, profile.arch, cpu].compactMap { $0 }.joined(separator: " · ")
                Text("Peer · \(description)").foregroundStyle(.secondary)
            }
            if metrics.isEmpty {
                Label("No route measurements", systemImage: "arrow.left.arrow.right")
                    .foregroundStyle(.secondary)
            } else {
                ForEach(metrics.indices, id: \.self) { index in
                    route(metrics[index])
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func route(_ metric: LinkMetric) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Label((metric.selected ? "Selected · " : "") + model.label(metric.link),
                      systemImage: metric.selected ? "checkmark.circle" : "network")
                    .foregroundStyle(accent).fontWeight(.medium)
                Spacer()
                Text("\(metric.mibPerSec, specifier: "%.1f") MiB/s combined")
            }
            Text("Measured RTT · \(metric.rttMs, specifier: "%.2f") ms median · \(metric.p95Ms, specifier: "%.2f") ms p95 · \(metric.samples) samples")
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}
