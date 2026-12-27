import AppKit
import SwiftUI

struct HardwareRows: View {
    let hardware: Hardware
    let local: Bool

    private func row(_ label: String, _ value: String?) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(label).foregroundStyle(.secondary)
            Spacer(minLength: 0)
            Text(verbatim: value.flatMap { $0.isEmpty ? nil : $0 } ?? "Unknown")
                .multilineTextAlignment(.trailing).textSelection(.enabled)
        }
        .accessibilityElement(children: .combine)
    }

    var body: some View {
        VStack(spacing: 7) {
            row("System", hardware.system)
            row("Architecture", hardware.arch)
            if local { row("CPU", hardware.cpu) }
            row("Logical CPUs", hardware.threads.flatMap { $0 > 0 ? String($0) : nil })
            row(local ? "System memory" : "Memory tier", Hardware.memory(hardware.totalMiB))
            if local || hardware.availableMiB != nil {
                row("Available memory", Hardware.memory(hardware.availableMiB))
            }
            if local { row("GPU", hardware.gpu) }
        }
        .font(.callout).monospacedDigit()
    }
}

@MainActor
private struct MeasuredLinks: View {
    let model: DiscoveryModel
    let metrics: [LinkMetric]

    var body: some View {
        DisclosureGroup("Measured links") {
            VStack(alignment: .leading, spacing: 10) {
                ForEach(metrics.indices, id: \.self) { index in
                    let metric = metrics[index]
                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text(verbatim: model.label(metric.link)).fontWeight(.medium)
                            if metric.selected {
                                Label("Selected", systemImage: "checkmark.circle.fill").foregroundStyle(.teal)
                            }
                            Spacer()
                            Text("\(metric.samples) samples").foregroundStyle(.secondary)
                        }
                        Text("RTT · \(metric.rttMs, specifier: "%.2f") ms median · \(metric.p95Ms, specifier: "%.2f") ms p95")
                        Text("\(metric.mibPerSec, specifier: "%.1f") MiB/s combined in both directions")
                    }
                    .accessibilityElement(children: .combine)
                }
            }
            .font(.callout).monospacedDigit().textSelection(.enabled).padding(.top, 6)
        }
    }
}

private struct Fingerprint: View {
    let title: String
    let value: String

    private var grouped: String {
        let chunks = stride(from: 0, to: value.count, by: 4).map { String(value.dropFirst($0).prefix(4)) }
        return chunks.prefix(8).joined(separator: " ") + "\n" + chunks.dropFirst(8).joined(separator: " ")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.callout.weight(.medium)).foregroundStyle(.secondary)
            Text(verbatim: grouped).font(.system(.body, design: .monospaced))
                .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("\(title) fingerprint"))
        .accessibilityValue(Text(verbatim: grouped))
    }
}

private struct Limits: View {
    @Binding var mib: String
    @Binding var seconds: String
    let minMiB, maxMiB, maxSeconds: Int

    var body: some View {
        HStack(spacing: 8) {
            Text("Memory")
            TextField("MiB", text: $mib).frame(width: 60).accessibilityLabel("Memory in MiB")
            Text("MiB")
            Spacer()
            Text("Duration")
            TextField("Seconds", text: $seconds).frame(width: 60).accessibilityLabel("Duration in seconds")
            Text("sec")
        }
        Text(maxMiB < minMiB ? "This workload exceeds your sharing limit." :
                "\(minMiB)–\(maxMiB) MiB for up to \(maxSeconds) seconds.")
            .font(.callout).foregroundStyle(.secondary)
    }
}

private extension String {
    func within(_ maximum: Int, minimum: Int = 1) -> Int? {
        guard utf8.allSatisfy({ (48...57).contains($0) }), let n = Int(self), n >= minimum, n <= maximum else { return nil }
        return n
    }
}

private struct ComputeChecks: View {
    @Binding var permissions: ComputeConsent
    let requester: Bool
    let adaptive: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Toggle(requester ? "Use CPU time on this Mac and the provider" : "Allow CPU use on this Mac", isOn: $permissions.cpu)
            Toggle("Run Ramo Mini MoE v1 with synthetic inputs", isOn: $permissions.model)
            if requester || adaptive {
                Toggle(requester ? "Allow adaptive placement (optional)" : "Allow adaptive placement",
                       isOn: $permissions.adaptive)
            }
            Text(requester ? "Adaptive placement can move work between the two CPUs. GPU access is disabled." :
                    (adaptive ? "This request requires moving work between CPUs. Decline to keep it off. GPU access is disabled." :
                                "Only the built-in model runs. GPU access is disabled."))
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .toggleStyle(.checkbox)
    }
}

@MainActor
private struct QwenChecks: View {
    @ObservedObject var model: DiscoveryModel
    let session: Session
    @Binding var environment: URL?
    @Binding var permissions: ComputeConsent
    @State private var chooser: NSOpenPanel?
    @State private var invalidFolder = false

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("Select a trusted local Python environment with Ramo SDK 0.7.0 and MLX. The folder path stays on this Mac.")
                .font(.callout).foregroundStyle(.secondary)
            HStack {
                Button("Choose environment…", action: choose)
                if let environment {
                    Text(verbatim: environment.lastPathComponent).lineLimit(1).truncationMode(.middle)
                        .help(environment.path)
                }
            }
            if invalidFolder {
                Text("Choose a local folder with pyvenv.cfg and executable bin/python.")
                    .font(.callout).foregroundStyle(.orange)
            }
            VStack(alignment: .leading, spacing: 8) {
                Toggle("Run uploaded Qwen3 4-bit MLX experts", isOn: $permissions.model)
                HStack(spacing: 20) {
                    Toggle("Allow CPU", isOn: $permissions.cpu)
                    Toggle("Allow Metal GPU", isOn: $permissions.gpu)
                }
            }
            .toggleStyle(.checkbox).disabled(environment == nil)
        }
        .disabled(!session.matches(model.pending))
        .onChange(of: model.pending?.reviewKey) { _, key in
            if key != session.reviewKey { chooser?.cancel(nil) }
        }
        .onDisappear { chooser?.cancel(nil) }
    }

    private func choose() {
        guard session.matches(model.pending), let window = NSApp.keyWindow, chooser == nil else { return }
        let panel = LocalModelRunner.selectionPanel(environment: true, folder: true)
        chooser = panel
        panel.beginSheetModal(for: window) { response in
            chooser = nil
            guard response == .OK, session.matches(model.pending), let url = panel.url else { return }
            permissions = ComputeConsent()
            invalidFolder = LocalModelRunner.interpreter(in: url) == nil
            environment = invalidFolder ? nil : url
        }
    }
}

@MainActor
struct SessionCard: View {
    @ObservedObject var model: DiscoveryModel
    let session: Session
    let incoming: Bool
    @State private var compared = false
    @State private var permissions = ComputeConsent()
    @State private var environment: URL?
    @State private var repetitions = 3
    @State private var goal = ScheduleGoal.speed
    @State private var mib: String
    @State private var seconds: String

    init(model: DiscoveryModel, session: Session, incoming: Bool) {
        self.model = model
        self.session = session
        self.incoming = incoming
        _mib = State(initialValue: String(min(session.mib, model.snapshot?.limit ?? 0)))
        _seconds = State(initialValue: String(session.seconds))
    }

    private var pending: Bool { incoming && session.state == "pending" }
    private var verify: Bool { !incoming && session.state == "verify" }
    private var granted: Bool { session.granted }
    private var title: String {
        switch session.state {
        case "pending": "Pending · Incoming request"
        case "verify": "Review this computer"
        case "waiting": incoming ? (session.workload == .qwen ? "Preparing session" : "Waiting for acceptance") :
                                   "Waiting for approval"
        case "offer": incoming ? "Waiting for acceptance" : "Review reduced offer"
        case "active", "testing": incoming ? "Sharing now" : "Borrowing now"
        default: "Connecting…"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack {
                Label(title, systemImage: incoming ? "arrow.up.right" : "arrow.down.left")
                    .font(.headline).foregroundStyle(.teal)
                Spacer()
                Text("\(session.remaining) sec left").monospacedDigit().foregroundStyle(.secondary)
            }
            if !incoming {
                Text(verbatim: model.providerName(session)).fontWeight(.medium).textSelection(.enabled)
            }
            Text("\(session.mib) MiB · \(session.seconds) seconds · \(model.label(session.route))")
                .fontWeight(.medium)
            workloadDetails
            if !session.reason.isEmpty {
                Text(verbatim: session.reason).textSelection(.enabled).font(.callout).foregroundStyle(.secondary)
            }
            if !session.known && (pending || verify || session.state == "waiting") {
                Fingerprint(title: "This Mac", value: model.snapshot?.fingerprint ?? "")
                Fingerprint(title: "Other computer", value: session.fingerprint)
                if verify || pending {
                    Text(session.workload.desktopRequestable ?
                         "Open Fingerprint & devices on the other computer. Match every group in Other computer above to its own fingerprint." :
                         "Match every group in Other computer above to the requester’s full fingerprint on their screen.")
                        .font(.callout).foregroundStyle(.secondary)
                    Toggle("I compared the full fingerprint on both screens.", isOn: $compared)
                        .toggleStyle(.checkbox)
                } else {
                    Text("Keep this screen visible for the other owner to compare fingerprints.")
                        .font(.callout).foregroundStyle(.secondary)
                }
            } else {
                DisclosureGroup(session.known ? "Remembered device" : "Connection fingerprints") {
                    VStack(alignment: .leading, spacing: 9) {
                        Fingerprint(title: "This Mac", value: model.snapshot?.fingerprint ?? "")
                        Fingerprint(title: "Other computer", value: session.fingerprint)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 6)
                }
            }
            if granted {
                if let hardware = session.hardware {
                    DisclosureGroup(incoming ? "Requester resources" : "Provider resources") {
                        HardwareRows(hardware: hardware, local: false).padding(.top, 6)
                    }
                }
                if let metrics = session.metrics, !metrics.isEmpty {
                    MeasuredLinks(model: model, metrics: metrics)
                }
                if session.workload == .qwen {
                    Text("\(session.used.formatted()) bytes of weights reserved · \(session.mib) MiB grant plus Python and MLX overhead")
                        .monospacedDigit().font(.callout).foregroundStyle(.secondary)
                } else if session.workload == .moe {
                    Text("\(session.mib) MiB compute budget. Process overhead can use additional memory.")
                        .font(.callout).foregroundStyle(.secondary)
                } else {
                    Text("\(session.used) bytes in use · \(session.mib) MiB reserved")
                        .monospacedDigit().font(.callout)
                }
                if session.state == "testing" {
                    let task = session.workload == .qwen ? "MLX computation" :
                        (session.workload == .moe ? "CPU workload" : "Testing memory")
                    if session.progress == 0 {
                        ProgressView("\(task) in progress…").controlSize(.small)
                    } else {
                        ProgressView("\(task) · \(session.progress)%", value: Double(session.progress), total: 100)
                    }
                } else if !incoming && session.workload == .moe {
                    scheduler
                    Stepper("Benchmark repetitions · \(repetitions)", value: $repetitions, in: 1...20)
                        .monospacedDigit()
                }
                if !session.result.isEmpty {
                    Text(verbatim: session.result).textSelection(.enabled)
                }
            }
            if pending {
                if session.workload == .qwen {
                    if session.adaptive {
                        Text("Adaptive placement is unavailable. Decline this request.").foregroundStyle(.orange)
                    } else {
                        QwenChecks(model: model, session: session, environment: $environment, permissions: $permissions)
                    }
                }
                Label("Approval shares this Mac’s operating system, architecture, memory tier and logical CPU count with the requester.",
                      systemImage: "info.circle")
                    .font(.callout).foregroundStyle(.secondary)
                Limits(mib: $mib, seconds: $seconds, minMiB: session.workload.minimumMiB,
                       maxMiB: min(session.mib, model.snapshot?.limit ?? 0), maxSeconds: session.seconds)
                if session.workload == .qwen {
                    Text("Ramo checks for 256 MiB of headroom above the grant. Python and MLX can use additional memory.")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
            if (verify && !model.canConfirm(session)) ||
                (!incoming && session.state == "offer" && !model.canAccept(session)) {
                Text("The review no longer matches your request. Cancel and try again.").foregroundStyle(.secondary)
            }
            Divider()
            actions
        }
        .padding(16).background(.quinary, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(pending ? Color.teal : Color.secondary.opacity(0.2)))
        .fixedSize(horizontal: false, vertical: true)
    }

    private var scheduler: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 12) {
                Picker("Goal", selection: $goal) {
                    ForEach(ScheduleGoal.allCases, id: \.self) { choice in
                        Text(choice.rawValue.capitalized).tag(choice)
                    }
                }
                .pickerStyle(.menu)
                Button("Run scheduler") { model.schedule(session, goal: goal) }
            }
            Text("Schedule eight generated prefix jobs using this Mac and this provider.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .padding(10).background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 8))
    }

    @ViewBuilder private var workloadDetails: some View {
        switch session.workload {
        case .memory:
            Label(Workload.memory.title, systemImage: "memorychip").font(.callout)
        case .blocks:
            Label(Workload.blocks.title, systemImage: "shippingbox").fontWeight(.medium)
            Text("An app on the other computer can store, read and release its own data in this grant. Only approve trusted applications.")
                .font(.callout).foregroundStyle(.secondary)
        case .qwen:
            Label(Workload.qwen.title, systemImage: "cpu").fontWeight(.medium)
            if pending {
                Text("This Mac runs one bank at a time, up to 324 MiB of weights each. It receives selected expert IDs, scores and activations. These can reveal private information even though the SDK keeps prompt text on the requester’s device.")
                    .font(.callout).foregroundStyle(.secondary)
            } else {
                Text("CPU and Metal GPU · Uploaded weights and derived inputs")
                    .font(.callout).foregroundStyle(.secondary)
            }
        case .moe:
            if pending {
                ComputeChecks(permissions: $permissions, requester: false, adaptive: session.adaptive)
            } else {
                Label(Workload.moe.title, systemImage: "cpu").fontWeight(.medium)
                Text(session.adaptive ? "CPU only · Synthetic inputs · Adaptive placement" :
                                        "CPU only · Synthetic inputs · Fixed placement")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    private var actions: some View {
        let amount = mib.within(min(session.mib, model.snapshot?.limit ?? 0), minimum: session.workload.minimumMiB)
        let duration = seconds.within(session.seconds)
        let reduced = amount != session.mib || duration != session.seconds
        let mustCompare = !session.known && !compared
        return HStack {
            if !session.fingerprint.isEmpty {
                Button("Block", role: .destructive) { model.block(session.fingerprint) }
                    .help("Block this fingerprint and end its sessions")
            }
            Spacer()
            if granted {
                Button(incoming ? "Stop sharing" : "Stop borrowing") { model.close(session) }
                if !incoming && session.workload.desktopRequestable {
                    Button(session.workload == .moe ? "Run benchmark" : "Test memory") {
                        model.test(session, repetitions: repetitions)
                    }
                    .buttonStyle(.borderedProminent).disabled(session.state != "active")
                    .help(session.workload == .moe ? "Run the built-in CPU benchmark" :
                                                    "Write, read and verify synthetic data across this grant")
                }
            } else {
                Button(pending || session.state == "offer" ? "Decline" : "Cancel") { model.close(session) }
                if pending {
                    Button(reduced ? "Offer less" : "Allow once") {
                        if let amount, let duration {
                            model.allow(session, mib: amount, seconds: duration, compared: compared,
                                        permissions: permissions, environment: environment)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(amount == nil || duration == nil || mustCompare || !session.matches(model.pending) ||
                              model.localRunActive || (session.workload == .qwen && environment == nil) ||
                              !permissions.allows(session.workload, adaptive: session.adaptive))
                } else if verify {
                    Button("Confirm & request") { model.confirm(session, compared: compared) }
                        .buttonStyle(.borderedProminent).disabled(mustCompare || !model.canConfirm(session))
                } else if !incoming && session.state == "offer" {
                    Button("Accept offer") { model.accept(session) }
                        .buttonStyle(.borderedProminent).disabled(!model.canAccept(session))
                }
            }
        }
    }
}

@MainActor
struct DevicesSheet: View {
    @ObservedObject var model: DiscoveryModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Fingerprint & devices").font(.title2.bold())
            Fingerprint(title: model.alias, value: model.snapshot?.fingerprint ?? "")
            Text("Compare every group on the other screen. Remembered computers still need permission each time.")
                .fixedSize(horizontal: false, vertical: true).foregroundStyle(.secondary)
            Divider()
            if let devices = model.snapshot?.known, !devices.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        ForEach(devices) { device in
                            Fingerprint(title: device.blocked ? "Blocked" : "Remembered", value: device.fingerprint)
                            HStack {
                                if !device.blocked {
                                    Button("Block", role: .destructive) { model.block(device.fingerprint) }
                                }
                                Button(device.blocked ? "Forget & unblock" : "Forget device") {
                                    model.forget(device.fingerprint)
                                }
                            }
                            Divider()
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 200)
                Text("Blocking or forgetting a computer ends its sessions.")
                    .foregroundStyle(.secondary).font(.callout)
            } else {
                Text("No saved devices.").foregroundStyle(.secondary)
            }
            HStack {
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
        }
        .padding(24).frame(width: 460)
    }
}

@MainActor
struct QuotaSheet: View {
    @ObservedObject var model: DiscoveryModel
    @Environment(\.dismiss) private var dismiss
    @State private var mib: String

    init(model: DiscoveryModel) {
        self.model = model
        _mib = State(initialValue: String(model.snapshot?.limit ?? 1024))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Sharing limit").font(.title2.bold())
            Text("Choose 1–1,024 MiB. Ramo checks for an additional 256 MiB of headroom before approval.")
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                TextField("Sharing limit in MiB", text: $mib).frame(width: 80)
                Text("MiB")
            }
            if model.hasSessions { Text("Changing this limit ends all sessions.") }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save limit") {
                    if let amount = mib.within(1024) { model.setLimit(amount); dismiss() }
                }
                .disabled(mib.within(1024) == nil || !model.ready)
            }
        }
        .padding(24).frame(width: 360)
    }
}

@MainActor
struct RequestSheet: View {
    @ObservedObject var model: DiscoveryModel
    let peer: PeerInfo?
    @Environment(\.dismiss) private var dismiss
    @State private var selected: String
    @State private var address = ""
    @State private var port = ""
    @State private var workload = Workload.memory
    @State private var permissions = ComputeConsent()
    @State private var mib = "256"
    @State private var seconds = "600"

    init(model: DiscoveryModel, peer: PeerInfo?) {
        self.model = model
        self.peer = peer
        _selected = State(initialValue: peer == nil ? (model.enabled.first?.id ?? "") : "")
    }

    private var links: [LinkInfo] {
        guard let peer else { return model.enabled }
        guard let live = model.peers.first(where: { $0.id == peer.id && $0.available && $0.compatible }) else { return [] }
        return model.enabled.filter { live.links.contains($0.id) }
    }
    private var ip: String { address.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var validIP: Bool { DiscoveryModel.numeric(ip, on: selected) }
    private var canRequest: Bool {
        guard model.canRequest, !links.isEmpty, mib.within(1024, minimum: workload.minimumMiB) != nil,
              seconds.within(600) != nil, permissions.allows(workload, adaptive: permissions.adaptive) else { return false }
        let hasLink = links.contains { $0.id == selected }
        if let peer { return model.canRequest(peer) && (selected.isEmpty || hasLink) }
        return hasLink && validIP && port.within(65535) != nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(peer?.name ?? "Enter address").font(.title2.bold())
            Text(peer == nil ? "Enter the IP address and port shown by Ramo on the other computer." :
                    "Names are unverified. Review the computer’s fingerprint before sending a request.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 12) {
                GridRow {
                    Text("Network")
                    Picker("Network", selection: $selected) {
                        if peer != nil { Text("Automatic").tag("") }
                        ForEach(links) { link in Text(verbatim: model.label(link.id)).tag(link.id) }
                        if !links.contains(where: { $0.id == selected }) && (!selected.isEmpty || peer == nil) {
                            Text("Choose a network").tag(selected)
                        }
                    }
                    .labelsHidden().disabled(links.isEmpty)
                }
                if peer == nil {
                    GridRow {
                        Text("IP address")
                        TextField("IPv4 or IPv6", text: $address).accessibilityLabel("IP address")
                    }
                    GridRow {
                        Text("Port")
                        TextField("1–65535", text: $port).accessibilityLabel("Port")
                    }
                }
            }
            if links.isEmpty {
                Text("There is no active connection to this computer.")
            } else if !ip.isEmpty && !validIP {
                Text("Enter a numeric local address. An IPv6 zone must match the selected network.")
            } else if !port.isEmpty && port.within(65535) == nil {
                Text("Enter a port between 1 and 65535.")
            }
            Divider()
            Picker("Workload", selection: $workload) {
                Text("Memory test").tag(Workload.memory)
                Text("CPU benchmark").tag(Workload.moe)
            }
            .pickerStyle(.segmented)
            .onChange(of: workload) { _, _ in permissions = ComputeConsent() }
            if workload == .moe {
                ComputeChecks(permissions: $permissions, requester: true, adaptive: false)
            }
            Limits(mib: $mib, seconds: $seconds, minMiB: workload.minimumMiB, maxMiB: 1024, maxSeconds: 600)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Review connection") {
                    guard canRequest, let amount = mib.within(1024), let duration = seconds.within(600) else { return }
                    if let peer {
                        model.request(peer.id, link: selected, mib: amount, seconds: duration,
                                      workload: workload, permissions: permissions)
                    } else if let number = port.within(65535) {
                        model.manual(ip, port: UInt16(number), on: selected, mib: amount, seconds: duration,
                                     workload: workload, permissions: permissions)
                    }
                    dismiss()
                }
                .keyboardShortcut(.defaultAction).disabled(!canRequest)
            }
        }
        .padding(24).frame(width: 440)
    }
}
