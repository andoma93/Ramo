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
            if local { row("Display adapter", hardware.gpu) }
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
                                Label("Selected", systemImage: "checkmark.circle.fill").foregroundStyle(.tint)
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

struct Fingerprint: View {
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

private struct AmountSlider: View {
    @Binding var draft: String
    let unit: MemoryUnit
    let minimum, maximum: Int
    @State private var draggingLimit: Int?

    var body: some View {
        let upper = max(minimum + 1, draggingLimit ?? maximum)
        let value = unit.parse(draft)
        // Keep the scale fixed during a drag. A changing budget never rewrites
        // the typed amount and both approval and saving use the latest limit.
        Slider(value: Binding(get: { Double(min(upper, max(minimum, value ?? minimum))) },
                              set: { draft = unit.format(Int($0.rounded())) }),
               in: Double(minimum)...Double(upper), onEditingChanged: { editing in
            draggingLimit = editing ? maximum : nil
        })
        .accessibilityLabel("Sharing limit")
        .accessibilityValue(Text(Hardware.memory(value)))
        .disabled(maximum <= minimum)
    }
}

private struct Limits: View {
    @Binding var draft: String
    @Binding var unit: MemoryUnit
    @Binding var seconds: String
    let minMiB, maxMiB, maxSeconds: Int
    var noTimeLimit = false

    var body: some View {
        HStack(spacing: 8) {
            Text("Memory")
            TextField(unit.rawValue, text: $draft).frame(width: 80).accessibilityLabel("Memory in \(unit.rawValue)")
            Picker("Memory unit", selection: Binding(get: { unit }, set: { next in
                draft = unit.parse(draft).map(next.format) ?? ""
                unit = next
            })) {
                Text("MiB").tag(MemoryUnit.mib)
                Text("GiB").tag(MemoryUnit.gib)
            }
            .labelsHidden().frame(width: 66)
            Spacer()
            if noTimeLimit {
                Label("No time limit", systemImage: "infinity").foregroundStyle(.tint)
            } else {
                Text("Duration")
                TextField("Seconds", text: $seconds).frame(width: 60).accessibilityLabel("Duration in seconds")
                Text("sec")
            }
        }
        if maxMiB > 0 {
            HStack {
                Text(maxMiB < minMiB ? "This request needs at least \(minMiB) MiB. The current limit is too low." :
                        (noTimeLimit ? "\(minMiB)–\(maxMiB) MiB" : "\(minMiB)–\(maxMiB) MiB for up to \(maxSeconds) seconds."))
                if unit == .gib, let amount = unit.parse(draft) {
                    Spacer()
                    Text("\(amount) MiB").monospacedDigit()
                }
            }
            .font(.callout).foregroundStyle(.secondary)
        }
    }
}

private struct RiskLabel: View {
    let budget: MemoryBudget
    let amount: Int?

    var body: some View {
        Group {
            if budget.ceiling == 0 {
                Label(budget.pauseLabel, systemImage: "pause.circle").foregroundStyle(.secondary)
            } else if let amount {
                switch budget.risk(amount) {
                case .low:
                    Label("Low risk", systemImage: "checkmark.circle").foregroundStyle(.tint)
                case .moderate:
                    Label("Moderate risk", systemImage: "gauge.with.dots.needle.50percent").foregroundStyle(.orange)
                case .high:
                    Label("High risk", systemImage: "exclamationmark.triangle").foregroundStyle(.red)
                case .exceedsLimit, .unavailable:
                    Label("Above live limit", systemImage: "exclamationmark.circle").foregroundStyle(.red)
                }
            } else {
                Label("Check amount", systemImage: "exclamationmark.circle").foregroundStyle(.orange)
            }
        }
        .font(.callout.weight(.medium))
    }
}

private enum ApprovalChoice {
    case once, scoped, trusted
}

private struct TrustScope: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Automatic access to enabled Ramo workloads", systemImage: "checkmark.shield")
                .fontWeight(.semibold).foregroundStyle(.tint)
            Text("The app and SDK tools using this fingerprint can run public benchmarks automatically, including Qwen3 when enabled.")
            Text("Trust includes app data in RAM, CPU with adaptive placement, models and Metal GPU. Qwen3 experts and complete layers can receive data that reveals prompt tokens.")
            Text("You choose which cluster models to enable. Trusted computers can read memory diagnostics and request signed updates if you enable those features.")
            Text("While Offer memory is on, this fingerprint can reconnect on any enabled network within your live sharing limit and request sessions with no time limit.")
            Text("Turning off Offer memory pauses access. Trust survives restarts until you revoke it.").fontWeight(.medium)
        }
        .font(.callout).fixedSize(horizontal: false, vertical: true)
    }
}

private struct AccessSummary: View {
    let access: DeviceAccess
    let network: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(access.workload.title)
                .fontWeight(.medium)
            Text("\(network) · Up to \(Hardware.memory(access.mib)) for \(access.seconds) seconds per request")
            if access.workload == .moe {
                Text(access.adaptive ? "CPU · Adaptive placement" : "CPU · Fixed placement")
            } else if access.workload == .qwen {
                Text("CPU and Metal GPU · Built-in helper · In-memory expert bank")
            } else if access.workload == .stage {
                Text("\(Workload.stageScope(mib: access.mib)) · CPU and Metal GPU")
                Text("Includes attention, KV cache, routing and experts. Early hidden states can reveal input tokens.")
            }
        }
        .font(.callout).fixedSize(horizontal: false, vertical: true)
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

private struct QwenChecks: View {
    @Binding var permissions: ComputeConsent
    let workload: Workload
    let amount: Int?

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            if workload == .stage {
                Toggle(isOn: $permissions.model) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Run complete Qwen3 layers")
                        Text(amount.map { Workload.stageScope(mib: $0) } ?? "Check the memory limit below.")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }
                .disabled(amount == nil)
            } else {
                Label("Ramo’s built-in Metal helper processes the bank in memory. The requester sends no executable code. No local files or setup are needed.",
                      systemImage: "checkmark.shield")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Toggle("Run the uploaded Qwen3 4-bit experts", isOn: $permissions.model)
            }
            HStack(spacing: 20) {
                Toggle("Allow CPU", isOn: $permissions.cpu)
                Toggle("Allow Metal GPU", isOn: $permissions.gpu)
            }
        }
        .toggleStyle(.checkbox)
    }
}

@MainActor
struct SessionCard: View {
    @ObservedObject var model: DiscoveryModel
    let session: Session
    let incoming: Bool
    @State private var compared = false
    @State private var permissions = ComputeConsent()
    @State private var approval = ApprovalChoice.once
    @State private var trustConfirmed = false
    @State private var editingStageLimit = false
    @State private var goal = ScheduleGoal.speed
    @State private var draft: String
    @State private var unit = MemoryUnit.mib
    @State private var seconds: String

    init(model: DiscoveryModel, session: Session, incoming: Bool) {
        self.model = model
        self.session = session
        self.incoming = incoming
        _draft = State(initialValue: String(session.mib))
        _seconds = State(initialValue: String(session.seconds))
    }

    private var pending: Bool { incoming && session.state == "pending" }
    private var verify: Bool { !incoming && session.state == "verify" && !model.submitted(session) }
    private var granted: Bool { session.granted }
    var repetitions: Binding<Int> {
        Binding(get: { model.benchmarkRepetitions(for: session) },
                set: { model.setBenchmarkRepetitions($0, for: session) })
    }
    private var savedAccess: DeviceAccess? {
        model.savedPermissions.first { $0.fingerprint == session.fingerprint }?.access
    }
    private var hasAccess: Bool { savedAccess?.covers(session) == true }
    private var amount: Int? {
        guard let value = unit.parse(draft), value >= session.workload.minimumMiB,
              value <= model.grantLimit(session) else { return nil }
        return value
    }
    private var trustingUnlimited: Bool {
        pending && approval == .trusted && session.requestedUnlimited == true
    }
    private var duration: Int? { trustingUnlimited ? session.seconds : seconds.within(session.seconds) }
    private var accessLabel: String {
        if session.trusted == true {
            return session.automatic == true ? "Trusted · Approved automatically" : "Trusted computer"
        }
        if savedAccess?.trusted == true { return "Trusted for future requests" }
        return session.automatic == true ? "Approved automatically" : "Saved permission on this device"
    }
    private var title: String {
        switch session.state {
        case "pending": "Pending · Incoming request"
        case "verify": verify ? "Review this computer" : "Connecting…"
        case "waiting": incoming ? (session.workload.usesMetalHelper ? "Preparing session" : "Waiting for acceptance") :
                                   "Waiting for approval"
        case "offer": incoming ? "Waiting for acceptance" : "Review reduced offer"
        case "active", "testing": incoming ? "Sharing now" : "Borrowing now"
        default: "Connecting…"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: pending && session.workload == .stage ? 8 : 11) {
            HStack {
                Label(title, systemImage: incoming ? "arrow.up.right" : "arrow.down.left")
                    .font(.system(.headline, design: .rounded)).foregroundStyle(.tint)
                Spacer()
                if session.noTimeLimit {
                    Label("No time limit", systemImage: "infinity").fontWeight(.medium).foregroundStyle(.tint)
                } else if session.state == "offer" {
                    Text("\(session.remaining) sec to review").monospacedDigit().foregroundStyle(.secondary)
                } else {
                    Text("\(session.remaining) sec left").monospacedDigit().foregroundStyle(.secondary)
                }
            }
            if !incoming {
                Text(verbatim: model.providerName(session)).fontWeight(.medium).textSelection(.enabled)
            } else if let description = session.callerDescription {
                Label(description, systemImage: session.canSaveCaller ? "person.crop.circle" : "clock")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            terms
            if incoming && !pending && (session.automatic == true || session.trusted == true || hasAccess) {
                HStack {
                    Label(accessLabel, systemImage: "checkmark.shield.fill").foregroundStyle(.tint)
                    Spacer()
                    if hasAccess {
                        Button("Revoke access", role: .destructive) { model.revokeAccess(session.fingerprint) }
                            .help("Remove the saved permission and end this incoming session")
                    }
                }
                .font(.callout)
            }
            workloadDetails
            if !session.reason.isEmpty {
                Text(verbatim: session.reason).textSelection(.enabled).font(.callout).foregroundStyle(.secondary)
            }
            if !session.known && (pending || verify || session.state == "waiting") {
                if pending && session.workload == .stage {
                    DisclosureGroup("This Mac’s fingerprint") {
                        Fingerprint(title: "This Mac", value: model.snapshot?.fingerprint ?? "")
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    Fingerprint(title: "Compare with the requester’s screen", value: session.fingerprint)
                } else {
                    Fingerprint(title: "This Mac", value: model.snapshot?.fingerprint ?? "")
                    Fingerprint(title: "Other computer", value: session.fingerprint)
                }
                if verify || pending {
                    if session.workload != .stage {
                        Text(session.workload.desktopRequestable ?
                             "Open Fingerprint & devices on the other computer. Match every group in Other computer above to its own fingerprint." :
                             "Match every group in Other computer above to the requester’s full fingerprint on their screen.")
                            .font(.callout).foregroundStyle(.secondary)
                    }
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
                if session.wholeJob == true {
                    Text("4,096 MiB process budget including the 2,048 MiB expert cache")
                        .monospacedDigit().font(.callout).foregroundStyle(.secondary)
                } else if session.workload.usesMetalHelper {
                    Text("\(session.used.formatted()) bytes of weights reserved · \(session.mib) MiB grant plus helper and Metal overhead")
                        .monospacedDigit().font(.callout).foregroundStyle(.secondary)
                } else if session.workload == .moe {
                    Text("\(session.mib) MiB compute budget. Process overhead can use additional memory.")
                        .font(.callout).foregroundStyle(.secondary)
                } else {
                    Text("\(session.used) bytes in use · \(session.mib) MiB reserved")
                        .monospacedDigit().font(.callout)
                }
                if incoming, let memory = session.workerMemory {
                    Text(memory).monospacedDigit().font(.callout)
                        .help("Current resident memory of the local worker, including runtime overhead. Sampled locally and never sent to the requester.")
                }
                if session.state == "testing" {
                    let task = session.workload.usesMetalHelper ? "Metal computation" :
                        (session.workload == .moe ? "CPU workload" : "Testing memory")
                    if session.progress == 0 {
                        ProgressView("\(task) in progress…").controlSize(.small)
                    } else {
                        ProgressView("\(task) · \(session.progress)%", value: Double(session.progress), total: 100)
                    }
                } else if !incoming && session.workload == .moe {
                    scheduler
                    Stepper("Benchmark repetitions · \(repetitions.wrappedValue)", value: repetitions,
                            in: DiscoveryModel.repetitionRange)
                        .monospacedDigit()
                }
                if !session.result.isEmpty {
                    Text(verbatim: session.result).textSelection(.enabled)
                }
            }
            if pending && session.workload != .catalog {
                if session.workload.usesMetalHelper {
                    if let issue = model.expertIssue {
                        Label(issue, systemImage: "exclamationmark.triangle")
                            .foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                    } else if session.adaptive {
                        Text("Adaptive placement is unavailable. Decline this request.").foregroundStyle(.orange)
                    } else {
                        QwenChecks(permissions: $permissions, workload: session.workload, amount: amount)
                            .disabled(!session.matches(model.pending))
                    }
                }
                Label("Approval shares this Mac’s OS, architecture, memory tier and logical CPU count.",
                      systemImage: "info.circle")
                    .font(.callout).foregroundStyle(.secondary)
                if session.workload == .stage {
                    DisclosureGroup(isExpanded: $editingStageLimit) {
                        VStack(alignment: .leading, spacing: 8) {
                            grantControls
                            let minimums = Workload.stageMinimums.map(String.init).joined(separator: " / ")
                            Text("Minimum for 1 / 2 / 3 / 4 layers · \(minimums) MiB")
                                .font(.callout).foregroundStyle(.secondary)
                        }
                        .padding(.top, 6)
                    } label: {
                        if let amount, let duration {
                            Text(trustingUnlimited ? "Adjust grant · \(amount) MiB · No time limit" :
                                    "Adjust grant · \(amount) MiB for \(duration) seconds").monospacedDigit()
                        } else {
                            Text("Check amount and duration").foregroundStyle(.orange)
                        }
                    }
                } else {
                    grantControls
                }
                HStack {
                    RiskLabel(budget: model.budget, amount: unit.parse(draft))
                    Spacer()
                    let suggested = max(session.workload.minimumMiB, model.budget.recommendedMiB)
                    let suggestion = min(suggested, model.grantLimit(session))
                    if suggestion >= session.workload.minimumMiB && (amount ?? Int.max) > suggestion {
                        Button("Use \(Hardware.memory(suggestion))") { draft = unit.format(suggestion) }
                            .buttonStyle(.link)
                    }
                }
                Text("Available \(Hardware.memory(model.budget.availableMiB)) · Host reserve \(Hardware.memory(model.budget.reserveMiB))")
                    .monospacedDigit().font(.callout).foregroundStyle(.secondary)
                if model.budget.ceiling == 0 {
                    Text(model.budget.pauseAdvice).font(.callout).foregroundStyle(.orange)
                }
                if session.workload.usesMetalHelper {
                    Text("The helper and Metal buffers can use additional memory.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                accessOptions
            }
            if (verify && !model.canConfirm(session)) ||
                (!incoming && session.state == "offer" && !model.canAccept(session)) {
                Text("The review no longer matches your request. Cancel and try again.").foregroundStyle(.secondary)
            }
            Divider()
            actions
        }
        .padding(16).background(.quinary, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(pending ? Color.accentColor : Color.secondary.opacity(0.2)))
        .fixedSize(horizontal: false, vertical: true)
        .onChange(of: draft) { _, _ in approval = .once }
        .onChange(of: seconds) { _, _ in approval = .once }
        .onChange(of: approval) { _, _ in trustConfirmed = false }
        .onChange(of: savedAccess) { _, _ in approval = .once }
        .onChange(of: amount, initial: true) { previous, current in
            if pending && session.workload == .stage {
                if previous != current { permissions.model = false }
                if current == nil { editingStageLimit = true }
            }
        }
        .onChange(of: model.canRemember(session)) { _, allowed in if !allowed { approval = .once } }
        .onChange(of: pending && session.workload.usesMetalHelper ? model.expertIssue : nil) { _, issue in
            if issue != nil { permissions = ComputeConsent() }
        }
    }

    @ViewBuilder private var terms: some View {
        let network = model.label(session.route)
        let memory = Hardware.memory(session.mib)
        let openRequest = !granted && session.state != "offer" && session.requestedUnlimited == true
        let trustedRequest = openRequest && (trustingUnlimited || session.trusted == true)
        if session.offersNoTimeLimit {
            Text("\(memory) · No time limit · \(network)").fontWeight(.medium)
        } else if session.noTimeLimit || trustedRequest {
            Text("\(memory) · \(network)").fontWeight(.medium)
        } else if openRequest {
            Text("\(memory) · \(session.seconds) seconds fallback · \(network)").fontWeight(.medium)
        } else {
            Text("\(memory) · \(session.seconds) seconds · \(network)").fontWeight(.medium)
        }
        if openRequest {
            Label(trustedRequest ? "No time limit for this session" : "No time limit requested if trusted",
                  systemImage: "infinity")
                .font(.callout).foregroundStyle(.secondary)
        }
        if !incoming && session.trusted == true {
            Label("The provider trusts this Mac", systemImage: "checkmark.shield.fill")
                .font(.callout).foregroundStyle(.tint)
        }
    }

    @ViewBuilder private var grantControls: some View {
        Limits(draft: $draft, unit: $unit, seconds: $seconds, minMiB: session.workload.minimumMiB,
               maxMiB: model.grantLimit(session), maxSeconds: session.seconds, noTimeLimit: trustingUnlimited)
        AmountSlider(draft: $draft, unit: unit, minimum: session.workload.minimumMiB,
                     maximum: model.grantLimit(session))
    }

    @ViewBuilder private var accessOptions: some View {
        if model.canRemember(session) {
            Picker("Approval", selection: $approval) {
                Text("Once").tag(ApprovalChoice.once)
                Text("Limited").tag(ApprovalChoice.scoped)
                Text("Trusted").tag(ApprovalChoice.trusted)
            }
            .pickerStyle(.segmented)
            if approval == .trusted {
                VStack(alignment: .leading, spacing: 9) {
                    Fingerprint(title: "Computer to trust", value: session.fingerprint)
                    TrustScope()
                    if let amount, let duration {
                        Text(trustingUnlimited ? "First session · \(amount) MiB · No time limit" :
                                "First session · \(amount) MiB for \(duration) seconds")
                            .font(.callout.weight(.medium))
                    }
                    Text("This replaces any existing permission. Revoke in Fingerprint & devices.")
                        .font(.callout).foregroundStyle(.secondary)
                    Toggle("Trust this computer until I revoke access", isOn: $trustConfirmed)
                        .toggleStyle(.checkbox)
                }
                .padding(12).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
            } else if approval == .scoped, let amount, let duration {
                VStack(alignment: .leading, spacing: 7) {
                    Label("Allow matching requests automatically while offering", systemImage: "checkmark.shield")
                        .font(.callout.weight(.medium))
                    if session.known { Fingerprint(title: "Approved computer", value: session.fingerprint) }
                    AccessSummary(access: DeviceAccess(workload: session.workload, adaptive: session.adaptive,
                                                       mib: amount, seconds: duration, link: session.route),
                                  network: model.label(session.route))
                    Text("This permission lasts until revoked and covers the selected workload, limits and network. It replaces any previous permission for this fingerprint. Revoke in Fingerprint & devices.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                .padding(10).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 8))
            } else if savedAccess != nil {
                Text("One-time approval leaves this computer’s saved permission unchanged.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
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
                Text("Built-in Metal helper · CPU and GPU · In-memory weights and derived inputs")
                    .font(.callout).foregroundStyle(.secondary)
            }
        case .catalog:
            if session.wholeJob == true {
                Label("Public Qwen3 benchmark", systemImage: "speedometer").fontWeight(.medium)
                Text("CPU and Metal GPU · Verified local weights · Only the three built-in groups for this order")
                    .font(.callout).foregroundStyle(.secondary)
            } else {
                Label(Workload.catalog.title, systemImage: "cpu").fontWeight(.medium)
                Text(pending ? "Decline this request. Cluster models require a trusted computer and an enabled model." :
                    "CPU and Metal GPU · Verified model files on this Mac · Routed inputs can reveal prompt information.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        case .stage:
            Label(Workload.stage.title, systemImage: "square.stack.3d.up").fontWeight(.medium)
            if pending {
                Text("Ramo’s built-in Metal helper uses uploaded weights for attention, routing and experts. It keeps a KV cache in memory. An expert bank permission covers only experts.")
                    .font(.callout).foregroundStyle(.secondary)
                Label("Early BF16 hidden states can reveal input tokens. Only approve trusted weights and public prompts.",
                      systemImage: "exclamationmark.triangle")
                    .font(.callout.weight(.medium)).fixedSize(horizontal: false, vertical: true)
            } else {
                Text("\(Workload.stageScope(mib: session.mib)) · CPU and Metal GPU · BF16 hidden states and KV cache")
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
        let reduced = amount != session.mib || duration != session.seconds
        let mustCompare = !session.known && !compared
        let approvalTitle = switch approval {
        case .once: reduced ? "Offer less once" : "Allow once"
        case .scoped: "Allow until revoked"
        case .trusted: "Trust & allow"
        }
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
                        model.test(session)
                    }
                    .buttonStyle(.borderedProminent).disabled(session.state != "active")
                    .help(session.workload == .moe ? "Run the built-in CPU benchmark" :
                                                    "Write, read and verify synthetic data across this grant")
                }
            } else {
                Button(pending || session.state == "offer" ? "Decline" : "Cancel") { model.close(session) }
                if pending && session.workload != .catalog {
                    Button(approvalTitle) {
                        if let amount, let duration, approval != .trusted || trustConfirmed {
                            model.allow(session, mib: amount, seconds: duration, compared: compared,
                                        permissions: permissions, remember: approval != .once, trust: approval == .trusted)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(amount == nil || duration == nil || mustCompare || !session.matches(model.pending) ||
                              model.localRunActive || (approval != .once && !model.canRemember(session)) ||
                              (approval == .trusted && !trustConfirmed) ||
                              (session.workload.usesMetalHelper && model.expertIssue != nil) ||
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
    private enum Review {
        case trust(DeviceInfo)
        case sdk(String)
        case cluster(ClusterModel, ClusterModelAction, String)
        case benchmark(String)
    }
    @State private var review: Review?
    @State private var reviewFailed = false
    @State private var showingModels: Bool
    @State private var importFailed = false

    init(model: DiscoveryModel, showingModels: Bool = false) {
        self.model = model
        _showingModels = State(initialValue: showingModels)
    }

    var body: some View {
        Group {
            switch review {
            case .trust(let device): trustReview(device)
            case .sdk(let fingerprint): sdkReview(fingerprint)
            case .cluster(let item, let action, let fingerprint): clusterReview(item, action, fingerprint)
            case .benchmark(let fingerprint):
                WholeBenchmarkPane(model: model, fingerprint: fingerprint) { review = nil }
            case nil:
                if showingModels { clusterModels } else { devices }
            }
        }
        .padding(24).frame(width: 520)
    }

    private func trustReview(_ device: DeviceInfo) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Trust this computer?").font(.system(.title2, design: .rounded).bold())
            Fingerprint(title: "Paired computer", value: device.fingerprint)
            TrustScope()
            Text("This replaces any existing permission for future requests. Verify the full fingerprint before continuing.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            reviewActions("Trust until revoked", available: model.canTrust(device)) {
                model.trust(device)
            }
        }
    }

    private func sdkReview(_ fingerprint: String) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Enable SDK & benchmarks?").font(.system(.title2, design: .rounded).bold())
            Fingerprint(title: "This Mac", value: fingerprint)
            Text("Any program running under your macOS account can ask paired computers for memory or compute as this Mac.")
                .fontWeight(.medium)
            Text("Each provider enforces its own limits and may approve requests automatically if it trusts this fingerprint.")
            Text("Programs cannot approve incoming requests, join your app sessions or receive your private key through the SDK.")
            Text("Access works while Ramo is open with Browse nearby on, using only the networks you select. This setting survives restarts.")
            Text("Turning this off ends integrated SDK sessions and keeps your paired devices and permissions.")
                .foregroundStyle(.secondary)
            reviewActions("Enable SDK & benchmarks", available: model.canSetSDK(true, fingerprint: fingerprint)) {
                model.setSDK(true, fingerprint: fingerprint)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    private func clusterReview(_ item: ClusterModel, _ action: ClusterModelAction, _ fingerprint: String) -> some View {
        let remove = action == .remove
        return VStack(alignment: .leading, spacing: 14) {
            Text(remove ? "Remove model files?" : "Enable this cluster model?")
                .font(.system(.title2, design: .rounded).bold())
            Label(item.title, systemImage: "cpu").fontWeight(.semibold)
            Text("\(item.purpose ?? item.id) · \(item.size) on disk").foregroundStyle(.secondary)
            if remove {
                Text("Ramo will delete its local copy, including any completed parts. You can import or download the files again later.")
            } else {
                Text("The local SDK or any trusted computer can trigger an automatic download of this exact revision from Hugging Face.")
                    .fontWeight(.medium)
                Text("Trusted computers can use this model with the CPU and Metal GPU while Offer memory is on. Experts may stay in memory during a session within your sharing limit.")
                Text("Ramo verifies the files and keeps at least 5 GiB of disk space free during download. Routed inputs can reveal prompt information.")
                Text("Permission survives restarts for this revision. Disable it here to stop access. Removing files is a separate action.")
                    .foregroundStyle(.secondary)
            }
            reviewActions(remove ? "Remove files" : "Enable model",
                          available: model.canChangeClusterModel(item, action, fingerprint: fingerprint),
                          destructive: remove) {
                model.changeClusterModel(item, action, fingerprint: fingerprint)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    private func clusterRow(_ item: ClusterModel, fingerprint: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text(item.title).fontWeight(.semibold)
                    Text("\(item.purpose ?? "Unavailable") · \(item.size)").font(.callout).foregroundStyle(.secondary)
                }
                Spacer()
                Toggle(item.title, isOn: Binding(get: { item.enabled }, set: { enabled in
                    if enabled {
                        reviewFailed = false
                        review = .cluster(item, .enable, fingerprint)
                    } else {
                        model.changeClusterModel(item, .disable, fingerprint: fingerprint)
                    }
                }))
                .toggleStyle(.switch).labelsHidden()
                .disabled(!model.canChangeClusterModel(item, item.enabled ? .disable : .enable, fingerprint: fingerprint))
            }
            if item.state == "preparing" && item.bytes > 0 {
                let fraction = Double(min(item.bytes, max(0, item.done))) / Double(item.bytes)
                ProgressView(value: fraction)
                    .accessibilityLabel("Preparing \(item.title)")
            }
            HStack {
                if item.state == "preparing" {
                    let bytes = min(max(0, item.done), max(0, item.bytes))
                    Text("Preparing · \(ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .binary))")
                        .monospacedDigit()
                } else {
                    Text(item.status).foregroundStyle(item.state == "failed" ? Color.orange : Color.secondary)
                }
                Spacer()
                if item.state == "preparing" {
                    Button("Cancel") { model.changeClusterModel(item, .cancel, fingerprint: fingerprint) }
                        .disabled(!model.canChangeClusterModel(item, .cancel, fingerprint: fingerprint))
                } else if item.state == "removing" {
                    ProgressView().controlSize(.small)
                } else if item.enabled {
                    if WholeBenchmark.eligible(item) {
                        Button("Benchmark…") {
                            review = .benchmark(fingerprint)
                        }
                        .disabled(!model.providingBenchmark && (model.localRunActive || model.configuring ||
                                  model.hasSessions || model.snapshot?.connecting == true))
                    }
                    if item.state != "ready" {
                        Button("Import…") {
                            let panel = LocalModelRunner.selectionPanel(environment: false, folder: true)
                            panel.message = "Select the original local folder for \(item.title). Ramo will verify and copy its model files without a download."
                            panel.prompt = "Import"
                            if panel.runModal() == .OK, let url = panel.url {
                                importFailed = !model.changeClusterModel(item, .importFolder, fingerprint: fingerprint, source: url)
                            }
                        }
                        .disabled(!model.canChangeClusterModel(item, .importFolder, fingerprint: fingerprint))
                    }
                    Button(item.state == "ready" ? "Verify again" : "Prepare now") {
                        model.changeClusterModel(item, .prepare, fingerprint: fingerprint)
                    }
                    .disabled(!model.canChangeClusterModel(item, .prepare, fingerprint: fingerprint))
                } else {
                    Button("Remove files…", role: .destructive) {
                        reviewFailed = false
                        review = .cluster(item, .remove, fingerprint)
                    }
                    .disabled(!model.canChangeClusterModel(item, .remove, fingerprint: fingerprint))
                }
            }
            .font(.callout)
        }
        .padding(12).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }

    private var clusterModels: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Cluster models").font(.system(.title2, design: .rounded).bold())
            if model.providingBenchmark {
                WholeBenchmarkStatus(model: model)
            } else {
                Text("Choose which models this Mac can download and run. Trusted computers can use enabled models and run public benchmarks automatically while Offer memory is on.")
            }
            if let snapshot = model.snapshot, let items = snapshot.clusterModels, !items.isEmpty {
                ForEach(items) { item in clusterRow(item, fingerprint: snapshot.fingerprint) }
            } else {
                Text("Cluster models are unavailable with this agent.").foregroundStyle(.secondary)
            }
            if importFailed {
                Text("Choose a local folder while this model is enabled and Ramo is in front.").foregroundStyle(.orange)
            }
            Text("Import copies matching files from disk. Prepare now downloads missing or damaged files. Keep 5 GiB free beyond the model size.")
            Text("Disabling a model or cancelling preparation ends cluster model access and integrated SDK sessions. Disable the model before removing files.")
                .font(.callout).foregroundStyle(.secondary)
            if !model.notice.isEmpty {
                Text(verbatim: model.notice).lineLimit(3).foregroundStyle(.secondary)
            }
            Divider()
            HStack {
                Button("Fingerprint & devices") { showingModels = false }.keyboardShortcut(.cancelAction)
                Spacer()
                Button("Done") { dismiss() }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder private func reviewActions(_ title: String, available: Bool, destructive: Bool = false,
                                            submit: @escaping () -> Bool) -> some View {
        if let error = model.accessError {
            Text(error).foregroundStyle(.orange)
        } else if !available {
            Text("This device or its permissions changed. Go back and review the current list.")
                .foregroundStyle(.orange)
        } else if reviewFailed {
            Text("Unlock this Mac and bring the Ramo window to the front to continue.")
                .foregroundStyle(.orange)
        }
        Divider()
        HStack {
            Spacer()
            Button("Cancel") { review = nil }.keyboardShortcut(.cancelAction)
            Button(title, role: destructive ? .destructive : nil) {
                if submit() { review = nil }
                else { reviewFailed = true }
            }
            .buttonStyle(.borderedProminent).disabled(!available)
        }
    }

    var sdkStatus: String {
        guard let snapshot = model.snapshot, snapshot.persistent else {
            return "A saved Ramo identity is required."
        }
        guard let enabled = snapshot.sdkEnabled else {
            return "SDK integration is unavailable with this agent."
        }
        if !enabled {
            return "Off. Enable to use this Mac’s fingerprint in local tools. Built-in tests still work."
        }
        if model.configuring { return "Updating SDK access for the selected networks…" }
        if snapshot.sdkActive == true {
            return "Active. Turn off to end SDK sessions and keep paired devices."
        }
        if model.browsing && !model.enabled.isEmpty {
            return "Paused. Check your saved settings and close any other copy of Ramo."
        }
        return "Paused. Keep Ramo open with Browse nearby on and a network selected."
    }

    private var sdkControls: some View {
        let fingerprint = model.snapshot?.fingerprint ?? ""
        let enabled = model.snapshot?.sdkEnabled == true
        return HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text("SDK & benchmarks").fontWeight(.medium)
                Text(sdkStatus).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Toggle("SDK & benchmarks", isOn: Binding(get: { enabled }, set: { next in
                if next {
                    reviewFailed = false
                    review = .sdk(fingerprint)
                } else {
                    model.setSDK(false, fingerprint: fingerprint)
                }
            }))
            .toggleStyle(.switch).labelsHidden().accessibilityHint(Text(sdkStatus))
            .disabled(!model.canSetSDK(!enabled, fingerprint: fingerprint))
        }
        .padding(12).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }

    private var devices: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Fingerprint & devices").font(.system(.title2, design: .rounded).bold())
            if model.providingBenchmark { WholeBenchmarkStatus(model: model) }
            if let error = model.accessError {
                Label(error, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            if model.snapshot?.retryAccess == true {
                Button("Retry saving") { model.retryAccess() }
            }
            Fingerprint(title: model.alias, value: model.snapshot?.fingerprint ?? "")
            Text("Compare every group on the other screen. Trust applies only to the matching fingerprint.")
                .fixedSize(horizontal: false, vertical: true).foregroundStyle(.secondary)
            sdkControls
            Divider()
            if let devices = model.snapshot?.known, !devices.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        ForEach(devices.sorted { $0.trusted && !$1.trusted }) { device in
                            let status = device.blocked ? "Blocked" : (device.access == nil ? "Ask each time" : "Limited access until revoked")
                            Fingerprint(title: device.trusted ? "Trusted computer" : status, value: device.fingerprint)
                            if device.trusted {
                                TrustScope()
                            } else if let access = device.access, !device.blocked {
                                AccessSummary(access: access, network: model.label(access.link))
                            }
                            HStack {
                                if !device.blocked && !device.trusted {
                                    Button("Trust…") {
                                        reviewFailed = false
                                        review = .trust(device)
                                    }
                                    .disabled(!model.canTrust(device))
                                    .help("Review permanent access for this computer")
                                }
                                if device.access != nil && !device.blocked {
                                    Button(device.trusted ? "Revoke trust" : "Revoke access", role: .destructive) {
                                        model.revokeAccess(device.fingerprint)
                                    }
                                }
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
                .frame(height: 254)
                Text("Revoking access stops this computer’s incoming session. Blocking or forgetting ends all its sessions.")
                    .foregroundStyle(.secondary).font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("No saved devices.").foregroundStyle(.secondary)
            }
            HStack {
                if let items = model.snapshot?.clusterModels, !items.isEmpty {
                    Button { showingModels = true } label: {
                        Label("Cluster models…", systemImage: "cpu")
                    }
                    if items.contains(where: \.busy) {
                        ProgressView().controlSize(.small).accessibilityLabel("Updating cluster models")
                    }
                }
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
        }
    }
}

@MainActor
struct QuotaSheet: View {
    @ObservedObject var model: DiscoveryModel
    @Environment(\.dismiss) private var dismiss
    @State private var draft: String
    @State private var unit: MemoryUnit
    @State private var diagnosticsFailed = false
    @State private var diagnosticsRequested = false

    init(model: DiscoveryModel) {
        self.model = model
        let current = model.sharingLimit ?? 1024
        let initial: MemoryUnit = current.isMultiple(of: 1024) ? .gib : .mib
        _unit = State(initialValue: initial)
        _draft = State(initialValue: initial.format(current))
    }

    private var budget: MemoryBudget { model.budget }
    private var amount: Int? { unit.parse(draft) }
    private var valid: Bool { model.ready && (amount ?? Int.max) <= budget.ceiling }

    private var advice: String {
        guard budget.ceiling > 0 else { return budget.pauseAdvice }
        guard let amount else { return "Enter 1 MiB to 64 GiB. Fractional GiB are rounded down to whole MiB." }
        switch budget.risk(amount) {
        case .unavailable, .exceedsLimit: return "Reduce the amount to keep enough memory for this Mac."
        case .low: return "Leaves more room for other apps."
        case .moderate: return "Other apps may slow down as memory use grows."
        case .high: return "This may cause swapping or slow other apps. Memory pressure can stop sharing."
        }
    }

    private func statistic(_ label: String, _ amount: Int) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label).foregroundStyle(.secondary).font(.callout)
            Text(amount == 0 ? "—" : Hardware.memory(amount)).font(.headline).monospacedDigit()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    private var limitControls: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 9) {
                HStack {
                    TextField("Limit", text: $draft).frame(width: 116).monospacedDigit()
                        .accessibilityLabel("Sharing limit in \(unit.rawValue)")
                    Picker("Memory unit", selection: Binding(get: { unit }, set: { next in
                        let converted = amount.map(next.format)
                        unit = next
                        draft = converted ?? ""
                    })) {
                        Text("MiB").tag(MemoryUnit.mib)
                        Text("GiB").tag(MemoryUnit.gib)
                    }
                    .pickerStyle(.segmented).labelsHidden().frame(width: 110)
                    Spacer()
                    if let amount {
                        Text(unit == .gib ? "\(amount.formatted()) MiB" : "\(MemoryUnit.gib.format(amount)) GiB")
                            .monospacedDigit().foregroundStyle(.secondary)
                    }
                }
                AmountSlider(draft: $draft, unit: unit, minimum: 1, maximum: budget.ceiling)
                HStack {
                    Text("1 MiB")
                    Spacer()
                    if budget.recommendedMiB > 0 && budget.recommendedMiB <= budget.ceiling {
                        Button("Use recommended · \(Hardware.memory(budget.recommendedMiB))") {
                            draft = unit.format(budget.recommendedMiB)
                        }
                        .buttonStyle(.link)
                    }
                    Spacer()
                    Text(budget.ceiling > 0 ? Hardware.memory(budget.ceiling) : "Paused")
                }
                .font(.callout).monospacedDigit()
                if model.snapshot?.clusterModels?.contains(where: { $0.id == WholeBenchmarkReport.modelID }) == true {
                    Button("Use 4,096 MiB for the Qwen3 benchmark") {
                        guard model.ready, budget.benchmarkMemoryIssue == nil else { return }
                        draft = unit.format(MemoryBudget.benchmarkMiB)
                    }
                    .disabled(!model.ready || budget.benchmarkMemoryIssue != nil)
                    .help(budget.benchmarkMemoryIssue ?? "Sets the draft only. Choose Save limit to apply it to all workloads.")
                    if let issue = budget.benchmarkMemoryIssue, budget.ceiling > 0 {
                        Text(issue).font(.callout).foregroundStyle(.secondary)
                    }
                }
            }
            VStack(alignment: .leading, spacing: 6) {
                Text(advice).fontWeight(.medium)
                Text("Ramo reserves one eighth of RAM for this Mac, with a minimum of 512 MiB. The recommendation uses 70% of the remaining budget. Amounts above it carry higher risk.")
                    .font(.callout).foregroundStyle(.secondary)
                if model.hasSessions { Text("Changing this limit ends all sessions.").foregroundStyle(.orange) }
            }
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var diagnostics: some View {
        let fingerprint = model.snapshot?.fingerprint ?? ""
        let enabled = model.snapshot?.diagnosticsEnabled == true
        return VStack(alignment: .leading, spacing: 6) {
            Toggle("Share memory diagnostics", isOn: Binding(get: { enabled }, set: { next in
                diagnosticsRequested = true
                diagnosticsFailed = !model.setDiagnostics(next, fingerprint: fingerprint)
            }))
            .toggleStyle(.switch).controlSize(.small).fontWeight(.medium)
            .disabled(!model.canSetDiagnostics(!enabled, fingerprint: fingerprint))
            if model.snapshot?.diagnosticsEnabled == nil {
                Text("Requires a saved identity and a compatible Ramo agent.")
            } else {
                Text("While offering memory, only trusted computers on selected networks can request available memory, host reserve, live maximum, pressure status and the saved limit, even before a grant. Discovery never includes these readings.")
                Text("This switch saves immediately and persists across restarts.").fontWeight(.medium)
                if diagnosticsFailed {
                    Text("Keep this sheet in front and try again.").foregroundStyle(.orange)
                } else if let error = model.accessError {
                    Text(verbatim: error).foregroundStyle(.orange)
                } else if diagnosticsRequested, !model.notice.isEmpty {
                    Text(verbatim: model.notice).foregroundStyle(.primary)
                }
            }
        }
        .font(.callout).foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .padding(12).background(.quinary, in: RoundedRectangle(cornerRadius: 10))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Sharing limit").font(.system(.title2, design: .rounded).bold())
                Spacer()
                RiskLabel(budget: budget, amount: amount)
            }
            HStack(spacing: 10) {
                statistic("Available now", budget.availableMiB)
                statistic("Host reserve", budget.reserveMiB)
                statistic("Live maximum", budget.ceiling)
                statistic("Saved limit", model.snapshot?.limit ?? 0)
            }
            .padding(12).background(.quinary, in: RoundedRectangle(cornerRadius: 10))
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    limitControls
                    diagnostics
                }
                .padding(.horizontal, 4)
                .padding(.vertical, 6)
            }
            .frame(height: min(390, max(180, (NSScreen.main?.visibleFrame.height ?? 700) - 300)))
            .scrollBounceBehavior(.basedOnSize)
            Divider()
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save limit") {
                    guard valid, let amount else { return }
                    if amount != model.sharingLimit { model.setLimit(amount) }
                    dismiss()
                }
                .buttonStyle(.borderedProminent).disabled(!valid)
            }
        }
        .padding(24).frame(width: 520)
    }
}

@MainActor
struct RequestSheet: View {
    @ObservedObject var model: DiscoveryModel
    let peer: PeerInfo?
    @Binding private var queuedRequest: (@MainActor () -> Void)?
    @Environment(\.dismiss) private var dismiss
    @State private var selected: String
    @State private var address = ""
    @State private var port = ""
    @State private var workload = Workload.memory
    @State private var permissions = ComputeConsent()
    @State private var draft = "256"
    @State private var unit = MemoryUnit.mib
    @State private var seconds = "600"
    @State private var unlimited = true

    init(model: DiscoveryModel, peer: PeerInfo?, queuedRequest: Binding<(@MainActor () -> Void)?>) {
        self.model = model
        self.peer = peer
        _queuedRequest = queuedRequest
        _selected = State(initialValue: peer == nil ? (model.enabled.first?.id ?? "") : "")
    }

    private var livePeer: PeerInfo? {
        guard let peer else { return nil }
        return model.peers.first { $0.id == peer.id }
    }
    private var links: [LinkInfo] {
        guard peer != nil else { return model.enabled }
        guard let live = livePeer, live.available, live.compatible else { return [] }
        return model.enabled.filter { live.links.contains($0.id) }
    }
    private var ip: String { address.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var validIP: Bool { DiscoveryModel.numeric(ip, on: selected) }
    private var canRequest: Bool {
        guard model.canRequest, !links.isEmpty, let amount = unit.parse(draft), amount >= workload.minimumMiB,
              seconds.within(600) != nil, permissions.allows(workload, adaptive: permissions.adaptive) else { return false }
        let hasLink = links.contains { $0.id == selected }
        if let livePeer { return model.canRequest(livePeer) && (selected.isEmpty || hasLink) }
        return hasLink && validIP && port.within(65535) != nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(verbatim: livePeer?.name ?? peer?.name ?? "Enter address").font(.system(.title2, design: .rounded).bold())
            if let livePeer {
                Text(verbatim: "\(livePeer.softwareSummary) · \(livePeer.protocolStatus)")
                    .font(.callout).monospacedDigit().fixedSize(horizontal: false, vertical: true)
            }
            Text(peer == nil ? "Enter the IP address and port from the other computer. Trusted connections can resume automatically." :
                    "Discovery details are unverified. Ramo checks the fingerprint before reconnecting automatically to a trusted computer.")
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
            if livePeer?.compatible == false {
                Text("Use compatible Ramo versions on both computers.")
            } else if links.isEmpty {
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
            Limits(draft: $draft, unit: $unit, seconds: $seconds, minMiB: workload.minimumMiB,
                   maxMiB: MemoryBudget.protocolLimit, maxSeconds: 600)
            Toggle("Stay connected if trusted", isOn: $unlimited).toggleStyle(.checkbox)
            if unlimited {
                Text("If the provider trusts this Mac, the session has no time limit. Otherwise the duration above applies.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Connect") {
                    guard canRequest, let amount = unit.parse(draft),
                          let duration = seconds.within(600) else { return }
                    if let peer {
                        queuedRequest = { [model, selected, workload, permissions, unlimited] in
                            model.request(peer.id, link: selected, mib: amount, seconds: duration,
                                          workload: workload, permissions: permissions, unlimited: unlimited)
                        }
                    } else if let number = port.within(65535) {
                        queuedRequest = { [model, ip, selected, workload, permissions, unlimited] in
                            model.manual(ip, port: UInt16(number), on: selected, mib: amount, seconds: duration,
                                         workload: workload, permissions: permissions, unlimited: unlimited)
                        }
                    }
                    dismiss()
                }
                .keyboardShortcut(.defaultAction).disabled(!canRequest)
            }
        }
        .padding(24).frame(width: 440)
    }
}
