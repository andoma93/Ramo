import SwiftUI

// Keep the app's visual identity independent of the system's accent setting.
enum RamoStyle {
    static let pine = Color(red: 16 / 255, green: 59 / 255, blue: 51 / 255)
    static let mint = Color(red: 129 / 255, green: 246 / 255, blue: 196 / 255)
    static let teal = Color(red: 8 / 255, green: 123 / 255, blue: 100 / 255)
    static let heading = Font.system(size: 27, weight: .bold, design: .rounded)
    static let title = Font.system(.title2, design: .rounded, weight: .bold)
}

private struct RamoMark: View {
    let size: CGFloat
    private static let artwork = Bundle.main.url(forResource: "Mark", withExtension: "png")
        .flatMap { NSImage(contentsOf: $0) }
    var body: some View {
        if let artwork = Self.artwork {
            Image(nsImage: artwork).resizable().interpolation(.high).scaledToFit()
                .frame(width: size, height: size)
                .accessibilityHidden(true)
        } else {
            Image(systemName: "point.3.connected.trianglepath.dotted").font(.title2)
                .frame(width: size, height: size).foregroundStyle(RamoStyle.mint)
                .background(RamoStyle.pine, in: RoundedRectangle(cornerRadius: size * 0.22))
                .accessibilityHidden(true)
        }
    }
}

private struct NetworkIllustration: View {
    let accent: Color
    var body: some View {
        ZStack {
            ForEach([116.0, 174.0], id: \.self) { side in
                Circle().stroke(accent.opacity(0.14), lineWidth: 1)
                    .frame(width: side, height: side)
            }
            Circle().fill(accent.opacity(0.06)).frame(width: 116, height: 116)
            Path { path in
                path.move(to: CGPoint(x: 28, y: 58))
                path.addLine(to: CGPoint(x: 136, y: 90))
                path.addLine(to: CGPoint(x: 244, y: 51))
                path.move(to: CGPoint(x: 136, y: 90))
                path.addLine(to: CGPoint(x: 210, y: 153))
            }
            .stroke(accent.opacity(0.55), style: StrokeStyle(lineWidth: 2, lineCap: .round, dash: [2, 6]))
            node("desktopcomputer").offset(x: -108, y: -32)
            node("laptopcomputer").offset(x: 108, y: -39)
            node("memorychip").offset(x: 74, y: 63)
            RamoMark(size: 68)
                .overlay(RoundedRectangle(cornerRadius: 16).stroke(accent.opacity(0.45)))
                .shadow(color: .black.opacity(0.14), radius: 8, y: 5)
        }
        .frame(width: 272, height: 180).accessibilityHidden(true)
    }

    private func node(_ symbol: String) -> some View {
        Image(systemName: symbol).font(.system(size: 19, weight: .medium))
            .foregroundStyle(accent).frame(width: 44, height: 44)
            .background(RamoStyle.pine, in: Circle())
            .overlay(Circle().stroke(accent.opacity(0.26)))
    }
}

private enum Panel: Identifiable {
    case devices, clusterModels, question, openCode, quota, local, request(PeerInfo?)
    case rename, editCluster(ClusterGroup?)

    var id: String {
        switch self {
        case .rename: "rename"
        case .editCluster(let group): "group-" + (group?.id ?? "new")
        case .devices: "devices"
        case .clusterModels: "clusterModels"
        case .question: "question"
        case .openCode: "openCode"
        case .quota: "quota"
        case .local: "local"
        case .request(let peer): peer?.id ?? "manual"
        }
    }
}

private enum Workspace {
    case nearby, activity, settings
}

// Discovery can suggest a next step. It cannot establish trust, confirm a
// remote model or authorize a download. All actions keep their normal review.
enum HomeAction: Equatable {
    case waiting, offline, networks, browse, pair, choose, manage, progress, ask(String), answer(String)

    @MainActor init(_ model: DiscoveryModel) {
        guard model.ready else { self = .waiting; return }
        let models = model.snapshot?.clusterModels ?? []
        if models.contains(where: \.busy) { self = .progress; return }
        if model.networks.isEmpty { self = .offline; return }
        if model.enabled.isEmpty { self = .networks; return }
        if !model.browsing { self = .browse; return }
        if let item = DevicesSheet.questionModel(model) {
            if let result = model.snapshot?.generation, result.model == item.id, result.tokens > 0 {
                self = .answer(item.displayName)
            } else {
                self = .ask(item.displayName)
            }
        } else if model.cluster != nil && model.clusterNodes.isEmpty && model.remembersSettings &&
                  !models.contains(where: { $0.large && $0.enabled }) {
            self = .pair
        } else {
            self = models.contains { $0.large && $0.enabled } ? .manage : .choose
        }
    }

    var opensQuestion: Bool {
        switch self {
        case .ask, .answer: true
        default: false
        }
    }

    var actionLabel: String? {
        switch self {
        case .waiting, .pair: nil
        case .networks: "Choose networks"
        case .browse: "Start browsing"
        case .offline, .choose: "Choose a model"
        case .manage: "Manage models"
        case .progress: "View progress"
        case .ask: "Ask a question"
        case .answer: "View answer"
        }
    }
}

@MainActor
struct NearbyView: View {
    @Environment(\.colorScheme) private var scheme
    private var accent: Color { scheme == .dark ? RamoStyle.mint : RamoStyle.teal }
    private var ink: Color { scheme == .dark ? .primary : RamoStyle.pine }
    @ObservedObject var model: DiscoveryModel
    @State private var panel: Panel?
    @State private var queuedRequest: (@MainActor () -> Void)?
    @State private var showingHardware = false
    @State private var showNetworks = false
    @State private var workspace = Workspace.nearby
    @State private var targetSession: String?

    private var status: String {
        guard model.ready else { return model.pressure ? "Sharing paused" : "Starting Ramo" }
        if model.snapshot?.generation?.running == true { return "Generating" }
        if model.snapshot?.connecting == true { return "Connecting" }
        let sessions = ClusterReport(snapshot: model.snapshot).connections.count
        if sessions > 0 { return sessions == 1 ? "1 active session" : "\(sessions) active sessions" }
        guard !model.enabled.isEmpty else { return "Disconnected" }
        guard model.browsing else { return model.offering ? "Offering memory" : "Browsing off" }
        let count = model.peers.filter(\.available).count
        if count == 0 { return "Looking nearby" }
        return count == 1 ? "1 computer nearby" : "\(count) computers nearby"
    }

    private func showNearby(_ session: Session? = nil) {
        targetSession = session?.id
        workspace = .nearby
    }

    private func jump(_ key: Session.ReviewKey, in proxy: ScrollViewProxy) {
        if workspace != .nearby {
            targetSession = key.id
            workspace = .nearby
        } else {
            proxy.scrollTo(key, anchor: .top)
        }
    }

    var body: some View {
        ScrollViewReader { proxy in
            VStack(spacing: 0) {
                header
                if let task = model.snapshot?.generation, task.running {
                    HStack(spacing: 10) {
                        ProgressView().controlSize(.small).accessibilityLabel("Generating an answer")
                        Text(verbatim: task.status).font(.callout).monospacedDigit()
                            .fixedSize(horizontal: false, vertical: true)
                        Spacer()
                        Button("View progress") { panel = .clusterModels }
                        Button("Stop", role: .destructive) { model.stopGeneration() }
                    }
                    .padding(.horizontal, 24).padding(.bottom, 12)
                }
                Divider()
                ScrollView {
                    VStack(alignment: .leading, spacing: 18) {
                        if model.snapshot?.persistent == false {
                            Label("Temporary identity. Pairings won’t be saved.", systemImage: "exclamationmark.triangle")
                                .font(.callout).foregroundStyle(.secondary)
                        }
                        if !model.notice.isEmpty {
                            Label(model.notice, systemImage: "info.circle")
                                .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                                .padding(12)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(accent.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
                        }
                        switch workspace {
                        case .nearby:
                            nearby.onAppear {
                                guard let targetSession else { return }
                                self.targetSession = nil
                                if let incoming = model.snapshot?.incoming, incoming.id == targetSession {
                                    proxy.scrollTo(incoming.reviewKey, anchor: .top)
                                } else if let other = model.providers.first(where: { $0.id == targetSession }) {
                                    proxy.scrollTo(other.reviewKey, anchor: .top)
                                }
                            }
                        case .activity: ClusterDashboard(model: model, openSession: showNearby)
                        case .settings: preferences
                        }
                    }
                    .frame(maxWidth: 840, alignment: .leading)
                    .padding(24)
                    .frame(maxWidth: .infinity)
                }
                .id(workspace)
                .scrollIndicators(model.pending == nil ? .automatic : .visible)
                if model.providingBenchmark {
                    footer { WholeBenchmarkStatus(model: model) }
                } else if workspace == .nearby, let pending = model.pending, model.accessError == nil {
                    footer {
                        Text("Review the request before you share.")
                        Spacer()
                        Button {
                            proxy.scrollTo(pending.reviewKey, anchor: .bottom)
                        } label: {
                            Label("Show approval controls", systemImage: "arrow.down.circle")
                        }
                        .buttonStyle(.link)
                    }
                } else if model.accessError != nil || model.snapshot?.retryAccess == true {
                    footer {
                        Label("Automatic access paused", systemImage: "exclamationmark.shield")
                        Spacer()
                        Button("Review access…") { panel = .devices }.buttonStyle(.link)
                    }
                }
                sharing
            }
            .onChange(of: model.providers.filter { !model.submitted($0) }.map(\.reviewKey)) { old, current in
                guard model.pending == nil, let review = current.first(where: {
                    ["verify", "offer"].contains($0.state) && !old.contains($0)
                }) else { return }
                jump(review, in: proxy)
            }
            .onChange(of: model.review) { _, _ in
                panel = nil
                if let s = model.pending { jump(s.reviewKey, in: proxy) }
            }
            .onChange(of: model.pending?.reviewKey) { _, key in
                if let key, workspace == .nearby || key.workload == .stage { jump(key, in: proxy) }
            }
        }
        .background(Color(nsColor: .textBackgroundColor))
        .frame(minWidth: 790, idealWidth: 940, minHeight: 570, idealHeight: 670)
        .tint(accent)
        .navigationTitle("Ramo")
        .sheet(item: $panel, onDismiss: {
            // Return focus before a fast TLS response reaches the foreground check.
            let request = queuedRequest
            queuedRequest = nil
            if let request {
                showNearby()
                request()
            }
        }) { item in
            switch item {
            case .rename: ClusterEditor(model: model, rename: true)
            case .editCluster(let group): ClusterEditor(model: model, group: group)
            case .devices: DevicesSheet(model: model)
            case .clusterModels: DevicesSheet(model: model, showingModels: true)
            case .question: DevicesSheet(model: model, showingModels: true, startQuestion: true)
            case .openCode: DevicesSheet(model: model, showingModels: true, reviewOpenCode: true)
            case .quota: QuotaSheet(model: model)
            case .local: LocalModelSheet(model: model)
            case .request(let peer): RequestSheet(model: model, peer: peer, queuedRequest: $queuedRequest)
            }
        }
        .onChange(of: model.ready) { _, ready in if !ready { panel = nil } }
    }

    private var header: some View {
        HStack(spacing: 12) {
            if workspace == .nearby {
                RamoMark(size: 40)
                Text("Ramo").font(RamoStyle.heading).tracking(-0.7).foregroundStyle(ink)
            } else {
                Button { showNearby() } label: {
                    Label("Home", systemImage: "chevron.left")
                }
                .buttonStyle(.borderless)
                Text(workspace == .activity ? "Activity" : "Settings")
                    .font(RamoStyle.title).foregroundStyle(ink)
            }
            HStack(spacing: 6) {
                Circle().fill(model.ready && (model.browsing || model.offering) ? accent : Color.secondary)
                    .frame(width: 7, height: 7).accessibilityHidden(true)
                Text(status).font(.callout).monospacedDigit().foregroundStyle(.secondary)
            }
            Spacer(minLength: 4)
            if let pending = model.pending {
                Button("Pending · \(pending.remaining) sec") { model.reviewPending() }
                    .monospacedDigit().buttonStyle(.borderedProminent)
                    .help("Jump to the incoming request")
            }
            if workspace != .activity {
                Button { workspace = .activity } label: {
                    Label("Activity", systemImage: "waveform.path.ecg")
                }
                .help("See cluster sessions and measured connections")
            }
            if workspace != .settings {
                Button { workspace = .settings } label: {
                    Label("Settings", systemImage: "slider.horizontal.3")
                }
                .help("Networks, trusted computers, models and OpenCode")
            }
        }
        .controlSize(.large).frame(minHeight: 40)
        .padding(.horizontal, 24).padding(.vertical, 16)
    }

    private var nearby: some View {
        VStack(alignment: .leading, spacing: 18) {
            if let session = model.snapshot?.incoming {
                SessionCard(model: model, session: session, incoming: true)
                    .id(session.reviewKey)
            }
            ForEach(model.providers.sorted { !$0.granted && $1.granted }) { session in
                SessionCard(model: model, session: session, incoming: false)
                    .id(session.reviewKey)
            }
            if let cluster = model.cluster, model.remembersSettings,
               !model.clusterNodes.isEmpty || !cluster.groups.isEmpty {
                clusterBar(cluster)
            }
            if !model.hasSessions { startCard(HomeAction(model)) }
            if model.ready && model.browsing && !model.enabled.isEmpty {
                nearbyComputers
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func clusterBar(_ cluster: ClusterState) -> some View {
        let group = model.activeCluster
        let nodes = model.clusterNodes.filter { group?.members.contains($0.id) ?? cluster.activeID.isEmpty }
        let online = nodes.filter(\.online)
        let names = online.prefix(2).map(\.title).joined(separator: ", ")
        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                Image(systemName: "point.3.connected.trianglepath.dotted").foregroundStyle(accent).font(.title2)
                    .accessibilityHidden(true)
                if cluster.groups.isEmpty {
                    Text(nodes.isEmpty ? "Pair a computer" : "All trusted computers")
                        .font(RamoStyle.title).accessibilityAddTraits(.isHeader)
                } else {
                    Menu {
                        Button { model.selectCluster(nil) } label: {
                            Label("All trusted computers", systemImage: cluster.activeID.isEmpty ? "checkmark" : "desktopcomputer")
                        }
                        Divider()
                        ForEach(cluster.groups) { choice in
                            Button { model.selectCluster(choice) } label: {
                                Label(choice.name, systemImage: choice.id == cluster.activeID ? "checkmark" : "square.stack")
                            }
                        }
                    } label: {
                        Text(verbatim: group?.name ?? "All trusted computers").font(RamoStyle.title).lineLimit(1)
                    }
                    .frame(maxWidth: 280, alignment: .leading)
                    .accessibilityLabel("Active cluster").accessibilityValue(group?.name ?? "All trusted computers")
                    .disabled(!model.canEditCluster)
                }
                Spacer(minLength: 4)
                if let group {
                    Button("Edit…") { panel = .editCluster(group) }
                        .disabled(!model.canEditCluster).accessibilityLabel("Edit cluster")
                }
                if !model.clusterNodes.isEmpty {
                    Button { panel = .editCluster(nil) } label: {
                        Label("New cluster", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!model.canEditCluster || cluster.groups.count >= 16)
                }
            }
            if !nodes.isEmpty {
                DisclosureGroup {
                    VStack(alignment: .leading, spacing: 10) {
                        ForEach(nodes) { node in
                            HStack {
                                Image(systemName: node.os == "macOS" ? "laptopcomputer" : "desktopcomputer")
                                    .foregroundStyle(accent).accessibilityHidden(true)
                                Text(verbatim: node.title).fontWeight(.medium)
                                Text(verbatim: String(node.id.prefix(8))).font(.caption.monospaced()).foregroundStyle(.secondary)
                                Spacer()
                                Text(verbatim: node.details).font(.callout).foregroundStyle(.secondary)
                            }
                        }
                        if let group {
                            Button("Borrow 1 MiB") { model.testCluster(group) }
                                .disabled(!model.canTestCluster)
                                .help("Test automatic routing. Choose Stop to release the memory.")
                        }
                    }
                    .padding(.top, 8)
                } label: {
                    HStack {
                        Text("\(online.count) of \(nodes.count) online").monospacedDigit().fixedSize()
                        if !names.isEmpty {
                            Text(verbatim: "· " + names + (online.count > 2 ? " +\(online.count - 2)" : ""))
                                .lineLimit(1).truncationMode(.middle)
                        }
                    }
                    .foregroundStyle(.secondary)
                }
            }
        }
    }

    @ViewBuilder private var nearbyComputers: some View {
        let known = Set(model.clusterNodes.map(\.peer).filter { !$0.isEmpty })
        let nearby = model.peers.filter { !known.contains($0.id) }
        if !nearby.isEmpty || model.clusterNodes.isEmpty {
            VStack(alignment: .leading, spacing: 12) {
                Text("Nearby").font(.headline).foregroundStyle(ink).accessibilityAddTraits(.isHeader)
                if nearby.isEmpty {
                    Label("Open Ramo on another computer on the same network.", systemImage: "antenna.radiowaves.left.and.right")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                } else {
                    ForEach(nearby) { peer in peerCard(peer) }
                }
            }
        }
    }

    private func startCard(_ action: HomeAction) -> some View {
        let copy = introduction(action)
        return HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 12) {
                Text(copy.title).font(RamoStyle.heading).tracking(-0.5)
                    .foregroundStyle(.white).accessibilityAddTraits(.isHeader)
                Text(copy.detail).font(.body).foregroundStyle(.white.opacity(0.88))
                    .fixedSize(horizontal: false, vertical: true)
                if let label = action.actionLabel {
                    HStack(spacing: 14) {
                        Button { perform(action) } label: {
                            HStack(spacing: 8) {
                                if action == .progress { ProgressView().controlSize(.small) }
                                Text(label).fontWeight(.semibold)
                                Image(systemName: "arrow.right").font(.callout.bold()).accessibilityHidden(true)
                            }
                            .padding(.horizontal, 16).padding(.vertical, 10)
                            .foregroundStyle(RamoStyle.pine)
                            .background(RamoStyle.mint, in: RoundedRectangle(cornerRadius: 11))
                        }
                        .buttonStyle(.plain)
                        if action.opensQuestion {
                            Button("Models…") { panel = .clusterModels }
                                .buttonStyle(.plain).foregroundStyle(.white)
                                .help("Manage cluster models and OpenCode")
                        }
                    }
                    .padding(.top, 6)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            NetworkIllustration(accent: RamoStyle.mint)
        }
        .padding(.horizontal, 30).padding(.vertical, 16)
        .background(LinearGradient(colors: [RamoStyle.pine, Color(red: 0.06, green: 0.31, blue: 0.26)],
                                   startPoint: .topLeading, endPoint: .bottomTrailing),
                    in: RoundedRectangle(cornerRadius: 20))
    }

    private func introduction(_ action: HomeAction) -> (title: String, detail: String) {
        switch action {
        case .waiting:
            return model.pressure ? ("Sharing paused", "Memory pressure is high on this Mac.") :
                ("Waiting for Ramo", "Checking this Mac and your saved settings.")
        case .offline:
            return ("Connect another computer", "Join Wi-Fi or connect a cable. You can set up a model while you wait.")
        case .networks:
            return ("Choose a network", "Select where to look for nearby computers. You control what this Mac shares.")
        case .browse:
            return ("Find nearby computers", "Connect to trusted computers and discover new ones on selected networks.")
        case .pair:
            return ("Pair a computer", "Choose Pair below and compare fingerprints on both screens. Trust each computer once to use it in a cluster.")
        case .choose:
            return ("Choose a model", "Enable the same model on the computers you want to use. Ramo handles the connections.")
        case .manage:
            if model.cluster != nil {
                return ("Your models", "Open a model to ask a question or check its setup.")
            }
            if model.snapshot?.clusterModels?.contains(where: { $0.large && $0.enabled && !model.candidates(for: $0.id).isEmpty }) == true {
                if model.trustedComputers.isEmpty {
                    return ("Pair your computers", "Choose Pair below and verify the fingerprints on both computers.")
                }
                return ("Your models", "Open a model to ask a question or check its setup.")
            }
            return ("Waiting for a compatible computer", "Both computers need the same model enabled. Each can prepare its own copy.")
        case .progress:
            return ("Updating model files", "Check progress and manage files on this Mac.")
        case .ask(let name):
            if model.cluster != nil {
                return (name, "Ramo runs on this Mac and uses trusted computers when they can help.")
            }
            return (name, "Ramo chooses an available computer for each request.")
        case .answer(let name):
            return (name, "Read your last answer or ask a new question.")
        }
    }

    private func perform(_ action: HomeAction) {
        switch action {
        case .waiting, .pair: break
        case .networks:
            showNetworks = true
            workspace = .settings
        case .browse: model.setBrowsing(true)
        case .ask, .answer: panel = .question
        case .choose, .manage, .progress, .offline: panel = .clusterModels
        }
    }

    @ViewBuilder
    private func footer<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        Divider()
        HStack(content: content)
            .foregroundStyle(.secondary).font(.callout)
            .padding(.horizontal, 24).padding(.vertical, 12)
    }

    private var sharing: some View {
        let cluster = model.cluster
        let risk = ClusterRisk(rawValue: cluster?.risk ?? "") ?? .mediumHigh
        let name = cluster?.nodeName.isEmpty == false ? cluster?.nodeName ?? model.alias : model.alias
        return VStack(spacing: 0) {
            Divider()
            HStack(spacing: 16) {
                Image(systemName: "laptopcomputer").font(.title2).foregroundStyle(accent)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Button { panel = .rename } label: {
                        HStack(spacing: 6) {
                            Text(verbatim: name).font(.headline).lineLimit(1).truncationMode(.middle)
                            Image(systemName: "pencil").font(.callout)
                        }
                    }
                    .buttonStyle(.plain).disabled(!model.canEditCluster)
                    .accessibilityLabel("Rename this Mac").accessibilityValue(name)
                    .help("Choose the name shown to trusted computers")
                    Group {
                        if !model.offering {
                            Text("Disconnected")
                        } else if let incoming = model.snapshot?.incoming {
                            Text(incoming.granted ? "Sharing \(Hardware.memory(incoming.mib))" : "Incoming request")
                        } else if model.budget.ceiling == 0 {
                            Label(model.budget.pauseLabel, systemImage: "pause.circle")
                        } else if cluster?.capacityMiB == 0 {
                            Text("No capacity available")
                        } else {
                            Text("Up to \(Hardware.memory(cluster?.capacityMiB ?? model.sharingLimit)) on demand")
                                .monospacedDigit()
                        }
                    }
                    .foregroundStyle(.secondary).font(.callout)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                if model.offering && model.notificationWarning {
                    Image(systemName: "bell.slash").foregroundStyle(.secondary)
                        .accessibilityLabel("Alerts off").help("Alerts off. Check Pending for requests.")
                }
                Picker("Risk", selection: Binding(get: { risk }, set: { model.setRisk($0) })) {
                    ForEach(ClusterRisk.allCases, id: \.self) { choice in
                        Text(choice.title).tag(choice)
                    }
                }
                .pickerStyle(.menu).fixedSize()
                .accessibilityLabel("Memory risk").disabled(!model.canEditCluster || cluster?.managed != true)
                .help("Use up to \(risk.percent)% of the live maximum. Higher risk leaves less room for other apps.")
                Button { panel = .quota } label: {
                    Image(systemName: "info.circle").font(.title3)
                }
                .buttonStyle(.borderless).disabled(!model.ready)
                .accessibilityLabel("Memory diagnostics").help("Memory diagnostics and risk levels")
            }
            .padding(.horizontal, 24).padding(.vertical, 16)
            .background(accent.opacity(0.05))
        }
    }

    private func setting(_ name: String, icon: String, value: String, panel target: Panel) -> some View {
        Button { panel = target } label: {
            HStack(spacing: 12) {
                Image(systemName: icon).foregroundStyle(accent).frame(width: 22).accessibilityHidden(true)
                Text(name).fontWeight(.medium)
                Spacer()
                Text(value).foregroundStyle(.secondary).font(.callout)
                Image(systemName: "chevron.right").foregroundStyle(.secondary).font(.caption).accessibilityHidden(true)
            }
            .padding(.horizontal, 18).padding(.vertical, 12).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(name).accessibilityValue(value)
    }

    private var preferences: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("On selected networks, trusted computers can use this Mac’s available resources automatically.")
                        .fixedSize(horizontal: false, vertical: true).foregroundStyle(.secondary)
                    Spacer()
                    Button("Disconnect all", role: .destructive) { model.reset(saveSettings: true) }
                        .disabled(!model.ready || (model.enabled.isEmpty && !model.hasSessions))
                        .help("End all sessions and deselect every network")
                }
                Divider()
                networks
            }
            .padding(18).background(accent.opacity(0.055), in: RoundedRectangle(cornerRadius: 14))
            VStack(spacing: 0) {
                setting("Fingerprint & devices…", icon: "checkmark.shield",
                        value: "\(model.trustedComputers.count) trusted", panel: .devices)
                    .disabled(model.snapshot == nil)
                    .help("Review saved permissions and revoke access")
                Divider().padding(.leading, 50)
                let enabled = model.snapshot?.clusterModels?.filter(\.enabled).count ?? 0
                setting("Cluster models…", icon: "square.stack.3d.up", value: "\(enabled) enabled", panel: .clusterModels)
                    .disabled(model.snapshot?.clusterModels?.isEmpty != false)
                if let status = model.snapshot?.openCode {
                    Divider().padding(.leading, 50)
                    setting("OpenCode…", icon: "chevron.left.forwardslash.chevron.right",
                            value: status.active ? "On" : status.enabled ? "Paused" : "Off", panel: .openCode)
                        .help(status.status)
                }
            }
            .background(accent.opacity(0.055), in: RoundedRectangle(cornerRadius: 14))
            VStack(alignment: .leading, spacing: 16) {
                DisclosureGroup("Advanced") {
                    VStack(alignment: .leading, spacing: 14) {
                        Button { panel = .request(nil) } label: {
                            Label("Enter address…", systemImage: "plus")
                        }
                        .disabled(!model.canRequest)
                        .help("Use an address and port on a selected network")
                        ForEach(model.peers) { peer in
                            Button("Request resources from \(peer.name)…") { panel = .request(peer) }
                                .disabled(!model.canRequest(peer))
                        }
                        Button { panel = .local } label: {
                            Label("Local model…", systemImage: "text.bubble")
                        }
                        .disabled(!model.ready || model.configuring || model.hasSessions || model.localRunActive ||
                                  model.providingBenchmark || model.snapshot?.connecting == true)
                        .help(model.hasSessions ? "End all sessions to run a local model" :
                                  "Generate text on this Mac using a trusted Python environment")
                        hardwareDetails
                        if model.remembersSettings {
                            Text("Ramo remembers your networks, clusters and risk level.")
                                .foregroundStyle(.secondary).font(.callout)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, 12)
                }
            }
            .buttonStyle(.borderless).foregroundStyle(accent)
            .font(.system(size: 14, weight: .medium))
            Divider()
            Text("This Mac · \(model.alias)").textSelection(.enabled).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private var hardwareDetails: some View {
        if let hardware = model.snapshot?.hardware {
            Button { showingHardware = true } label: {
                Label("CPU & memory…", systemImage: "cpu")
            }
            .popover(isPresented: $showingHardware, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 14) {
                    Label("This Mac", systemImage: "desktopcomputer").font(.headline)
                    HardwareRows(hardware: hardware, local: true)
                    Divider()
                    VStack(alignment: .leading, spacing: 7) {
                        Label("CPU · Built-in benchmark and scheduler", systemImage: "cpu")
                        if let name = model.metalName {
                            Label("Metal device · \(name)", systemImage: "checkmark.circle")
                                .foregroundStyle(accent)
                        }
                        if let issue = model.expertIssue {
                            Label(issue, systemImage: "minus.circle")
                        } else {
                            Label("Qwen3 sharing uses the built-in Metal helper. No extra setup is needed.", systemImage: "checkmark.circle")
                                .foregroundStyle(accent)
                        }
                        Text("Local model files require a trusted Python environment. GGUF uses the CPU unless you approve Metal offload. CPU and GPU names stay on this Mac.")
                        Text("Current sharing capacity · \(model.budget.ceiling > 0 ? Hardware.memory(model.budget.ceiling) : model.budget.pauseLabel)")
                            .monospacedDigit()
                    }
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                }
                .padding(18).frame(width: 350)
            }
        }
    }

    private var networks: some View {
        DisclosureGroup(isExpanded: $showNetworks) {
            VStack(alignment: .leading, spacing: 15) {
                Text("Select only networks you trust. Ramo compares your selected connections automatically.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if !model.additionalLANs.isEmpty {
                    Button("Select all local networks") {
                        model.selectAllLANs()
                    }
                    .disabled(!model.ready)
                    .help("Connect to trusted computers on all available local networks")
                }
                ForEach(model.networks) { link in
                    Toggle(isOn: Binding(get: { link.enabled }, set: { model.setEnabled(link.id, $0) })) {
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            Image(systemName: model.isWiFi(link.id) ? "wifi" : "cable.connector")
                                .frame(width: 18).foregroundStyle(.secondary).accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(verbatim: model.label(link.id)).fontWeight(.medium)
                                if link.enabled {
                                    Text(verbatim: link.address).textSelection(.enabled)
                                    if link.port > 0 { Text("Port \(String(link.port))").textSelection(.enabled) }
                                }
                            }
                            .font(.callout).fixedSize(horizontal: false, vertical: true)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .toggleStyle(.checkbox).disabled(!model.ready || link.address.isEmpty)
                }
                if model.networks.isEmpty {
                    Text(model.snapshot == nil ? "Waiting for agent" : "No local connections found")
                        .foregroundStyle(.secondary)
                }
            }
            .padding(3).frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            HStack {
                Text("Networks").fontWeight(.medium)
                Spacer()
                Text(networkSummary).foregroundStyle(.secondary).font(.callout)
            }
        }
    }

    private var networkSummary: String {
        if model.enabled.isEmpty { return "None" }
        if model.enabled.count == 1, let link = model.enabled.first {
            return model.label(link.id)
        }
        return "\(model.enabled.count) selected"
    }


    private func peerCard(_ peer: PeerInfo) -> some View {
        let routes = peer.links.map { model.label($0) }
        let existing = model.providers.first { $0.peer == peer.id }
        return HStack(alignment: .top, spacing: 14) {
            DisclosureGroup {
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: peer.softwareSummary)
                    Text(verbatim: peer.protocolStatus)
                    if !routes.isEmpty { Text(verbatim: routes.joined(separator: "  ·  ")) }
                    Text("Compare fingerprints before you share.")
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 8)
                .font(.callout).foregroundStyle(.secondary)
                .monospacedDigit().textSelection(.enabled)
            } label: {
                HStack(spacing: 12) {
                    Image(systemName: peer.os == "macOS" ? "laptopcomputer" : "desktopcomputer")
                        .font(.title2).foregroundStyle(accent)
                        .frame(width: 42, height: 42).background(accent.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(verbatim: peer.name).font(.headline).foregroundStyle(ink)
                        if !peer.compatible {
                            Label("Incompatible protocol", systemImage: "exclamationmark.triangle")
                                .font(.callout.weight(.medium))
                        } else if !peer.available || routes.isEmpty {
                            Text("Unavailable").foregroundStyle(.secondary)
                        } else {
                            Text(verbatim: [peer.os, "Unverified listing"].compactMap { $0 }.joined(separator: " · "))
                                .font(.callout).foregroundStyle(.secondary)
                        }
                    }
                    .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            if let existing {
                Text(existing.granted ? "Connected" : "Requested").font(.callout).foregroundStyle(accent)
                    .frame(minHeight: 42)
            } else {
                Button(model.cluster != nil ? "Pair" : "Request…") {
                    if model.cluster != nil { model.pair(peer) } else { panel = .request(peer) }
                }
                    .buttonStyle(.borderedProminent).controlSize(.large).frame(minHeight: 42)
                    .disabled(!model.canRequest(peer) || (model.cluster != nil && !model.canPair))
                    .help(peer.compatible ? "Verify this computer using a temporary 1 MiB session" : "Use compatible Ramo versions on both computers.")
                    .accessibilityLabel("Pair with \(peer.name)")
            }
        }
        .padding(14).background(accent.opacity(0.035), in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(accent.opacity(0.18)))
    }
}

@MainActor
private struct ClusterEditor: View {
    @ObservedObject var model: DiscoveryModel
    let group: ClusterGroup?
    let rename: Bool
    let fingerprint: String
    @Environment(\.dismiss) private var dismiss
    @State private var draft: String
    @State private var selected: Set<String>
    @State private var confirmDelete = false
    @State private var failed = false

    init(model: DiscoveryModel, group: ClusterGroup? = nil, rename: Bool = false) {
        self.model = model
        self.group = group
        self.rename = rename
        fingerprint = model.snapshot?.fingerprint ?? ""
        let suggestion = (1...17).map { $0 == 1 ? "My cluster" : "My cluster \($0)" }
            .first { model.uniqueClusterName($0, editing: group) } ?? ""
        _draft = State(initialValue: rename ? (model.cluster?.nodeName ?? "") : (group?.name ?? suggestion))
        let trusted = model.clusterNodes.map(\.id)
        _selected = State(initialValue: Set(group?.members ?? (trusted.count <= 8 ? trusted : [])))
    }

    private var valid: Bool {
        guard model.canEditCluster, fingerprint == model.snapshot?.fingerprint,
              let name = DiscoveryModel.checkedName(draft) else { return false }
        if rename { return name != model.cluster?.nodeName }
        return model.uniqueClusterName(name, editing: group) && (1...8).contains(selected.count) &&
            selected.isSubset(of: Set(model.clusterNodes.map(\.id)))
    }

    private func save() {
        let saved = rename ? model.setNodeName(draft, fingerprint: fingerprint) :
            model.saveCluster(group, name: draft, members: selected, fingerprint: fingerprint)
        if saved { dismiss() } else { failed = true }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(rename ? "Rename this Mac" : group == nil ? "New cluster" : "Edit cluster")
                .font(RamoStyle.title).accessibilityAddTraits(.isHeader)
            TextField(rename ? "Computer name" : "Cluster name", text: $draft)
                .textFieldStyle(.roundedBorder).controlSize(.large).autocorrectionDisabled()
            if DiscoveryModel.checkedName(draft) == nil {
                Text("Use 1–32 printable characters.").foregroundStyle(.orange)
            } else if !rename && !model.uniqueClusterName(draft, editing: group) {
                Text("Choose a different cluster name.").foregroundStyle(.orange)
            }
            if rename {
                Text("Only trusted computers see this name. Nearby computers still see your discovery alias.")
                    .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else {
                members
            }
            if failed {
                Text("Check your saved permissions and bring Ramo to the front, then try again.")
                    .foregroundStyle(.orange)
            }
            Divider()
            HStack {
                if let group {
                    Button("Delete cluster…", role: .destructive) { confirmDelete = true }
                        .disabled(!model.canEditCluster)
                        .confirmationDialog("Delete \(group.name)?", isPresented: $confirmDelete, titleVisibility: .visible) {
                            Button("Delete cluster", role: .destructive) {
                                if model.deleteCluster(group, fingerprint: fingerprint) { dismiss() }
                                else { failed = true }
                            }
                        } message: {
                            Text("Trust stays in place. Without an active cluster, automatic routing can use any trusted computer.")
                        }
                }
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button(rename ? "Rename" : group == nil ? "Create & use" : "Save & use", action: save)
                    .keyboardShortcut(.defaultAction).disabled(!valid)
            }
        }
        .padding(24).frame(width: 510)
        .onChange(of: model.clusterNodes.map(\.id)) { _, current in selected.formIntersection(current) }
    }

    private var members: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Choose up to eight trusted computers. This Mac will use online members automatically. Removing a member keeps its trust.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(model.clusterNodes) { node in
                        Toggle(isOn: Binding(get: { selected.contains(node.id) }, set: { enabled in
                            if enabled { selected.insert(node.id) } else { selected.remove(node.id) }
                        })) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(verbatim: node.title).fontWeight(.medium)
                                Text(verbatim: "\(node.details) · \(node.id.prefix(8))")
                                    .font(.callout).foregroundStyle(.secondary)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .toggleStyle(.checkbox).disabled(selected.count >= 8 && !selected.contains(node.id))
                        .help(node.id)
                    }
                }
                .padding(4)
            }
            .frame(height: min(230, CGFloat(max(1, model.clusterNodes.count)) * 55))
            .scrollBounceBehavior(.basedOnSize)
        }
    }
}
