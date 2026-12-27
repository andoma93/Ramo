import Darwin
import SwiftUI

@MainActor
struct NearbyView: View {
    @ObservedObject var model: DiscoveryModel
    @State private var enteringAddress = false

    private var hasLink: Bool {
        model.networks.contains { $0.enabled && $0.available }
    }

    var body: some View {
        HStack(spacing: 0) {
            sidebar
                .frame(width: 254)
                .background(.regularMaterial)
            Divider()
            VStack(alignment: .leading, spacing: 0) {
                header
                if let notice = model.notice, !notice.isEmpty {
                    Label(notice, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.primary)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                        .padding(.horizontal, 24)
                        .padding(.bottom, 12)
                }
                if model.peers.isEmpty {
                    emptyState
                } else {
                    ScrollView {
                        LazyVStack(spacing: 12) {
                            ForEach(model.peers) { peer in
                                PeerCard(peer: peer)
                            }
                        }
                        .padding(.horizontal, 24)
                        .padding(.vertical, 12)
                    }
                }
                Divider()
                Label("Discovery only. Pairing and memory access are unavailable.",
                      systemImage: "lock")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 24)
                    .padding(.vertical, 14)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(Color(nsColor: .textBackgroundColor))
        }
        .frame(minWidth: 760, idealWidth: 860, minHeight: 560, idealHeight: 600)
        .navigationTitle("Ramo")
        .sheet(isPresented: $enteringAddress) {
            AddressSheet(model: model)
        }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "desktopcomputer")
                    .font(.system(size: 21, weight: .medium))
                    .foregroundStyle(.white)
                    .frame(width: 42, height: 42)
                    .background(.teal.gradient, in: RoundedRectangle(cornerRadius: 12))
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text("This Mac").font(.callout).foregroundStyle(.secondary)
                    Text(verbatim: model.alias)
                        .font(.headline)
                        .lineLimit(2)
                        .textSelection(.enabled)
                        .help(model.alias)
                }
            }
            Divider()
            VStack(alignment: .leading, spacing: 12) {
                Toggle("Browse nearby", isOn: Binding(
                    get: { model.browsing }, set: { model.setBrowsing($0) }
                ))
                .disabled(!hasLink && !model.browsing)
                Toggle("Offer memory", isOn: Binding(
                    get: { model.offering }, set: { model.setOffering($0) }
                ))
                .disabled(!hasLink && !model.offering)
                Text("Offering makes this Mac visible on selected networks. This build cannot approve requests or share memory.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .toggleStyle(.switch)
            .controlSize(.small)
            Divider()
            HStack {
                Text("Networks").font(.headline)
                Spacer()
                Button(action: model.refresh) {
                    Image(systemName: "arrow.clockwise")
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.borderless)
                .keyboardShortcut("r", modifiers: .command)
                .accessibilityLabel("Refresh networks")
                .help("Refresh networks")
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 15) {
                    ForEach(model.networks) { link in
                        Toggle(isOn: Binding(
                            get: { link.enabled },
                            set: { model.setEnabled(link.id, $0) }
                        )) {
                            HStack(alignment: .firstTextBaseline, spacing: 7) {
                                Image(systemName: link.symbol)
                                    .frame(width: 18)
                                    .foregroundStyle(.secondary)
                                    .accessibilityHidden(true)
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(verbatim: link.title).fontWeight(.medium)
                                    Text(verbatim: link.detail)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .toggleStyle(.checkbox)
                        .disabled(!link.available && !link.enabled)
                    }
                    if model.networks.isEmpty {
                        Text("No network connections found.")
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(3)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            Text("Select only networks you trust.")
                .foregroundStyle(.secondary)
                .font(.callout)
        }
        .padding(20)
    }

    private var header: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Nearby").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
                HStack(spacing: 6) {
                    Circle()
                        .fill(model.browsing && hasLink ? Color.green : Color.secondary)
                        .frame(width: 7, height: 7)
                        .accessibilityHidden(true)
                    Text(model.browsing ? (hasLink ? "Browsing selected networks" : "Waiting for a network") : "Browsing off")
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            Button {
                enteringAddress = true
            } label: {
                Label("Enter address…", systemImage: "plus")
            }
            .disabled(!hasLink)
            .help(hasLink ? "Check a peer by IP address and port" : "Select an active network first")
        }
        .padding(24)
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            Image(systemName: hasLink ? "dot.radiowaves.left.and.right" : "network")
                .font(.system(size: 38, weight: .regular))
                .foregroundStyle(.teal)
                .frame(width: 80, height: 80)
                .background(.teal.opacity(0.10), in: Circle())
                .accessibilityHidden(true)
            if !model.networks.contains(where: { $0.available }) {
                Text("Connect to a network").font(.title2.bold())
                Text("Join Wi-Fi, plug in Ethernet, or set up a Thunderbolt bridge. Then refresh the network list.")
                Button("Refresh networks", action: model.refresh)
            } else if !hasLink {
                Text("Choose a network").font(.title2.bold())
                Text("Select a trusted connection in the sidebar. Allow local network access if macOS asks. You can browse without offering memory.")
            } else if !model.browsing {
                Text("Find nearby computers").font(.title2.bold())
                Text("Ramo uses Bonjour on your selected networks. Allow local network access if macOS asks.")
                Button("Start browsing") { model.setBrowsing(true) }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .padding(.top, 6)
            } else {
                Text("Looking for computers").font(.title2.bold())
                Text("Turn on Offer memory on another computer on the same network. Check local network access on both Macs or enter an address directly.")
            }
        }
        .multilineTextAlignment(.center)
        .frame(maxWidth: 340)
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

private struct PeerCard: View {
    let peer: PeerInfo

    private var status: String {
        if !peer.available { return "Unavailable" }
        return peer.compatible ? "Available" : "Incompatible"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Image(systemName: "desktopcomputer")
                    .font(.title2)
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                Text(verbatim: peer.name)
                    .font(.headline)
                    .lineLimit(2)
                    .textSelection(.enabled)
                Spacer()
                Text(status)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(peer.available && peer.compatible ? Color.accentColor : .secondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(.quaternary, in: Capsule())
            }
            if !peer.detail.isEmpty {
                Text(verbatim: peer.detail).foregroundStyle(.secondary)
            }
            if !peer.routes.isEmpty {
                Divider()
                ForEach(peer.routes.indices, id: \.self) { i in
                    Label {
                        Text(verbatim: peer.routes[i])
                            .monospacedDigit()
                            .textSelection(.enabled)
                    } icon: {
                        Image(systemName: "point.topleft.down.to.point.bottomright.curvepath")
                            .foregroundStyle(.secondary)
                    }
                    .font(.callout)
                }
            }
        }
        .padding(16)
        .background(.quinary, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(.quaternary))
    }
}

@MainActor
private struct AddressSheet: View {
    @ObservedObject var model: DiscoveryModel
    @Environment(\.dismiss) private var dismiss
    @State private var selected: String
    @State private var address = ""
    @State private var port = ""
    @State private var submitted = false

    init(model: DiscoveryModel) {
        self.model = model
        let first = model.networks.first { $0.enabled && $0.available }
        _selected = State(initialValue: first?.id ?? "")
    }

    private var links: [LinkInfo] { model.networks.filter { $0.enabled && $0.available } }
    private var ip: String { address.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var validIP: Bool {
        var v4 = in_addr()
        var v6 = in6_addr()
        return !ip.utf8.contains(0) && (inet_pton(AF_INET, ip, &v4) == 1 ||
                                       inet_pton(AF_INET6, ip, &v6) == 1)
    }
    private var number: UInt16? {
        guard port.utf8.allSatisfy({ (48...57).contains($0) }),
              let value = UInt16(port), value > 0 else { return nil }
        return value
    }
    private var canCheck: Bool {
        validIP && number != nil && links.contains { $0.id == selected }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Enter address").font(.title2.bold())
            Text("Check a single computer directly. Use the IP address and port shown by Ramo on the other computer.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 12) {
                GridRow {
                    Text("Network")
                    Picker("Network", selection: $selected) {
                        ForEach(links) { link in
                            Text(verbatim: link.title).tag(link.id)
                        }
                        if !links.contains(where: { $0.id == selected }) {
                            Text(links.isEmpty ? "No active network" : "Choose a network").tag(selected)
                        }
                    }
                    .labelsHidden()
                    .disabled(links.isEmpty)
                }
                GridRow {
                    Text("IP address")
                    TextField("IPv4 or IPv6", text: $address)
                        .accessibilityLabel("IP address")
                }
                GridRow {
                    Text("Port")
                    TextField("1–65535", text: $port)
                        .accessibilityLabel("Port")
                }
            }
            .onChange(of: links.map(\.id)) { _, ids in
                if !ids.contains(selected) { selected = "" }
            }
            .onChange(of: [selected, address, port]) { _, _ in submitted = false }
            if links.isEmpty {
                Text("Select an active network in the sidebar to check an address.")
            } else if !ip.isEmpty && !validIP {
                Text("Enter a numeric IPv4 or IPv6 address without a port or zone suffix.")
            } else if !port.isEmpty && number == nil {
                Text("Enter a port between 1 and 65535.")
            } else if submitted {
                Text(verbatim: model.manualStatus ?? "Checking address…")
                    .textSelection(.enabled)
            }
            HStack {
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Check address") {
                    guard canCheck, let number else { return }
                    submitted = true
                    model.checkAddress(ip, port: number, on: selected)
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!canCheck)
            }
        }
        .padding(24)
        .frame(width: 440)
    }
}
