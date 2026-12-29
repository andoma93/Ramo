import AppKit
import Combine
import Darwin
import SwiftUI
import UniformTypeIdentifiers

enum LocalBackend: String, Encodable {
    case llama, mlx

    func allowed(cpu: Bool, metal: Bool, available: Bool) -> Bool {
        cpu && (!metal || available) && (self == .llama || metal)
    }
}

enum LocalMetalDecode: String, CaseIterable {
    case standard = "Standard MLX"
    case experimental = "Experimental Metal decode"
    case adaptive = "Adaptive Metal decode"
    case mapped = "Mapped Metal"
    case native = "Native Metal"
    case mixed = "Mixed precision"
    case streamlined = "Streamlined Metal"

    static let layerRange = 1...47

    func minimumMiB(layers: Int) -> Int {
        switch self {
        case .streamlined where layers == 0: return 32
        case .mapped, .streamlined: return Self.layerRange.contains(layers) ? 324 * layers + 32 : Int.max
        case .mixed: return 324
        default: return 32
        }
    }
}

enum LocalExpertFile: String {
    case mixed = "ramo"
    case packed = "ramopack"
}

struct LocalStreamlined: Equatable {
    enum Reserve { case off, fixed, dynamic }
    enum ReadPolicy: String, CaseIterable {
        case rows, projections, adaptive

        var explanation: String {
            switch self {
            case .rows: return "Each reader loads one complete expert at a time."
            case .projections: return "When only one expert is missing, readers share its three projections."
            case .adaptive: return "Use fewer readers for small batches of missing experts."
            }
        }
    }

    static let groupRange = 0...8
    static let readerCounts = [1, 2, 4]
    static let hintWindows = [0, 2048, 4096, 8192]
    static let splitRange = 1...8
    static let m5BudgetMiB = 6000
    static let m5Budget = String(m5BudgetMiB)
    static let m5 = LocalStreamlined(reserveRound: false, prefillGuard: false, mappedLayers: 3,
                                     nativeMetal: true, readers: 4)

    var reserveRound = true
    var prefillGuard = true
    var mappedLayers = 0
    var nativeMetal = false {
        didSet { if !nativeMetal { resetReads() } }
    }
    var packedExperts: URL? {
        didSet { if packedExperts == nil { directGroups = 0 } }
    }
    var dynamicReserve = false
    var directGroups = 0
    var readers = 1 {
        didSet { if readers <= 1 { readPolicy = .rows } }
    }
    var splitMin = 1
    var costAware = false
    var readPolicy: ReadPolicy = .rows
    var hintWindow = 0

    mutating func resetReads() {
        readers = 1
        splitMin = 1
        costAware = false
        hintWindow = 0
    }

    var reserve: Reserve {
        get { dynamicReserve ? .dynamic : reserveRound ? .fixed : .off }
        set {
            reserveRound = newValue == .fixed
            dynamicReserve = newValue == .dynamic
        }
    }

    func enabled(asynchronous: Bool) -> Bool {
        let nativeReads = asynchronous && nativeMetal
        guard Self.readerCounts.contains(readers), Self.splitRange.contains(splitMin), Self.hintWindows.contains(hintWindow),
              nativeReads || (readers == 1 && splitMin == 1 && !costAware && hintWindow == 0),
              readPolicy == .rows || (nativeReads && readers > 1),
              !(reserveRound && dynamicReserve), directGroups == 0 || packedExperts != nil else { return false }
        return nativeReads || reserveRound || dynamicReserve || prefillGuard || packedExperts != nil
    }

    // Each group of eight experts costs 20.25 MiB per streamed layer.
    // Add all fractional sizes before rounding up to the nearest MiB.
    private func requiredMiB(forRound: Bool) -> Int {
        guard (0...47).contains(mappedLayers), Self.groupRange.contains(directGroups) else { return Int.max }
        let groups = directGroups + (forRound ? 1 : 0)
        let mapped = 324 * mappedLayers + ((48 - mappedLayers) * groups * 81 + 3) / 4
        return mapped + (forRound ? 0 : 32)
    }

    var minimumMiB: Int { requiredMiB(forRound: false) }
    var roundMiB: Int { max(minimumMiB, requiredMiB(forRound: true)) }
}

struct LocalExpertCache: Equatable {
    let mib: Int
    let asynchronous: Bool
    let adaptive: Bool
    let keepLoaded: Bool
    let decode: LocalMetalDecode
    let mappedLayers: Int?
    let mixedExperts: URL?
    let streamlined: LocalStreamlined?

    static func validSidecarPath(_ file: URL, kind: LocalExpertFile) -> Bool {
        file.isFileURL && file.baseURL == nil && (file.host ?? "").isEmpty &&
            file.path.hasPrefix("/") && !file.path.hasPrefix("//") && !file.path.utf8.contains(0) &&
            file.pathExtension.lowercased() == kind.rawValue
    }

    static func budget(_ text: String) -> Int? {
        guard text.utf8.count <= 5, text.utf8.allSatisfy({ (48...57).contains($0) }),
              let value = Int(text), (32...65_536).contains(value) else { return nil }
        return value
    }

    init?(_ text: String, asynchronous: Bool, adaptive: Bool = false, keepLoaded: Bool = false,
          decode: LocalMetalDecode = .standard, mappedLayers: Int? = nil, mixedExperts: URL? = nil,
          streamlined: LocalStreamlined? = nil) {
        let options = decode == .streamlined ? (streamlined ?? LocalStreamlined()) : nil
        let layers = options?.mappedLayers ?? mappedLayers ?? 0
        let minimum = options?.minimumMiB ?? decode.minimumMiB(layers: layers)
        guard let value = Self.budget(text), value >= minimum,
              (decode == .mapped) == (mappedLayers != nil), (decode == .mixed) == (mixedExperts != nil),
              (decode == .streamlined || streamlined == nil), options?.enabled(asynchronous: asynchronous) != false,
              mixedExperts.map({ Self.validSidecarPath($0, kind: .mixed) }) ?? true,
              options?.packedExperts.map({ Self.validSidecarPath($0, kind: .packed) }) ?? true else { return nil }
        mib = value
        self.asynchronous = asynchronous
        self.adaptive = adaptive
        self.keepLoaded = keepLoaded
        self.decode = decode
        self.mappedLayers = layers == 0 ? nil : layers
        self.mixedExperts = mixedExperts
        self.streamlined = options
    }
}

// A profile is a hint for choosing existing SDK flags. The worker still
// validates the checkpoint tensors, extension ABI and live memory pressure.
enum LocalModelProfile: Equatable {
    case gguf, mlx, qwen30B, otherMoE

    var backend: LocalBackend { self == .gguf ? .llama : .mlx }

    static func classify(_ data: Data) -> Self? {
        guard let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              config["model_file"] == nil || config["model_file"] is NSNull,
              config["auto_map"] == nil || config["auto_map"] is NSNull,
              let context = config["max_position_embeddings"] as? Int, context >= 2048,
              let type = config["model_type"] as? String else { return nil }
        if type == "llama" || type == "qwen3" { return .mlx }
        guard type == "qwen3_moe" else { return nil }
        guard config["num_hidden_layers"] as? Int == 48, config["num_experts"] as? Int == 128,
              config["num_experts_per_tok"] as? Int == 8, config["hidden_size"] as? Int == 2048,
              config["moe_intermediate_size"] as? Int == 768, config["tie_word_embeddings"] as? Bool == false,
              let quant = (config["quantization"] ?? config["quantization_config"]) as? [String: Any],
              quant["bits"] as? Int == 4, quant["group_size"] as? Int == 64,
              quant["mode"] == nil || quant["mode"] as? String == "affine",
              !quant.keys.contains(where: { $0.contains("switch_mlp") }) else { return .otherMoE }
        return .qwen30B
    }

    // Read only a bounded, local metadata file. Never import or launch
    // Python, enumerate environments or open weights to infer capabilities.
    @MainActor static func inspect(_ url: URL) -> Self? {
        if LocalModelRunner.validCheckpoint(url, for: .llama) { return .gguf }
        guard LocalModelRunner.validCheckpoint(url, for: .mlx) else { return nil }
        let file = url.appendingPathComponent("config.json").resolvingSymlinksInPath()
        guard LocalModelRunner.local(file, directory: false) else { return nil }
        let fd = open(file.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { return nil }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
              (1...65_536).contains(info.st_size),
              let data = try? handle.read(upToCount: Int(info.st_size)), data.count == info.st_size else { return nil }
        return classify(data)
    }

    @MainActor static func hasNativeBuild(in environment: URL) -> Bool {
        // Match the CPython and wheel versions required by ramo._native.
        let packages = environment.appendingPathComponent("lib/python3.13/site-packages")
        return ["ramo/_ramo_native.cpython-313-darwin.so", "mlx-0.33.0.dist-info/METADATA",
                "mlx_metal-0.33.0.dist-info/METADATA"].allSatisfy {
            LocalModelRunner.local(packages.appendingPathComponent($0), directory: false)
        }
    }

    func cache(budget: MemoryBudget, native: Bool) -> LocalExpertCache? {
        // Mirror AdaptiveBudget startup headroom. The expert payload is
        // separate from the sharing limit. Leave another GiB for startup.
        guard self == .qwen30B, budget.ceiling > 0 else { return nil }
        let room = budget.availableMiB - max(2048, budget.reserveMiB) - 1024
        let limit = min(LocalStreamlined.m5BudgetMiB, budget.totalMiB / 4, room)
        guard limit >= 32 else { return nil }
        // Use the measured four-reader path only with the optional build
        // and enough room for both the mapped prefix and streamed experts.
        if native && limit >= 5120 {
            var settings = LocalStreamlined.m5
            settings.reserveRound = limit < LocalStreamlined.m5BudgetMiB
            return LocalExpertCache(String(limit), asynchronous: true, adaptive: true,
                                    keepLoaded: true, decode: .streamlined, streamlined: settings)
        }
        return LocalExpertCache(String(limit), asynchronous: true, adaptive: true, keepLoaded: true)
    }
}

struct LocalGeneration: Decodable {
    struct ExpertStats: Decodable {
        let hits, misses, peakBytes, overlapBatches: Int

        enum CodingKeys: String, CodingKey {
            case hits, misses, peakBytes = "peak_bytes", overlapBatches = "overlap_batches"
        }

        func matches(_ cache: LocalExpertCache) -> Bool {
            hits >= 0 && misses >= 0 && (0...cache.mib * 1_048_576).contains(peakBytes) &&
            overlapBatches >= 0 && (overlapBatches == 0 || (cache.asynchronous && cache.streamlined?.splitMin != 8))
        }
    }

    let text: String
    let count: Int
    let ttftMS, decodeTPS: Double?
    let elapsedMS: Double
    let peakBytes: Int?
    let offloaded: Int?
    let expertCache: ExpertStats?
    let generationReadBytes: Int?
    let gapP95MS: Double?
    let activeCacheMiB, requestIndex: Int?

    var hasCacheMeasurements: Bool { generationReadBytes != nil || gapP95MS != nil }

    enum CodingKeys: String, CodingKey {
        case text, count, offloaded
        case ttftMS = "ttft_ms", decodeTPS = "decode_tps", elapsedMS = "elapsed_ms", peakBytes = "peak_bytes"
        case expertCache = "expert_cache"
        case generationReadBytes = "generation_read_bytes", gapP95MS = "gap_p95_ms"
        case activeCacheMiB = "active_cache_mib", requestIndex = "request_index"
    }

    static func parse(_ line: Data, limit: Int, offload: Bool = false, cache: LocalExpertCache? = nil,
                      requestIndex: Int? = nil) -> LocalGeneration? {
        guard line.count <= 1_048_576, line.last == 10, !line.dropLast().contains(10),
              let result = try? JSONDecoder().decode(Self.self, from: line),
              (0...limit).contains(result.count), (result.peakBytes ?? 0) >= 0,
              (result.generationReadBytes ?? 0) >= 0, result.gapP95MS == nil || result.count >= 2,
              result.requestIndex == requestIndex, (requestIndex ?? 1) > 0,
              (cache?.keepLoaded == true) == (requestIndex != nil),
              offload ? (1...65_536).contains(result.offloaded ?? 0) : result.offloaded == nil,
              [result.elapsedMS, result.ttftMS, result.decodeTPS, result.gapP95MS].compactMap({ $0 }).allSatisfy({
                  $0.isFinite && $0 >= 0
              }) else { return nil }
        if let cache {
            guard !offload, result.expertCache?.matches(cache) == true,
                  cache.adaptive ? (32...cache.mib).contains(result.activeCacheMiB ?? 0) :
                    result.activeCacheMiB == nil else { return nil }
        } else if result.expertCache != nil || result.hasCacheMeasurements || result.activeCacheMiB != nil {
            return nil
        }
        return result
    }
}

@MainActor
final class LocalModelRunner: ObservableObject {
    struct Input: Encodable {
        let backend: LocalBackend
        let path, prompt: String
        let limit: Int
        let stream: Bool?
        let gpuLayers: Int?
        let expertCacheMiB: Int?
        let asyncExperts: Bool?
        let adaptiveCache: Bool?
        let experimentalMetal: Bool?
        let adaptiveMetal: Bool?
        let mappedLayers: Int?
        let nativeMetal: Bool?
        let mixedExperts: String?
        let reserveRound, dynamicReserve, prefillGuard: Bool?
        let packedExperts: String?
        let directGroups: Int?
        let readers, splitMin: Int?
        let costAware: Bool?
        let readPolicy: String?
        let hintWindow: Int?

        enum CodingKeys: String, CodingKey {
            case backend, path, prompt, limit, stream
            case gpuLayers = "gpu_layers"
            case expertCacheMiB = "expert_cache_mib", asyncExperts = "async_experts"
            case adaptiveCache = "adaptive_cache"
            case experimentalMetal = "experimental_metal"
            case adaptiveMetal = "adaptive_metal"
            case mappedLayers = "mapped_layers"
            case nativeMetal = "native_metal"
            case mixedExperts = "mixed_experts"
            case reserveRound = "reserve_round"
            case dynamicReserve = "dynamic_reserve"
            case prefillGuard = "prefill_guard"
            case packedExperts = "packed_experts"
            case directGroups = "direct_groups"
            case readers
            case splitMin = "split_min"
            case costAware = "cost_aware"
            case readPolicy = "read_policy"
            case hintWindow = "hint_window"
        }

        init?(backend: LocalBackend, path: String, prompt: String, limit: Int, stream: Bool,
              allowCPU: Bool, allowMetal: Bool, hasMetal: Bool, cache: LocalExpertCache? = nil) {
            guard backend.allowed(cpu: allowCPU, metal: allowMetal, available: hasMetal),
                  !stream || backend == .mlx, cache == nil || stream,
                  (1...128).contains(limit), prompt.utf8.count <= 32768,
                  !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
            self.backend = backend
            self.path = path
            self.prompt = prompt
            self.limit = limit
            self.stream = stream ? true : nil
            self.gpuLayers = backend == .llama && allowMetal ? -1 : nil
            self.expertCacheMiB = cache?.mib
            self.asyncExperts = cache?.asynchronous
            self.adaptiveCache = cache?.adaptive == true ? true : nil
            self.experimentalMetal = cache?.decode == .experimental ? true : nil
            self.adaptiveMetal = cache?.decode == .adaptive ? true : nil
            self.mappedLayers = cache?.mappedLayers
            let options = cache?.streamlined
            self.nativeMetal = cache?.decode == .native || options?.nativeMetal == true ? true : nil
            self.mixedExperts = cache?.mixedExperts?.path
            self.reserveRound = options?.reserveRound == true ? true : nil
            self.dynamicReserve = options?.dynamicReserve == true ? true : nil
            self.prefillGuard = options?.prefillGuard == true ? true : nil
            self.packedExperts = options?.packedExperts?.path
            self.directGroups = (options?.directGroups ?? 0) > 0 ? options?.directGroups : nil
            self.readers = options?.readers == 1 ? nil : options?.readers
            self.splitMin = options?.splitMin == 1 ? nil : options?.splitMin
            self.costAware = options?.costAware == true ? true : nil
            self.readPolicy = options?.readPolicy == .rows ? nil : options?.readPolicy.rawValue
            self.hintWindow = options?.hintWindow == 0 ? nil : options?.hintWindow
        }

        var frame: Data? {
            guard var data = try? JSONEncoder().encode(self), data.count < 65536 else { return nil }
            data.append(10)
            return data
        }
    }

    @Published private(set) var running = false
    @Published private(set) var loaded = false
    @Published private(set) var result: LocalGeneration?
    @Published private(set) var error: String?
    private struct Session {
        let path: String
        let cache: LocalExpertCache
        let writer, reader: FileHandle
        var requests = 0
    }

    private var session: Session?
    private let idleSeconds: TimeInterval
    private let isActive: @MainActor () -> Bool
    private weak var discovery: DiscoveryModel?
    private var child: Process?
    private var watchdog: DispatchWorkItem?
    private var monitors = Set<AnyCancellable>()

    init(idleSeconds: TimeInterval = 120, isActive: @escaping @MainActor () -> Bool = { NSApp?.isActive == true }) {
        self.idleSeconds = min(120, max(0, idleSeconds))
        self.isActive = isActive
    }

    deinit {
        if let child { Self.stop(child) }
    }

    static func local(_ url: URL, directory: Bool) -> Bool {
        guard url.isFileURL, url.path.hasPrefix("/"),
              let info = try? url.resourceValues(forKeys: [.volumeIsLocalKey, .isDirectoryKey,
                                                          .isRegularFileKey, .isUbiquitousItemKey]),
              info.volumeIsLocal == true, info.isUbiquitousItem != true else { return false }
        return directory ? info.isDirectory == true : info.isRegularFile == true
    }

    static func interpreter(in folder: URL) -> URL? {
        guard local(folder, directory: true),
              local(folder.appendingPathComponent("pyvenv.cfg"), directory: false) else { return nil }
        // Python uses this path to locate pyvenv.cfg. Preserve the final symlink.
        let executable = folder.appendingPathComponent("bin/python")
        var directory: ObjCBool = false
        let files = FileManager.default
        guard files.fileExists(atPath: executable.path, isDirectory: &directory), !directory.boolValue,
              files.isExecutableFile(atPath: executable.path) else { return nil }
        return executable
    }

    static func validSidecar(_ file: URL, kind: LocalExpertFile = .mixed) -> Bool {
        guard LocalExpertCache.validSidecarPath(file, kind: kind) else { return false }
        // Refresh resource values in case the selected file changed before approval.
        let current = URL(fileURLWithPath: file.path, isDirectory: false)
        guard local(current, directory: false),
              let info = try? current.resourceValues(forKeys: [.isSymbolicLinkKey, .isAliasFileKey, .isReadableKey]),
              info.isSymbolicLink != true, info.isAliasFile != true, info.isReadable == true else { return false }
        return true
    }

    static func selectionPanel(environment: Bool, folder: Bool, sidecar: LocalExpertFile? = nil,
                               bothFormats: Bool = false) -> NSOpenPanel {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = folder || bothFormats
        panel.canChooseFiles = !folder || bothFormats
        panel.canCreateDirectories = false
        panel.allowsMultipleSelection = false
        panel.canDownloadUbiquitousContents = false
        panel.resolvesAliases = false
        if environment { panel.showsHiddenFiles = true } // Virtual environments often use .venv.
        if !folder, let type = UTType(filenameExtension: sidecar?.rawValue ?? "gguf") {
            panel.allowedContentTypes = bothFormats ? [.folder, type] : [type]
        }
        if bothFormats {
            panel.message = "Select a trusted MLX folder or GGUF file stored on this Mac."
            return panel
        }
        if let sidecar {
            panel.message = "Select a trusted local .\(sidecar.rawValue) file prepared for this checkpoint."
            return panel
        }
        panel.message = environment ? "Select a trusted local Python environment with the matching Ramo SDK installed." :
            (folder ? "Select a trusted local MLX model folder." : "Select one trusted local GGUF model.")
        return panel
    }

    static func validCheckpoint(_ file: URL, for backend: LocalBackend) -> Bool {
        if backend == .mlx { return local(file, directory: true) }
        return file.pathExtension.lowercased() == "gguf" && local(file, directory: false)
    }

    func clear() {
        result = nil
        error = nil
    }

    private static func cacheFailure(_ mode: LocalMetalDecode) -> String {
        switch mode {
        case .streamlined:
            return "Streamlined Metal stopped. Check the cache budget, SDK and any selected expert file or native extension."
        case .native:
            return "Native Metal stopped. Check the offline extension build in this environment and available memory."
        case .mixed:
            return "Mixed precision stopped. Check that the .ramo file matches the model and enough memory is available."
        case .mapped:
            return "Mapped Metal stopped. Try fewer mapped layers or check the available memory."
        default:
            return "Expert cache run failed. Check the Ramo SDK, the streamed Qwen3 MoE model and available memory."
        }
    }

    static func available(_ model: DiscoveryModel) -> Bool {
        model.ready && !model.configuring && !model.hasSessions && model.snapshot?.connecting != true &&
            model.snapshot?.budget?.pauseReason != "pressure"
    }

    func start(model: DiscoveryModel, environment: URL, backend: LocalBackend, checkpoint: URL,
               prompt: String, limit: Int, allowCPU: Bool, allowMetal: Bool, stream: Bool = false,
               cache: LocalExpertCache? = nil) {
        guard child == nil, !model.localRunActive, Self.available(model), isActive() else { return }
        clear()
        if let file = cache?.streamlined?.packedExperts, !Self.validSidecar(file, kind: .packed) {
            error = "Choose a readable .ramopack file stored on this Mac."
            return
        }
        if let file = cache?.mixedExperts, !Self.validSidecar(file) {
            error = "Choose a readable .ramo file stored on this Mac."
            return
        }
        guard let input = Input(backend: backend, path: checkpoint.path, prompt: prompt, limit: limit,
                                stream: stream, allowCPU: allowCPU, allowMetal: allowMetal, hasMetal: model.hasMetal,
                                cache: cache),
              Self.validCheckpoint(checkpoint, for: backend),
              let python = Self.interpreter(in: environment) else {
            error = "Check your selections and approve the resources for this run."
            return
        }
        let offload = input.gpuLayers != nil
        guard let data = input.frame else {
            error = "Shorten the prompt and try again."
            return
        }
        let process = Process(), stdin = Pipe(), stdout = Pipe()
        process.executableURL = python
        process.arguments = ["-I", "-B", "-m", "ramo._desktop"]
        if let cache, cache.keepLoaded {
            process.arguments?.append("--session")
            // Detect an unexpected exit even when no request is in flight.
            process.terminationHandler = { [weak self] task in
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.child === task else { return }
                    self.finish()
                    self.error = Self.cacheFailure(cache.decode)
                }
            }
        }
        process.currentDirectoryURL = URL(fileURLWithPath: "/", isDirectory: true)
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = FileHandle.nullDevice
        var environment = [
            "PATH": "/usr/bin:/bin", "HOME": NSHomeDirectory(), "TMPDIR": NSTemporaryDirectory(),
            "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false", "LANG": "en_US.UTF-8"
        ]
        if backend == .llama && !offload { environment["GGML_METAL_DEVICES"] = "0" }
        process.environment = environment
        let writer = stdin.fileHandleForWriting
        guard fcntl(writer.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
            error = "The private model channel is unavailable."
            return
        }
        do { try process.run() } catch {
            self.error = "Unable to start Python. Check the selected environment."
            return
        }
        child = process
        discovery = model
        let reader = stdout.fileHandleForReading
        if let cache, cache.keepLoaded {
            session = Session(path: input.path, cache: cache, writer: writer, reader: reader)
        }
        model.setLocalRunActive(true)
        // Observe resets directly. SwiftUI can coalesce a reset and the next idle snapshot.
        model.$snapshot.dropFirst().sink { [weak self] value in
            if value == nil || value?.incoming != nil || value?.outgoings.isEmpty != true ||
                value?.connecting == true || value?.budget?.pauseReason == "pressure" {
                self?.cancel()
            }
        }.store(in: &monitors)
        NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)
            .sink { [weak self] _ in self?.cancel() }.store(in: &monitors)
        submit(process, data: data, limit: limit, offload: offload, cache: cache, writer: writer, reader: reader)
    }

    // The loaded worker is the scope of consent. Only the prompt and token
    // limit can vary. Losing the worker requires a fresh, explicit approval.
    func generateAgain(prompt: String, limit: Int) {
        guard loaded, !running, let process = child, let session, let model = discovery,
              model.localRunActive, Self.available(model), isActive() else { return }
        guard let data = Input(backend: .mlx, path: session.path, prompt: prompt, limit: limit, stream: true,
                               allowCPU: true, allowMetal: true, hasMetal: model.hasMetal, cache: session.cache)?.frame else {
            error = "Check your prompt and token limit."
            return
        }
        submit(process, data: data, limit: limit, offload: false, cache: session.cache,
               writer: session.writer, reader: session.reader)
    }

    private func scheduleTimeout(_ process: Process, generating: Bool) {
        watchdog?.cancel()
        let index = session?.requests
        let timer = DispatchWorkItem { [weak self, weak process] in
            guard let self, let process, self.child === process, self.running == generating,
                  self.session?.requests == index else { return }
            self.cancel()
            self.error = generating ? "Generation stopped after three minutes." :
                "The model was unloaded after two minutes of inactivity."
        }
        watchdog = timer
        DispatchQueue.main.asyncAfter(deadline: .now() + (generating ? 180 : idleSeconds), execute: timer)
    }

    private func submit(_ process: Process, data: Data, limit: Int, offload: Bool, cache: LocalExpertCache?,
                        writer: FileHandle, reader: FileHandle) {
        clear()
        running = true
        session?.requests += 1
        let index = session?.requests
        scheduleTimeout(process, generating: true)
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = Self.exchange(input: data, limit: limit, offload: offload, cache: cache,
                                       requestIndex: index, writer: writer, reader: reader)
            if result == nil { Self.stop(process) }
            if index == nil { process.waitUntilExit() }
            DispatchQueue.main.async { [weak self] in
                guard let self, self.child === process, self.session?.requests == index else { return }
                if index != nil, let result, process.isRunning {
                    self.running = false
                    self.loaded = true
                    self.result = result
                    self.scheduleTimeout(process, generating: false)
                    return
                }
                self.finish()
                if index == nil, process.terminationStatus == 0, let result {
                    self.result = result
                } else if offload {
                    self.error = "GPU generation failed. Check Metal support in llama.cpp, available memory and the model."
                } else if let cache {
                    self.error = Self.cacheFailure(cache.decode)
                } else {
                    self.error = "Generation failed. Check the installed Ramo SDK, backend, model and prompt length."
                }
            }
        }
    }

    private nonisolated static func exchange(input: Data, limit: Int, offload: Bool, cache: LocalExpertCache?,
                                             requestIndex: Int?, writer: FileHandle, reader: FileHandle) -> LocalGeneration? {
        defer { if requestIndex == nil { try? reader.close() } }
        do {
            defer { if requestIndex == nil { try? writer.close() } }
            try writer.write(contentsOf: input)
        } catch { return nil }
        var line = Data()
        var bytes = [UInt8](repeating: 0, count: 16384)
        while true {
            let count = Darwin.read(reader.fileDescriptor, &bytes, bytes.count)
            if count == 0 {
                guard requestIndex == nil else { return nil }
                return LocalGeneration.parse(line, limit: limit, offload: offload, cache: cache)
            }
            if count < 0 && errno == EINTR { continue }
            guard count > 0, line.count + count <= 1_048_576 else { return nil }
            line.append(contentsOf: bytes[..<count])
            if let requestIndex, bytes[..<count].contains(10) {
                return LocalGeneration.parse(line, limit: limit, cache: cache, requestIndex: requestIndex)
            }
        }
    }

    // The SDK entry point executes in this single disposable process. Native
    // evaluation may ignore cooperative cancellation until the next token.
    private nonisolated static func stop(_ process: Process) {
        if process.isRunning, process.processIdentifier > 0 {
            _ = Darwin.kill(process.processIdentifier, SIGKILL)
        }
    }

    private func finish() {
        watchdog?.cancel()
        watchdog = nil
        monitors.removeAll()
        child = nil
        session = nil
        loaded = false
        running = false
        discovery?.setLocalRunActive(false)
        discovery = nil
    }

    func cancel() {
        guard let child else { return }
        Self.stop(child)
        finish()
    }
}

@MainActor
struct LocalModelSheet: View {
    @ObservedObject var model: DiscoveryModel
    @StateObject private var runner = LocalModelRunner()
    @Environment(\.dismiss) private var dismiss
    @State private var chooser: NSOpenPanel?
    @State private var environment: URL?
    @State private var checkpoint: URL?
    @State private var profile = LocalModelProfile.gguf
    @State private var nativeBuild = false
    @State private var automatic = true
    @State private var advanced = false
    @State private var showMetrics = false
    @State private var approvedCache: LocalExpertCache?
    @State private var prompt = ""
    @State private var limit = 32
    @State private var allowCPU = false
    @State private var allowMetal = false
    @State private var stream = false
    @State private var cacheEnabled = false
    @State private var cacheBudget = "512"
    @State private var asyncExperts = false
    @State private var adaptiveCache = false
    @State private var decode = LocalMetalDecode.standard
    @State private var mappedLayers = 3
    @State private var mixedExperts: URL?
    @State private var streamlined = LocalStreamlined()
    @State private var keepLoaded = false
    @State private var selectionError: String?

    private var backend: LocalBackend { profile.backend }
    private var reuse: Bool { automatic ? profile == .qwen30B : keepLoaded }

    private var automaticPlan: LocalExpertCache? {
        profile.cache(budget: model.budget, native: nativeBuild)
    }

    private var cache: LocalExpertCache? {
        // After approval only the worker can shrink the active allocation.
        // A live memory update must never authorize a higher ceiling or a
        // switch to the optional extension.
        if automatic { return allowCPU ? approvedCache : automaticPlan }
        guard backend == .mlx, stream, cacheEnabled else { return nil }
        return LocalExpertCache(cacheBudget, asynchronous: asyncExperts, adaptive: adaptiveCache,
                                keepLoaded: keepLoaded, decode: decode,
                                mappedLayers: decode == .mapped ? mappedLayers : nil,
                                mixedExperts: decode == .mixed ? mixedExperts : nil,
                                streamlined: decode == .streamlined ? streamlined : nil)
    }

    private var available: Bool {
        LocalModelRunner.available(model)
    }

    private var automaticIssue: String? {
        guard automatic, checkpoint != nil else { return nil }
        if profile == .otherMoE {
            return "Automatic streaming needs Qwen3 30B A3B 4-bit. Select another model or use manual settings in Advanced."
        }
        if profile == .qwen30B && automaticPlan == nil {
            return "Too little memory for Qwen3 right now. Close unused apps or wait for more memory."
        }
        return nil
    }

    private var canStart: Bool {
        guard available, chooser == nil, selectionError == nil, !runner.running, prompt.utf8.count <= 32768,
              !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        if runner.loaded { return model.localRunActive }
        return !model.localRunActive && environment != nil && checkpoint != nil &&
            backend.allowed(cpu: allowCPU, metal: allowMetal, available: model.hasMetal) &&
            automaticIssue == nil && (automatic || !cacheEnabled || cache != nil)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 15) {
            HStack {
                Text("Local model").font(RamoStyle.title)
                Spacer()
                Label("This Mac only", systemImage: "lock").foregroundStyle(.secondary)
            }
            if let pending = model.pending {
                HStack {
                    Label("A request is waiting.", systemImage: "bell")
                    Spacer()
                    Button("Decline") { model.decline(pending.id) }
                    Button("Review") { model.reviewPending() }.buttonStyle(.borderedProminent)
                }
                .padding(10).background(.teal.opacity(0.10), in: RoundedRectangle(cornerRadius: 9))
            } else if model.pressure || model.snapshot?.budget?.pauseReason == "pressure" {
                Label("Memory pressure is high. Wait before trying again.", systemImage: "memorychip")
                    .foregroundStyle(.orange)
            } else if !available {
                Text("End current requests and sessions before running a local model.").foregroundStyle(.secondary)
            }
            if runner.loaded && !runner.running {
                HStack {
                    Label("Model loaded", systemImage: "checkmark.circle.fill")
                        .font(.headline).foregroundStyle(.tint)
                    Spacer()
                    Text("CPU and Metal approved · Unloads after 2 idle minutes")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if let result = runner.result {
                output(result)
                if let status = runner.error {
                    Text(status).font(.callout).foregroundStyle(.secondary)
                }
            } else if runner.running {
                VStack(spacing: 12) {
                    ProgressView().controlSize(.large)
                    Text("Generating on this Mac…").font(.headline)
                    Text("Ramo stops the process after three minutes.").foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, minHeight: 210)
            } else {
                if runner.loaded {
                    sessionForm
                } else {
                    form
                }
                if let warning = selectionError ?? runner.error ?? (runner.loaded ? nil : automaticIssue) {
                    Label(warning, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                }
            }
            Divider()
            HStack {
                if runner.running {
                    Button(reuse ? "Stop and unload" : "Stop", role: .destructive) { runner.cancel() }
                } else {
                    if runner.result != nil {
                        Button(runner.loaded ? "Next prompt" : "Edit prompt") { runner.clear() }
                    }
                    if runner.loaded {
                        Button("Unload") { runner.cancel() }
                            .help("Release the model and expert cache. Another run requires fresh approval.")
                    }
                }
                Spacer()
                Button("Close") {
                    runner.cancel()
                    dismiss()
                }
                .keyboardShortcut(.cancelAction)
                if !runner.running && runner.result == nil {
                    Button("Generate", action: generate).buttonStyle(.borderedProminent).disabled(!canStart)
                }
            }
        }
        .padding(22).frame(width: 554)
        .onChange(of: available) { _, available in
            if !available { stop() }
        }
        .onChange(of: automatic) { _, _ in clearPermissions() }
        .onChange(of: stream) { _, enabled in
            revokeConsent()
            if !enabled { cacheEnabled = false }
        }
        .onChange(of: cacheEnabled) { _, enabled in
            revokeConsent()
            if !enabled {
                asyncExperts = false
                adaptiveCache = false
                decode = .standard
                resetMode()
                keepLoaded = false
            }
        }
        .onChange(of: decode) { _, _ in
            revokeConsent()
            resetMode()
        }
        .onChange(of: asyncExperts) { _, enabled in
            if !enabled { streamlined.resetReads() }
        }
        .onDisappear { stop() }
    }

    private var form: some View {
        VStack(alignment: .leading, spacing: 14) {
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                selection("Model", url: checkpoint, python: false)
                selection("Python", url: environment, python: true)
            }
            .padding(12)
            .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 10))
            Text("Use a trusted model and Python environment with the matching Ramo SDK. Python runs with your account’s permissions.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            promptEditor
            DisclosureGroup(isExpanded: $advanced) {
                VStack(alignment: .leading, spacing: 8) {
                    Toggle("Choose performance settings automatically", isOn: $automatic)
                    if automatic {
                        if let plan = cache {
                            Text("Adaptive cache up to \(plan.mib.formatted()) MiB · Asynchronous reads" +
                                 (plan.streamlined != nil ? " · Native Metal · 4 readers" : " · MLX"))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    } else if backend == .mlx {
                        ScrollView { streamingOptions.padding(2) }
                            .frame(height: cacheEnabled ? 200 : stream ? 115 : 70)
                    } else if model.hasMetal {
                        Toggle("Use Metal for all GGUF layers", isOn: $allowMetal)
                            .disabled(environment == nil || checkpoint == nil)
                            .onChange(of: allowMetal) { _, _ in allowCPU = false }
                        Text("Requires a Metal build of llama.cpp. All layers share memory with other apps.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 6)
            } label: {
                HStack {
                    Text("Advanced")
                    Spacer()
                    Text(performanceLabel).foregroundStyle(.secondary)
                }
            }
            permissions
        }
        .toggleStyle(.checkbox)
    }

    private var performanceLabel: String {
        if checkpoint == nil { return automatic ? "Automatic" : "Manual" }
        if !automatic { return "Manual · \(backend == .mlx ? "MLX" : "GGUF")" }
        if profile == .gguf { return "Automatic · GGUF on CPU" }
        if profile == .qwen30B { return "Automatic · MLX with adaptive memory" }
        return "Automatic · MLX on Metal"
    }

    private var permissions: some View {
        VStack(alignment: .leading, spacing: 5) {
            let gpu = backend == .mlx || (!automatic && allowMetal)
            let hardware = gpu ? "CPU and Metal GPU" : "CPU"
            Toggle("Allow \(hardware) for this \(reuse ? "session" : "run")", isOn: Binding(
                get: { allowCPU && (backend != .mlx || allowMetal) },
                set: { allowed in
                    approvedCache = automatic && allowed ? automaticPlan : nil
                    allowCPU = allowed
                    if backend == .mlx { allowMetal = allowed }
                }
            ))
            .disabled(!allowCPU && (environment == nil || checkpoint == nil || automaticIssue != nil || selectionError != nil))
            if reuse {
                Text("Reuse the model with a fresh context for each prompt. It unloads when you close this window or after two idle minutes.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private var promptEditor: some View {
        HStack {
            Text("Prompt").font(.headline)
            Text("2,048-token context").font(.caption).foregroundStyle(.secondary)
            Spacer()
            Stepper("Up to \(limit) tokens", value: $limit, in: 1...128).monospacedDigit()
        }
        TextField("Enter a prompt", text: $prompt, axis: .vertical)
            .lineLimit(2...4).textFieldStyle(.roundedBorder).autocorrectionDisabled()
            .accessibilityLabel("Prompt")
        if prompt.utf8.count > 32768 {
            Text("Shorten the prompt to 32 KiB of UTF-8 text.").font(.callout).foregroundStyle(.orange)
        }
    }

    private var modeLabel: String {
        guard decode == .mapped else { return decode.rawValue }
        return mappedLayers == 1 ? "Mapped Metal · 1 layer" : "Mapped Metal · \(mappedLayers) layers"
    }

    private var sessionForm: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(verbatim: checkpoint?.lastPathComponent ?? "MLX").font(.headline)
                    .lineLimit(1).truncationMode(.middle)
                Spacer()
                Text(automatic ? "Automatic" :
                        adaptiveCache ? "Adaptive · Up to \(cacheBudget) MiB" : "Expert cache · \(cacheBudget) MiB")
                    .foregroundStyle(.secondary).fixedSize()
            }
            if decode != .standard {
                Label(modeLabel, systemImage: "cpu").foregroundStyle(.secondary)
                if decode == .mixed { mixedWarning }
                if decode == .streamlined {
                    Text(streamlinedSummary).font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            promptEditor
            Text("Each prompt starts with a fresh context. Unload the model to change the environment or cache settings.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var mixedWarning: some View {
        Label("Mixed precision can change the model’s answers.", systemImage: "exclamationmark.triangle")
            .font(.callout).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
    }

    private var minimumCacheMiB: Int {
        decode == .streamlined ? streamlined.minimumMiB : decode.minimumMiB(layers: mappedLayers)
    }

    private var streamlinedSummary: String {
        var items: [String] = []
        if streamlined.reserveRound { items.append("Fixed reserve") }
        if streamlined.dynamicReserve { items.append("Dynamic reserve") }
        if streamlined.prefillGuard { items.append("Prefill guard") }
        if streamlined.mappedLayers > 0 { items.append("\(streamlined.mappedLayers) mapped") }
        if streamlined.nativeMetal { items.append("Native Metal") }
        if streamlined.readers > 1 { items.append("\(streamlined.readers) parallel reads") }
        if streamlined.readPolicy == .projections { items.append("Parallel projections") }
        if streamlined.readPolicy == .adaptive { items.append("Adaptive reads") }
        if streamlined.hintWindow > 0 { items.append("Skip hints for last \(streamlined.hintWindow.formatted()) rows") }
        if streamlined.splitMin > 1 {
            items.append(streamlined.splitMin == 8 ? "No split" : "Split at \(streamlined.splitMin) misses")
        }
        if streamlined.costAware { items.append("Favor slow loads") }
        if streamlined.packedExperts != nil { items.append("Packed experts") }
        if streamlined.directGroups > 0 { items.append("\(streamlined.directGroups * 8) direct experts per layer") }
        return items.joined(separator: " · ")
    }

    private func expertFile(_ kind: LocalExpertFile) -> some View {
        let file = kind == .mixed ? mixedExperts : streamlined.packedExperts
        return HStack {
            Text(verbatim: file?.lastPathComponent ?? (kind == .mixed ? "No expert file selected" : "Packed experts · Optional"))
                .lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
            Spacer()
            Button("Choose .\(kind.rawValue)…") { choose(python: false, sidecar: kind) }
                .accessibilityLabel(kind == .mixed ? "Choose trusted mixed precision experts" : "Choose trusted packed experts")
            if kind == .packed, file != nil || selectionError != nil {
                Button(file == nil ? "Skip file" : "Remove") {
                    revokeConsent()
                    streamlined.packedExperts = nil
                }
                .help("Run without the packed file. The file stays on disk.")
                .accessibilityLabel("Remove packed experts from this run")
            }
        }
    }

    private var nativeReadOptions: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 12) {
                Picker("Parallel reads", selection: setting($streamlined.readers)) {
                    ForEach(LocalStreamlined.readerCounts, id: \.self) { count in
                        Text("\(count)").tag(count)
                    }
                }
                .pickerStyle(.segmented)
                .help("Choose two or four readers to adjust the read policy.")
                Spacer(minLength: 0)
                Picker("Split at", selection: setting($streamlined.splitMin)) {
                    ForEach(LocalStreamlined.splitRange, id: \.self) { count in
                        Text(count == 8 ? "Never" : count == 1 ? "1 miss" : "\(count) misses").tag(count)
                    }
                }
                .pickerStyle(.menu).fixedSize()
                .accessibilityLabel("Minimum cache misses to split a layer")
            }
            Text(streamlined.splitMin == 8
                 ? "Metal waits for all missing experts before processing the layer."
                 : "At this threshold, Metal can start on cached experts while the rest load.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if streamlined.readers > 1 {
                Picker("Read policy", selection: setting($streamlined.readPolicy)) {
                    ForEach(LocalStreamlined.ReadPolicy.allCases, id: \.self) { policy in
                        Text(policy.rawValue.capitalized).tag(policy)
                    }
                }
                .pickerStyle(.segmented)
                .accessibilityHint(Text(streamlined.readPolicy.explanation))
                Text(streamlined.readPolicy.explanation)
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Picker("Skip repeat hints", selection: setting($streamlined.hintWindow)) {
                ForEach(LocalStreamlined.hintWindows, id: \.self) { count in
                    Text(count == 0 ? "Off" : count.formatted()).tag(count)
                }
            }
            .pickerStyle(.segmented)
            .accessibilityLabel("Recently loaded expert rows to skip for read hints")
            Text(streamlined.hintWindow == 0
                 ? "Choose how many recently loaded expert rows to exclude from read hints."
                 : "Skip read hints for the last \(streamlined.hintWindow.formatted()) rows loaded. Missing weights are still copied.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Toggle("Favor experts that take longer to load", isOn: setting($streamlined.costAware))
                .help("Time each load and use its duration to help decide which experts to keep in the cache.")
        }
    }

    private var streamlinedOptions: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Button("Use M5 test settings") {
                    revokeConsent()
                    cacheBudget = LocalStreamlined.m5Budget
                    adaptiveCache = true
                    asyncExperts = true
                    streamlined = .m5
                }
                .disabled(streamlined == .m5 && asyncExperts && adaptiveCache && cacheBudget == LocalStreamlined.m5Budget)
                .help("Use Native Metal with three mapped layers, four readers and no packed file. CPU and GPU approval are still required.")
                Text("Up to 6,000 MiB · 4 parallel reads")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Picker("Decode reserve", selection: setting($streamlined.reserve)) {
                Text("Off").tag(LocalStreamlined.Reserve.off)
                Text("Fixed").tag(LocalStreamlined.Reserve.fixed)
                Text("Dynamic").tag(LocalStreamlined.Reserve.dynamic)
            }
            .pickerStyle(.segmented)
            .help("Keep room for one decode step either continuously or after repeated cache misses.")
            if streamlined.dynamicReserve {
                Text("Dynamic reserve makes room for new experts when cache misses persist.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if streamlined.reserve != .off, adaptiveCache || (LocalExpertCache.budget(cacheBudget) ?? 0) < streamlined.roundMiB {
                Text("The reserve applies only when the active cache reaches \(streamlined.roundMiB) MiB.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Toggle("Protect cache during prefill", isOn: setting($streamlined.prefillGuard))
                .help("Reduce eviction of cached experts while processing the prompt.")
            expertFile(.packed)
            if streamlined.packedExperts != nil {
                HStack {
                    Stepper("Direct groups \(streamlined.directGroups)", value: setting($streamlined.directGroups),
                            in: LocalStreamlined.groupRange)
                        .monospacedDigit()
                        .help("Each group reads eight packed experts directly and needs 20.25 MiB per streamed layer.")
                    Spacer()
                    Text("\(streamlined.directGroups * 8) experts per streamed layer")
                        .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
            }
            HStack {
                Stepper("Mapped layers \(streamlined.mappedLayers)", value: setting($streamlined.mappedLayers),
                        in: 0...LocalMetalDecode.layerRange.upperBound)
                    .monospacedDigit().help("Zero disables mapping. Each mapped layer needs 324 MiB.")
                Spacer()
                Text("Minimum \(minimumCacheMiB) MiB").monospacedDigit().foregroundStyle(.secondary)
            }
            Toggle("Use Native Metal", isOn: setting($streamlined.nativeMetal))
            if streamlined.nativeMetal {
                Text("Build the optional Metal extension offline in the selected Python environment first.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if asyncExperts {
                    nativeReadOptions
                } else {
                    Text("Turn on asynchronous loading to adjust parallel reads and cache priority.")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            if !streamlined.enabled(asynchronous: asyncExperts) {
                Text("Choose a reserve, prefill protection, a packed file or Native Metal with asynchronous loading.")
                    .foregroundStyle(.orange).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var decodeOptions: some View {
        VStack(alignment: .leading, spacing: 7) {
            Picker("Decoding mode", selection: $decode) {
                ForEach(LocalMetalDecode.allCases, id: \.self) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .pickerStyle(.menu)
            if decode == .mapped {
                HStack {
                    Stepper(mappedLayers == 1 ? "Map 1 layer" : "Map \(mappedLayers) layers",
                            value: setting($mappedLayers), in: LocalMetalDecode.layerRange)
                        .monospacedDigit()
                    Spacer()
                    Text("Minimum \(minimumCacheMiB) MiB")
                        .monospacedDigit().foregroundStyle(.secondary)
                }
            }
            if decode == .mixed {
                mixedWarning
                expertFile(.mixed)
            } else if decode == .streamlined {
                streamlinedOptions
            }
            VStack(alignment: .leading, spacing: 3) {
                Text("Metal modes require Qwen3-30B-A3B 4-bit.").fontWeight(.medium)
                switch decode {
                case .streamlined:
                    Text("An optional .ramopack file keeps the original precision and uses about 15.19 GiB of extra disk space. Choose a trusted file prepared for this model.")
                case .standard:
                    Text("Choose a Metal mode to try additional optimizations on this Mac.")
                case .experimental:
                    Text("Uses experimental kernels for single-token decoding. Performance varies by workload.")
                case .adaptive:
                    Text("Adapts the cache to topic changes and verifies short continuations from this prompt locally.")
                case .mapped:
                    Text("Each mapped layer needs 324 MiB. Leave at least 32 MiB for the other experts.")
                case .native:
                    Text("First build the optional Ramo Metal extension offline in your selected Python environment.")
                case .mixed:
                    Text("Prepare a trusted .ramo file for this model with the Ramo conversion script. Requires at least 324 MiB.")
                }
            }
            .font(.caption).foregroundStyle(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func setting<T>(_ binding: Binding<T>) -> Binding<T> {
        Binding(get: { binding.wrappedValue }, set: {
            revokeConsent()
            binding.wrappedValue = $0
        })
    }

    private var streamingOptions: some View {
        VStack(alignment: .leading, spacing: 8) {
            Toggle("Stream Qwen3 MoE experts from disk", isOn: $stream)
            if stream {
                HStack(spacing: 8) {
                    Toggle("Use a global expert cache", isOn: $cacheEnabled)
                        .help("Share a single cache budget across all expert layers for this run.")
                    Spacer()
                    if cacheEnabled {
                        TextField("MiB", text: setting($cacheBudget))
                            .frame(width: 76).monospacedDigit().multilineTextAlignment(.trailing)
                            .accessibilityLabel("Expert cache size in MiB")
                            .help("Enter 32 to 65,536 MiB.")
                        Text("MiB")
                    }
                }
                if cacheEnabled {
                    Toggle("Keep model loaded between prompts", isOn: setting($keepLoaded))
                    HStack(spacing: 16) {
                        Toggle("Load experts asynchronously", isOn: setting($asyncExperts))
                            .help("Try to read missing experts while computing with cached weights.")
                        Toggle("Adaptive cache", isOn: setting($adaptiveCache))
                            .help("Let Ramo choose a cache size within your limit.")
                    }
                    if adaptiveCache {
                        Text("Ramo can use a smaller cache within your limit. The result shows the active size.")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    Divider()
                    decodeOptions
                    Divider()
                    if let budget = LocalExpertCache.budget(cacheBudget) {
                        if budget < minimumCacheMiB {
                            Text("Increase the cache to at least \(minimumCacheMiB) MiB.")
                                .font(.callout).foregroundStyle(.orange)
                        } else if model.budget.availableMiB > 0 && budget + model.budget.reserveMiB >= model.budget.availableMiB {
                            Label("This cache could leave too little RAM for the model.", systemImage: "exclamationmark.triangle")
                                .font(.callout).foregroundStyle(.orange)
                        }
                    } else {
                        Text("Enter a whole number from 32 to 65,536 MiB.").font(.callout).foregroundStyle(.orange)
                    }
                    Text("Only cached expert weights count toward this limit. Other weights, GPU buffers and reads in progress use extra RAM.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    Text(keepLoaded ?
                         "Reuse weights with a fresh context each time. This session ends when you unload, close, leave it idle for two minutes or encounter memory pressure." :
                         "By default, Ramo unloads the model and its expert cache after each prompt.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                } else {
                    Text("By default, the first half of the expert banks stays in memory.")
                        .font(.callout).foregroundStyle(.secondary)
                }
            } else {
                Text("Streaming can reduce memory use and slow generation.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
        .padding(10).background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 10))
    }

    private func selection(_ title: String, url: URL?, python: Bool) -> some View {
        GridRow {
            Text(title)
            Text(verbatim: url?.lastPathComponent ?? (python ? "Environment folder" :
                    model.hasMetal ? "MLX folder or GGUF file" : "GGUF file"))
                .lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button("Choose…") { choose(python: python) }
                .accessibilityLabel("Choose \(title)")
        }
    }

    private func choose(python: Bool, sidecar: LocalExpertFile? = nil) {
        guard let window = NSApp.keyWindow, chooser == nil, !runner.running, !runner.loaded else { return }
        let panel = LocalModelRunner.selectionPanel(environment: python, folder: python,
                                                    sidecar: sidecar, bothFormats: !python && sidecar == nil && model.hasMetal)
        chooser = panel
        panel.beginSheetModal(for: window) { response in
            chooser = nil
            guard response == .OK, let url = panel.url else { return }
            if let sidecar {
                guard decode == (sidecar == .mixed ? .mixed : .streamlined), cacheEnabled, backend == .mlx else { return }
                revokeConsent()
                if sidecar == .mixed { mixedExperts = nil }
                else { streamlined.packedExperts = nil }
                guard LocalModelRunner.validSidecar(url, kind: sidecar) else {
                    selectionError = "Choose a trusted, readable .\(sidecar.rawValue) file stored on this Mac."
                    return
                }
                if sidecar == .mixed { mixedExperts = url }
                else { streamlined.packedExperts = url }
                return
            }
            clearPermissions()
            if python {
                environment = nil
                nativeBuild = false
                guard LocalModelRunner.interpreter(in: url) != nil else {
                    selectionError = "Choose a local environment containing pyvenv.cfg and executable bin/python."
                    return
                }
                environment = url
                nativeBuild = LocalModelProfile.hasNativeBuild(in: url)
            } else {
                checkpoint = nil
                guard let detected = LocalModelProfile.inspect(url), detected.backend != .mlx || model.hasMetal else {
                    selectionError = model.hasMetal ?
                        "Choose a local GGUF file or a supported MLX folder with config.json (Qwen3, Qwen3 MoE or Llama)." :
                        "Choose a local GGUF file. MLX requires Apple silicon and Metal."
                    return
                }
                profile = detected
                checkpoint = url
            }
        }
    }

    private func revokeConsent() {
        approvedCache = nil
        allowCPU = false
        allowMetal = false
        selectionError = nil
        runner.clear()
    }

    private func resetMode() {
        mappedLayers = 3
        mixedExperts = nil
        streamlined = LocalStreamlined()
    }

    private func clearPermissions() {
        revokeConsent()
        stream = false
        cacheEnabled = false
        cacheBudget = "512"
        asyncExperts = false
        adaptiveCache = false
        decode = .standard
        resetMode()
        keepLoaded = false
    }

    private func generate() {
        guard canStart else { return }
        showMetrics = false
        if runner.loaded {
            runner.generateAgain(prompt: prompt, limit: limit)
            return
        }
        guard let environment, let checkpoint else { return }
        guard LocalModelProfile.inspect(checkpoint) == profile else {
            clearPermissions()
            selectionError = "This model changed. Choose it again to review the settings."
            return
        }
        let chosenCache = cache
        if automatic && profile == .qwen30B && chosenCache == nil { return }
        runner.start(model: model, environment: environment, backend: backend, checkpoint: checkpoint,
                     prompt: prompt, limit: limit, allowCPU: allowCPU, allowMetal: allowMetal,
                     stream: automatic ? chosenCache != nil : stream, cache: chosenCache)
        approvedCache = nil
        allowCPU = false
        allowMetal = false
    }

    private func stop() {
        chooser?.cancel(nil)
        runner.cancel()
        clearPermissions()
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(verbatim: value).fontWeight(.medium).monospacedDigit()
        }
        .accessibilityElement(children: .combine)
    }

    private func output(_ result: LocalGeneration) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Output · \(result.count) tokens").font(.headline)
                Spacer()
                if decode != .standard {
                    Text(modeLabel).font(.caption).foregroundStyle(.secondary)
                }
            }
            ScrollView {
                Text(verbatim: result.text.isEmpty ? "The model returned no text." : result.text)
                    .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(12).frame(height: result.hasCacheMeasurements ? 160 : 200)
            .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
            DisclosureGroup(isExpanded: $showMetrics) {
                metrics(result).padding(.top, 10)
            } label: {
                HStack {
                    Text("Performance")
                    Spacer()
                    if let rate = result.decodeTPS {
                        Text(String(format: "%.1f tokens/s", rate)).monospacedDigit().foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    private func metrics(_ result: LocalGeneration) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                metric("First token", result.ttftMS.map { String(format: "%.1f ms", $0) } ?? "—")
                Spacer()
                metric("Decode", result.decodeTPS.map { String(format: "%.1f tok/s", $0) } ?? "—")
                Spacer()
                metric("Generation", String(format: "%.1f ms", result.elapsedMS))
                if let bytes = result.peakBytes {
                    Spacer()
                    metric("MLX peak", ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .memory))
                        .help("Peak MLX allocations. Excludes mapped files and other process memory.")
                }
                if let layers = result.offloaded {
                    Spacer()
                    metric("GPU layers", String(layers)).help("Layers offloaded by llama.cpp for this run")
                }
            }
            if let stats = result.expertCache {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label(result.requestIndex.map { "Expert cache · Request \($0)" } ?? "Expert cache · This run",
                              systemImage: "memorychip")
                            .font(.system(.headline, design: .rounded)).foregroundStyle(.tint)
                        Spacer()
                        if let active = result.activeCacheMiB {
                            Text("Adaptive · \(active) MiB").monospacedDigit().foregroundStyle(.secondary)
                                .help("Active cache budget for this request, within your chosen limit.")
                        }
                    }
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible(), alignment: .leading),
                                             count: result.hasCacheMeasurements ? 3 : 4), spacing: 8) {
                        metric("Hits", stats.hits.formatted())
                        metric("Misses", stats.misses.formatted())
                        metric("Overlapped batches", stats.overlapBatches.formatted())
                            .help("Batches that overlapped expert loading with computation.")
                        metric(result.requestIndex == nil ? "Peak bytes" : "Session peak", stats.peakBytes.formatted())
                            .help("Maximum expert cache payload in bytes since loading. Hits, misses and overlaps cover this request only.")
                        if let bytes = result.generationReadBytes {
                            metric("Disk reads", bytes == 0 ? "0 B" : ByteCountFormatter.string(
                                fromByteCount: Int64(bytes), countStyle: .file))
                                .help("Disk reads attributed to the model process after loading through final synchronization, including prompt processing.")
                        }
                        if let gap = result.gapP95MS {
                            metric("Token gap p95", String(format: "%.1f ms", gap))
                                .help("95th percentile of the time between consecutive tokens. Excludes the wait for the first token.")
                        }
                    }
                }
                .padding(12).background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 10))
            }
        }
    }
}
