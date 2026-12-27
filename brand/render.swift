// Render the original vector artwork with macOS system frameworks.
// Run from the repository root with: swift brand/render.swift
import AppKit

let directory = URL(fileURLWithPath: "brand", isDirectory: true)
let source = directory.appendingPathComponent("Ramo.svg")
guard let image = NSImage(contentsOf: source) else { fatalError("Cannot load Ramo.svg") }

func png(_ pixels: Int, inset: CGFloat = 0) throws -> Data {
    guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                                        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
          let context = NSGraphicsContext(bitmapImageRep: bitmap) else { fatalError("Cannot create icon") }
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = context
    context.imageInterpolation = .high
    let frame = CGRect(x: 0, y: 0, width: pixels, height: pixels)
    image.draw(in: frame.insetBy(dx: inset, dy: inset), from: .zero, operation: .copy, fraction: 1)
    NSGraphicsContext.restoreGraphicsState()
    guard let data = bitmap.representation(using: .png, properties: [:]) else { fatalError("Cannot encode PNG") }
    return data
}

func little<T: FixedWidthInteger>(_ number: T) -> Data {
    var value = number.littleEndian
    return withUnsafeBytes(of: &value) { Data($0) }
}

try png(1024).write(to: directory.appendingPathComponent("Ramo.png"))
try png(128).write(to: directory.appendingPathComponent("Mark.png"))
let sizes = [16, 24, 32, 48, 64, 128, 256]
var icon = Data([0, 0, 1, 0, UInt8(sizes.count), 0])
var payload = Data()
for size in sizes {
    let entry = try png(size)
    let side = UInt8(size % 256)
    icon.append(contentsOf: [side, side, 0, 0, 1, 0, 32, 0])
    icon.append(little(UInt32(entry.count)))
    icon.append(little(UInt32(6 + sizes.count * 16 + payload.count)))
    payload.append(entry)
}
icon.append(payload)
try icon.write(to: directory.appendingPathComponent("Ramo.ico"))

let temp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".iconset")
try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: false)
defer { try? FileManager.default.removeItem(at: temp) }
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = size * scale
        let name = "icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
        try png(pixels, inset: round(CGFloat(pixels) * 0.09765625)).write(to: temp.appendingPathComponent(name))
    }
}
let tool = Process()
tool.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
tool.arguments = ["-c", "icns", temp.path, "-o", directory.appendingPathComponent("Ramo.icns").path]
try tool.run()
tool.waitUntilExit()
guard tool.terminationStatus == 0 else { fatalError("Cannot create macOS icon") }
