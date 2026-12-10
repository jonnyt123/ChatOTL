import AppKit
import CoreGraphics
import Foundation

guard CommandLine.arguments.count == 3,
      let source = NSImage(contentsOfFile: CommandLine.arguments[1]) else {
    fatalError("Usage: swift prepare-icon.swift source.png output.png")
}
var rect = CGRect(origin: .zero, size: source.size)
guard let cgImage = source.cgImage(forProposedRect: &rect, context: nil, hints: nil),
      let context = CGContext(data: nil, width: 1024, height: 1024, bitsPerComponent: 8,
                              bytesPerRow: 4096, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
    fatalError("Unable to create app icon")
}
context.setFillColor(CGColor(srgbRed: 0.04, green: 0.06, blue: 0.09, alpha: 1))
context.fill(CGRect(x: 0, y: 0, width: 1024, height: 1024))
context.interpolationQuality = .high
let scale = min(1024.0 / CGFloat(cgImage.width), 1024.0 / CGFloat(cgImage.height))
let w = CGFloat(cgImage.width) * scale
let h = CGFloat(cgImage.height) * scale
context.draw(cgImage, in: CGRect(x: (1024-w)/2, y: (1024-h)/2, width: w, height: h))
guard let image = context.makeImage(),
      let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else {
    fatalError("Unable to encode app icon")
}
try png.write(to: URL(fileURLWithPath: CommandLine.arguments[2]), options: .atomic)
