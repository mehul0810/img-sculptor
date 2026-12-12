import Foundation
import Metal
import MetalFX
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import Vision

struct MetalCapabilities: Codable {
    let available: Bool
    let device_name: String
    let has_unified_memory: Bool
    let max_working_set_gb: Double
    let supports_metal3: Bool
    let supports_metal4: Bool
    let supports_metalfx_spatial: Bool
    let supports_metalfx_temporal: Bool
    let supports_vision: Bool
}

struct VisionAnalysisResult: Codable {
    let vision_available: Bool
    let face_detected: Bool
    let body_pose_detected: Bool
    let face_box_norm: [Double]?
    let body_joints_norm: [String: [Double]]
}

func queryCapabilities() -> MetalCapabilities {
    guard let device = MTLCreateSystemDefaultDevice() else {
        return MetalCapabilities(
            available: false,
            device_name: "none",
            has_unified_memory: false,
            max_working_set_gb: 0.0,
            supports_metal3: false,
            supports_metal4: false,
            supports_metalfx_spatial: false,
            supports_metalfx_temporal: false,
            supports_vision: true
        )
    }

    let metal3 = device.supportsFamily(.metal3)
    let metal4: Bool
    if #available(macOS 26.0, *) {
        metal4 = device.supportsFamily(.metal4)
    } else {
        metal4 = false
    }

    let fxSpatial = MTLFXSpatialScalerDescriptor.supportsDevice(device)
    let fxTemporal = MTLFXTemporalScalerDescriptor.supportsDevice(device)
    let gb = Double(device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0)

    return MetalCapabilities(
        available: true,
        device_name: device.name,
        has_unified_memory: device.hasUnifiedMemory,
        max_working_set_gb: (gb * 100.0).rounded() / 100.0,
        supports_metal3: metal3,
        supports_metal4: metal4,
        supports_metalfx_spatial: fxSpatial,
        supports_metalfx_temporal: fxTemporal,
        supports_vision: true
    )
}

func analyzeImageVision(imagePath: String) -> VisionAnalysisResult {
    let url = URL(fileURLWithPath: imagePath)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return VisionAnalysisResult(
            vision_available: false,
            face_detected: false,
            body_pose_detected: false,
            face_box_norm: nil,
            body_joints_norm: [:]
        )
    }

    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    let faceReq = VNDetectFaceRectanglesRequest()
    let poseReq = VNDetectHumanBodyPoseRequest()

    do {
        try handler.perform([faceReq, poseReq])
    } catch {
        return VisionAnalysisResult(
            vision_available: false,
            face_detected: false,
            body_pose_detected: false,
            face_box_norm: nil,
            body_joints_norm: [:]
        )
    }

    var faceBox: [Double]? = nil
    if let f = faceReq.results?.first {
        let bb = f.boundingBox
        faceBox = [
            Double(bb.origin.x),
            Double(bb.origin.y),
            Double(bb.size.width),
            Double(bb.size.height),
        ]
    }

    var joints: [String: [Double]] = [:]
    if let obs = poseReq.results?.first,
       let pts = try? obs.recognizedPoints(.all) {
        for (key, pt) in pts where pt.confidence > 0.25 {
            joints[key.rawValue.rawValue] = [Double(pt.location.x), Double(pt.location.y), Double(pt.confidence)]
        }
    }

    return VisionAnalysisResult(
        vision_available: true,
        face_detected: faceBox != nil,
        body_pose_detected: !joints.isEmpty,
        face_box_norm: faceBox,
        body_joints_norm: joints
    )
}

func upscaleImage(inputPath: String, outputPath: String, outWidth: Int, outHeight: Int) throws {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw NSError(domain: "img_sculptor.metal", code: 1, userInfo: [NSLocalizedDescriptionKey: "No Metal device available"])
    }
    guard MTLFXSpatialScalerDescriptor.supportsDevice(device) else {
        throw NSError(domain: "img_sculptor.metal", code: 2, userInfo: [NSLocalizedDescriptionKey: "MetalFX Spatial Scaler not supported on this device"])
    }

    let inURL = URL(fileURLWithPath: inputPath)
    guard let src = CGImageSourceCreateWithURL(inURL as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw NSError(domain: "img_sculptor.metal", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to load input PNG: \(inputPath)"])
    }

    let inW = cgImg.width
    let inH = cgImg.height
    let bytesPerPixel = 4
    let inBytesPerRow = inW * bytesPerPixel
    var rawIn = [UInt8](repeating: 0, count: inH * inBytesPerRow)

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(
        data: &rawIn,
        width: inW,
        height: inH,
        bitsPerComponent: 8,
        bytesPerRow: inBytesPerRow,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        throw NSError(domain: "img_sculptor.metal", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed to create CGContext"])
    }
    ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: inW, height: inH))

    let inDesc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba8Unorm,
        width: inW,
        height: inH,
        mipmapped: false
    )
    inDesc.usage = [.shaderRead]
    inDesc.storageMode = .shared
    guard let inTex = device.makeTexture(descriptor: inDesc) else {
        throw NSError(domain: "img_sculptor.metal", code: 5, userInfo: [NSLocalizedDescriptionKey: "Failed to create input MTLTexture"])
    }
    inTex.replace(
        region: MTLRegionMake2D(0, 0, inW, inH),
        mipmapLevel: 0,
        withBytes: rawIn,
        bytesPerRow: inBytesPerRow
    )

    let outDesc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba8Unorm,
        width: outWidth,
        height: outHeight,
        mipmapped: false
    )
    outDesc.usage = [.renderTarget, .shaderRead, .shaderWrite]
    outDesc.storageMode = .private
    guard let outTex = device.makeTexture(descriptor: outDesc) else {
        throw NSError(domain: "img_sculptor.metal", code: 6, userInfo: [NSLocalizedDescriptionKey: "Failed to create output MTLTexture"])
    }

    let readbackDesc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba8Unorm,
        width: outWidth,
        height: outHeight,
        mipmapped: false
    )
    readbackDesc.usage = [.shaderRead]
    readbackDesc.storageMode = .shared
    guard let readbackTex = device.makeTexture(descriptor: readbackDesc) else {
        throw NSError(domain: "img_sculptor.metal", code: 7, userInfo: [NSLocalizedDescriptionKey: "Failed to create readback MTLTexture"])
    }

    let scalerDesc = MTLFXSpatialScalerDescriptor()
    scalerDesc.inputWidth = inW
    scalerDesc.inputHeight = inH
    scalerDesc.outputWidth = outWidth
    scalerDesc.outputHeight = outHeight
    scalerDesc.colorTextureFormat = .rgba8Unorm
    scalerDesc.outputTextureFormat = .rgba8Unorm
    scalerDesc.colorProcessingMode = .perceptual

    guard let scaler = scalerDesc.makeSpatialScaler(device: device) else {
        throw NSError(domain: "img_sculptor.metal", code: 8, userInfo: [NSLocalizedDescriptionKey: "Failed to create MTLFXSpatialScaler"])
    }
    scaler.colorTexture = inTex
    scaler.outputTexture = outTex

    guard let queue = device.makeCommandQueue(),
          let cmdBuf = queue.makeCommandBuffer() else {
        throw NSError(domain: "img_sculptor.metal", code: 9, userInfo: [NSLocalizedDescriptionKey: "Failed to create Metal command buffer"])
    }

    scaler.encode(commandBuffer: cmdBuf)

    guard let blit = cmdBuf.makeBlitCommandEncoder() else {
        throw NSError(domain: "img_sculptor.metal", code: 13, userInfo: [NSLocalizedDescriptionKey: "Failed to create readback encoder"])
    }
    do {
        blit.copy(
            from: outTex,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOriginMake(0, 0, 0),
            sourceSize: MTLSizeMake(outWidth, outHeight, 1),
            to: readbackTex,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOriginMake(0, 0, 0)
        )
        blit.endEncoding()
    }

    cmdBuf.commit()
    cmdBuf.waitUntilCompleted()
    guard cmdBuf.status == .completed else {
        throw cmdBuf.error ?? NSError(domain: "img_sculptor.metal", code: 14, userInfo: [NSLocalizedDescriptionKey: "MetalFX command failed"])
    }

    let outBytesPerRow = outWidth * bytesPerPixel
    var rawOut = [UInt8](repeating: 0, count: outHeight * outBytesPerRow)
    readbackTex.getBytes(
        &rawOut,
        bytesPerRow: outBytesPerRow,
        from: MTLRegionMake2D(0, 0, outWidth, outHeight),
        mipmapLevel: 0
    )

    guard let outCtx = CGContext(
        data: &rawOut,
        width: outWidth,
        height: outHeight,
        bitsPerComponent: 8,
        bytesPerRow: outBytesPerRow,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ), let outCG = outCtx.makeImage() else {
        throw NSError(domain: "img_sculptor.metal", code: 10, userInfo: [NSLocalizedDescriptionKey: "Failed to create output CGImage"])
    }

    let outURL = URL(fileURLWithPath: outputPath)
    guard let dest = CGImageDestinationCreateWithURL(outURL as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "img_sculptor.metal", code: 11, userInfo: [NSLocalizedDescriptionKey: "Failed to create PNG destination"])
    }
    CGImageDestinationAddImage(dest, outCG, nil)
    if !CGImageDestinationFinalize(dest) {
        throw NSError(domain: "img_sculptor.metal", code: 12, userInfo: [NSLocalizedDescriptionKey: "Failed to write output PNG"])
    }
}

let args = CommandLine.arguments
if args.count >= 2 && args[1] == "info" {
    let caps = queryCapabilities()
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(caps), let str = String(data: data, encoding: .utf8) {
        print(str)
    }
    exit(0)
} else if args.count == 3 && args[1] == "analyze-image" {
    let res = analyzeImageVision(imagePath: args[2])
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(res), let str = String(data: data, encoding: .utf8) {
        print(str)
    }
    exit(0)
} else if args.count == 6 && args[1] == "upscale" {
    let inPath = args[2]
    let outPath = args[3]
    guard let w = Int(args[4]), let h = Int(args[5]), w > 0, h > 0 else {
        fputs("Invalid output dimensions\n", stderr)
        exit(1)
    }
    do {
        try upscaleImage(inputPath: inPath, outputPath: outPath, outWidth: w, outHeight: h)
        print("{\"status\":\"ok\",\"backend\":\"MetalFX\",\"width\":\(w),\"height\":\(h)}")
        exit(0)
    } catch {
        fputs("MetalFX error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
} else {
    fputs("Usage:\n  img-sculptor-metal info\n  img-sculptor-metal analyze-image <img.png>\n  img-sculptor-metal upscale <in.png> <out.png> <width> <height>\n", stderr)
    exit(1)
}
