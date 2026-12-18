import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Network
import simd

// One instance per USB recording. All mutable capture state lives on queue.
// Frames and sensor lines share one TCP stream, with one send per message.
nonisolated final class DriveCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
    @unchecked Sendable
{
    private let queue = DispatchQueue(
        label: "Carthing.Camera", qos: .userInitiated, autoreleaseFrequency: .workItem)
    private let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private let followRotation: Bool
    private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
    private var observation: NSKeyValueObservation?
    private let link: NWConnection
    private let report: @MainActor @Sendable (String, Data?) -> Void
    private var bootUnixNS: Int64 = 0
    private var sequence = 0
    private var pending = 0
    private var lastPreview: Int64 = 0
    private var stopped = false

    init(
        link: NWConnection, followRotation: Bool,
        report: @escaping @MainActor @Sendable (String, Data?) -> Void
    ) {
        self.followRotation = followRotation
        self.link = link
        self.report = report
    }

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self else { return }
            self.queue.async {
                guard !self.stopped else { return }
                guard granted else {
                    return self.fail("Allow Camera access for Carthing GPS in Settings and retry.")
                }
                self.configure()
            }
        }
    }

    func stop() {
        queue.async { self.shutdown() }
    }

    private func shutdown() {
        stopped = true
        observation?.invalidate()
        observation = nil
        rotationCoordinator = nil
        output.setSampleBufferDelegate(nil, queue: nil)
        if session.isRunning { session.stopRunning() }
    }

    private func fail(_ message: String) {
        guard !stopped else { return }
        link.send(content: Data("!camera \(message)\n".utf8), completion: .idempotent)
        Task { @MainActor in report(message, nil) }
        shutdown()
    }

    private func configure() {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
            let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input)
        else { return fail("Rear camera unavailable.") }
        session.addInput(input)
        guard session.canSetSessionPreset(.hd1280x720), session.canAddOutput(output)
        else { return fail("Cannot configure 720p video.") }
        session.sessionPreset = .hd1280x720
        output.alwaysDiscardsLateVideoFrames = true
        session.addOutput(output)
        guard let connection = output.connection(with: .video) else { return fail("No video connection.") }
        // Recorded clips keep fixed dimensions. Only a live preview follows the mount.
        let rotation = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
        let angle = rotation.videoRotationAngleForHorizonLevelCapture
        guard connection.isVideoRotationAngleSupported(angle) else {
            return fail("Unsupported camera angle.")
        }
        connection.videoRotationAngle = angle
        if followRotation {
            rotationCoordinator = rotation
            observation = rotation.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) {
                [weak self] _, change in
                guard let angle = change.newValue else { return }
                self?.queue.async { [weak self] in
                    guard let self, !self.stopped, let video = self.output.connection(with: .video),
                        video.isVideoRotationAngleSupported(angle)
                    else { return }
                    video.videoRotationAngle = angle
                }
            }
        }
        if connection.isVideoStabilizationSupported { connection.preferredVideoStabilizationMode = .off }
        if connection.isCameraIntrinsicMatrixDeliverySupported {
            connection.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
        guard
            device.activeFormat.videoSupportedFrameRateRanges.contains(where: {
                $0.minFrameRate <= 30 && $0.maxFrameRate >= 30
            })
        else { return fail("Camera does not support 30 fps.") }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
        } catch {
            return fail("Cannot configure the camera frame rate.")
        }
        output.setSampleBufferDelegate(self, queue: queue)
        session.startRunning()
        guard session.isRunning else { return fail("Camera failed to start. Close other camera apps.") }
        bootUnixNS = Int64(
            ((Date().timeIntervalSince1970 - ProcessInfo.processInfo.systemUptime) * 1e9).rounded())
    }

    func captureOutput(
        _ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        sequence += 1
    }

    func captureOutput(
        _ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        sequence += 1
        guard !stopped, pending < 3 else { return }
        guard let buffer = sampleBuffer.imageBuffer, let clock = session.synchronizationClock
        else { return fail("Missing camera buffer or clock.") }
        let pts = clock.convertTime(sampleBuffer.presentationTimeStamp, to: CMClockGetHostTimeClock())
        guard pts.isNumeric else { return fail("Invalid camera timestamp.") }
        let uptime = pts.convertScale(1_000_000_000, method: .default).value
        let quality = CIImageRepresentationOption(
            rawValue: kCGImageDestinationLossyCompressionQuality as String)
        guard
            let jpeg = context.jpegRepresentation(
                of: CIImage(cvPixelBuffer: buffer),
                colorSpace: colorSpace, options: [quality: 0.85])
        else { return fail("Cannot encode camera frame.") }
        // Optional metadata on the same send as the JPEG. Older recorders
        // ignore unknown JSON lines and still parse the original JPEG header.
        var message = Data()
        if let data = CMGetAttachment(
            sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil
        ) as? Data, data.count == MemoryLayout<simd_float3x3>.size {
            var matrix = matrix_identity_float3x3
            _ = withUnsafeMutableBytes(of: &matrix) { data.copyBytes(to: $0) }
            let k = matrix.columns
            let fields: [String: Any] = [
                "type": "camera", "version": 1, "sequence": sequence, "uptime_ns": uptime,
                "intrinsics_px": [k.0.x, k.1.y, k.2.x, k.2.y],
                "rotation_deg": connection.videoRotationAngle,
            ]
            if let line = try? JSONSerialization.data(withJSONObject: fields) {
                message.append(line)
                message.append(10)
            }
        }
        message.append(Data("@jpeg \(jpeg.count) \(sequence) \(uptime) \(bootUnixNS + uptime)\n".utf8))
        message.append(jpeg)
        pending += 1
        link.send(
            content: message,
            completion: .contentProcessed { [weak self] error in
                guard let self else { return }
                self.queue.async {
                    self.pending -= 1
                    if error != nil { self.shutdown() }
                }
            })
        if uptime - lastPreview >= 250_000_000 {
            lastPreview = uptime
            let status = "Streaming · frame \(sequence)"
            Task { @MainActor in report(status, jpeg) }
        }
    }
}
