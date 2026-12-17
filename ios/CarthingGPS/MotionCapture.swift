import CoreMotion
import Foundation

// Each connection starts a new attitude reference. X is arbitrary, Z is vertical.
// These are phone-frame readings, before any vehicle mount calibration.
nonisolated private struct MotionPacket: Encodable {
    let type = "imu"
    let version = 1
    let session: UUID
    var sequence = 0
    let uptime_ns: Int64
    let phone_unix_ns: Int64
    let acceleration_m_s2: [Double]
    let rotation_rad_s: [Double]
    let gravity_m_s2: [Double]
    let quaternion_xyzw: [Double]

    init(_ sample: CMDeviceMotion, session: UUID, bootUnixNS: Int64) {
        self.session = session
        uptime_ns = Int64((sample.timestamp * 1e9).rounded())
        phone_unix_ns = bootUnixNS + uptime_ns
        let a = sample.userAcceleration
        let g = sample.gravity
        let r = sample.rotationRate
        let q = sample.attitude.quaternion
        acceleration_m_s2 = [a.x, a.y, a.z].map { $0 * 9.80665 }
        gravity_m_s2 = [g.x, g.y, g.z].map { $0 * 9.80665 }
        rotation_rad_s = [r.x, r.y, r.z]
        quaternion_xyzw = [q.x, q.y, q.z, q.w]
    }
}

@MainActor
final class MotionCapture {
    private let manager = CMMotionManager()
    private let queue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "Carthing.Motion"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInitiated
        return queue
    }()
    private var activeSession: UUID?
    private var sequence = 0
    private var lastReport: TimeInterval = 0
    private var lastSequence = 0
    private let encoder = JSONEncoder()

    func stop() {
        activeSession = nil
        manager.stopDeviceMotionUpdates()
    }

    func start(
        send: @escaping @MainActor (Data) -> Void,
        report: @escaping @MainActor (String) -> Void
    ) {
        stop()
        guard manager.isDeviceMotionAvailable else {
            report("Unavailable on this device")
            return
        }
        let session = UUID()
        activeSession = session
        sequence = 0
        lastSequence = 0
        lastReport = 0
        // Anchor Core Motion's monotonic sample clock once per connection.
        let bootUnixNS = Int64(
            ((Date().timeIntervalSince1970 - ProcessInfo.processInfo.systemUptime) * 1e9).rounded())
        report("Waiting for samples…")
        manager.deviceMotionUpdateInterval = 1.0 / 100
        manager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) {
            @Sendable [weak self] sample, error in
            let message = error?.localizedDescription
            guard let sample else {
                DispatchQueue.main.async {
                    guard let self, self.activeSession == session else { return }
                    self.stop()
                    report(message ?? "Motion unavailable")
                }
                return
            }
            let timestamp = sample.timestamp
            let reading = MotionPacket(sample, session: session, bootUnixNS: bootUnixNS)
            DispatchQueue.main.async {
                guard let self, self.activeSession == session else { return }
                self.sequence += 1
                var packet = reading
                packet.sequence = self.sequence
                guard let data = try? self.encoder.encode(packet) else { return }
                send(data)
                if self.lastReport == 0 {
                    report("Receiving motion…")
                } else if timestamp - self.lastReport >= 1 {
                    let hz = Double(self.sequence - self.lastSequence) / (timestamp - self.lastReport)
                    report(String(format: "%.1f Hz · %d samples", hz, self.sequence))
                } else {
                    return
                }
                self.lastSequence = self.sequence
                self.lastReport = timestamp
            }
        }
    }
}
