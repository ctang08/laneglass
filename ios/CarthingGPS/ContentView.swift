import Combine
import CoreLocation
import MapKit
import Network
import SwiftUI
import UIKit

struct ContentView: View {
    @AppStorage("macIP") private var macIP = ""
    @AppStorage("useUSB") private var useUSB = true
    @StateObject private var gps = GPSStream()
    @State private var showingPlanner = false
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            Form {
                if useUSB && gps.running {
                    Section("Rear camera") {
                        Text(gps.cameraStatus)
                        if let result = gps.routeStatus {
                            Text(result).font(.footnote).foregroundStyle(.secondary)
                        }
                        if let preview = gps.preview {
                            Image(uiImage: preview)
                                .resizable().scaledToFit().frame(maxHeight: 220)
                                .frame(maxWidth: .infinity)
                        }
                    }
                }
                RouteSection(
                    selection: $gps.route, showingPlanner: $showingPlanner,
                    liveRoute: gps.liveRoute)
                Section("Connection") {
                    Picker("Connection", selection: $useUSB) {
                        Text("USB").tag(true)
                        Text("Wi-Fi").tag(false)
                    }
                    .pickerStyle(.segmented)
                    if useUSB {
                        Text(
                            "Mount in landscape and start streaming. Run the live preview or recorder on your Mac. For live preview, select a destination in Plan a route. The Mac calculates its own OpenStreetMap route."
                        )
                        .font(.subheadline)
                    } else {
                        TextField("Mac IPv4 address", text: $macIP)
                            .keyboardType(.numbersAndPunctuation)
                            .autocorrectionDisabled()
                        LabeledContent("UDP port", value: "10110")
                    }
                }
                .disabled(gps.running)
                Section("GPS") {
                    Text(gps.status)
                    if let fix = gps.latest {
                        LabeledContent("Latitude", value: String(format: "%.6f", fix.coordinate.latitude))
                        LabeledContent("Longitude", value: String(format: "%.6f", fix.coordinate.longitude))
                        LabeledContent("Accuracy", value: String(format: "±%.1f m", fix.horizontalAccuracy))
                        LabeledContent(
                            "Speed",
                            value: fix.speed < 0 ? "—" : String(format: "%.1f mph", fix.speed * 2.23694))
                        LabeledContent(
                            "Course", value: fix.course < 0 ? "—" : String(format: "%.1f°", fix.course))
                        LabeledContent("Last fix") { Text(fix.timestamp, style: .time) }
                    }
                    LabeledContent("GPS fixes sent", value: String(gps.sent))
                }
                Section("Core Motion") {
                    LabeledContent("IMU", value: gps.motionStatus)
                    Text("Mount the phone firmly. Acceleration and rotation follow the phone’s axes.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 8) {
                    Button {
                        if gps.running { gps.stop() } else { gps.start(usb: useUSB, address: macIP) }
                    } label: {
                        Text(gps.running ? "Stop streaming" : "Start streaming")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .tint(gps.running ? .red : .blue)
                    Text(
                        useUSB
                            ? "Keep this app open while streaming."
                            : "Keep this app open and use trusted Wi-Fi."
                    )
                    .foregroundStyle(.secondary)
                    .font(.caption)
                }
                .padding(.horizontal)
                .padding(.vertical, 10)
                .background(.bar)
            }
            .navigationTitle("Carthing GPS")
            .sheet(isPresented: $showingPlanner) {
                RoutePlanner(initial: gps.route) { gps.route = $0 }
            }
            #if DEBUG
                .onAppear {
                    // Allow a device test launched from Xcode with the --usb argument.
                    if CommandLine.arguments.contains("--usb") && !gps.running {
                        useUSB = true
                        gps.start(usb: true, address: "")
                    }
                }
            #endif
            .onChange(of: scenePhase) { _, phase in
                if phase == .background && gps.running { gps.stop() }
            }
        }
    }
}

@MainActor
private final class GPSStream: NSObject, ObservableObject, @preconcurrency CLLocationManagerDelegate {
    @Published var route: RoutePlan? {
        didSet {
            liveRoute = nil
            routeStatus = nil
            if routeRequested, let connection { sendRouteSample(connection) }
            if destinationRequested, let connection { sendDestination(connection) }
        }
    }
    @Published private(set) var routeStatus: String?
    @Published private(set) var liveRoute: MKPolyline?
    private var mapRequest = 0
    private var routeRequested = false
    private var destinationRequested = false
    @Published private(set) var status = "Ready"
    @Published private(set) var latest: CLLocation?
    @Published private(set) var sent = 0
    @Published private(set) var motionStatus = "Idle"
    @Published private(set) var cameraStatus = "Waiting for the Mac to request video"
    @Published private(set) var preview: UIImage?
    private var camera: DriveCamera?
    private let motion = MotionCapture()
    private var pendingMotion = 0
    private enum Destination {
        case usb
        case wifi(IPv4Address)
    }
    @Published private var destination: Destination?
    var running: Bool { destination != nil }

    private let manager = CLLocationManager()
    private var listener: NWListener?
    private var connection: NWConnection?
    private var sequence = 0
    private var started = Date()

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
        manager.distanceFilter = kCLDistanceFilterNone
        manager.pausesLocationUpdatesAutomatically = false
    }

    func start(usb: Bool, address: String) {
        if usb {
            destination = .usb
        } else if let ip = IPv4Address(address.trimmingCharacters(in: .whitespacesAndNewlines)) {
            destination = .wifi(ip)
        } else {
            status = "Enter the Mac’s IPv4 address, for example 192.168.1.42."
            return
        }
        latest = nil
        sent = 0
        sequence = 0
        if manager.authorizationStatus == .notDetermined {
            status = "Waiting for location permission…"
            manager.requestWhenInUseAuthorization()
        } else {
            locationManagerDidChangeAuthorization(manager)
        }
    }

    func stop(_ message: String = "Stopped") {
        stopCamera()
        liveRoute = nil
        routeRequested = false
        destinationRequested = false
        routeStatus = nil
        manager.stopUpdatingLocation()
        motion.stop()
        motionStatus = "Idle"
        listener?.cancel()
        listener = nil
        connection?.cancel()
        connection = nil
        destination = nil
        UIApplication.shared.isIdleTimerDisabled = false
        status = message
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        guard let destination else { return }
        switch manager.authorizationStatus {
        case .authorizedAlways, .authorizedWhenInUse:
            guard listener == nil, connection == nil else { return }
            switch destination {
            case .usb:
                listenForUSB()
            case .wifi(let ip):
                status = "Opening Wi-Fi connection…"
                let parameters = NWParameters.udp
                parameters.requiredInterfaceType = .wifi
                connect(NWConnection(host: .ipv4(ip), port: 10110, using: parameters))
            }
        case .notDetermined:
            break
        default:
            stop("Allow location access in Settings, then try again.")
        }
    }

    private func listenForUSB() {
        // usbmux forwards to the phone's loopback. Never publish GPS on the LAN.
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: 10110)
        parameters.allowLocalEndpointReuse = true
        do {
            let server = try NWListener(using: parameters)
            listener = server
            status = "Starting USB…"
            server.stateUpdateHandler = { [weak self, weak server] state in
                MainActor.assumeIsolated {
                    guard let self, let server, self.listener === server else { return }
                    switch state {
                    case .ready:
                        UIApplication.shared.isIdleTimerDisabled = true
                        if self.connection == nil { self.status = "Waiting for Mac over USB…" }
                    case .failed(let error):
                        self.stop("USB unavailable. \(error.localizedDescription)")
                    default:
                        break
                    }
                }
            }
            server.newConnectionHandler = { [weak self, weak server] link in
                MainActor.assumeIsolated {
                    guard let self, let server, self.listener === server, self.connection == nil else {
                        link.cancel()
                        return
                    }
                    self.connect(link)
                }
            }
            server.start(queue: .main)
        } catch {
            stop("USB unavailable. \(error.localizedDescription)")
        }
    }

    private func disconnectUSB() {
        stopCamera()
        liveRoute = nil
        routeRequested = false
        destinationRequested = false
        routeStatus = nil
        manager.stopUpdatingLocation()
        motion.stop()
        motionStatus = "Waiting for Mac"
        connection?.cancel()
        connection = nil
        status = "Waiting for Mac over USB…"
    }

    private func connect(_ link: NWConnection) {
        routeStatus = nil
        connection = link
        // All Network callbacks below run on the main queue selected at start.
        link.stateUpdateHandler = { [weak self, weak link] state in
            MainActor.assumeIsolated {
                guard let self, let link, self.connection === link else { return }
                switch state {
                case .ready:
                    self.started = Date()
                    self.status = "Waiting for a fresh location…"
                    UIApplication.shared.isIdleTimerDisabled = true
                    self.manager.startUpdatingLocation()
                    self.startMotion(on: link)
                    if self.listener != nil { self.monitorUSB(link) }
                case .waiting:
                    self.motion.stop()
                    self.motionStatus = "Waiting for connection"
                    if self.listener != nil {
                        self.disconnectUSB()
                    } else {
                        self.status = "Check Wi-Fi and Local Network permission in Settings."
                    }
                case .failed(let error):
                    if self.listener != nil {
                        self.disconnectUSB()
                    } else {
                        self.stop(error.localizedDescription)
                    }
                default:
                    break
                }
            }
        }
        link.start(queue: .main)
    }

    private func startMotion(on link: NWConnection) {
        pendingMotion = 0
        motion.start { [weak self, weak link] sample in
            guard let self, let link, self.connection === link, link.state == .ready else { return }
            // Bound buffering on slow links. Sequence numbers expose lost samples.
            guard self.pendingMotion < 50 else { return }
            self.pendingMotion += 1
            var data = sample
            if self.listener != nil { data.append(0x0A) }
            link.send(
                content: data,
                completion: .contentProcessed { [weak self, weak link] error in
                    MainActor.assumeIsolated {
                        guard let self, let link, self.connection === link else { return }
                        self.pendingMotion -= 1
                        if let error {
                            if self.listener != nil {
                                self.disconnectUSB()
                            } else {
                                self.motionStatus = error.localizedDescription
                            }
                        }
                    }
                })
        } report: { [weak self] message in
            self?.motionStatus = message
        }
    }

    private func stopCamera() {
        camera?.stop()
        camera = nil
        preview = nil
        cameraStatus = "Waiting for the Mac to request video"
    }

    private func startCamera(_ link: NWConnection) {
        cameraStatus = "Starting camera… Allow camera access if prompted."
        camera = DriveCamera(link: link, followRotation: destinationRequested) {
            [weak self, weak link] status, jpeg in
            guard let self, let link, self.connection === link else { return }
            self.cameraStatus = status
            self.preview = jpeg.flatMap { UIImage(data: $0) }
        }
        camera?.start()
    }

    private func monitorUSB(_ link: NWConnection) {
        // The live preview subscribes to destination changes independently of video.
        link.receive(minimumIncompleteLength: 1, maximumLength: 1) {
            [weak self, weak link] data, _, eof, error in
            MainActor.assumeIsolated {
                guard let self, let link, self.connection === link else { return }
                guard !eof, error == nil else { return self.disconnectUSB() }
                switch data {
                case Data("D".utf8) where !self.destinationRequested:
                    self.destinationRequested = true
                    self.sendDestination(link)
                case Data("R".utf8) where !self.routeRequested:
                    self.routeRequested = true
                    self.sendRouteSample(link)
                case Data("V".utf8) where self.camera == nil:
                    self.startCamera(link)
                case Data("L".utf8) where self.destinationRequested:
                    self.receiveLiveRoute(link)
                    return
                default:
                    self.disconnectUSB()
                    return
                }
                self.monitorUSB(link)
            }
        }
    }

    // L, four-byte big-endian length, then one JSON message. Never write
    // the incoming line back to route, which would request another plan.
    private func receiveLiveRoute(_ link: NWConnection, size: Int? = nil) {
        let count = size ?? 4
        link.receive(minimumIncompleteLength: count, maximumLength: count) {
            [weak self, weak link] data, _, eof, error in
            MainActor.assumeIsolated {
                guard let self, let link, self.connection === link else { return }
                guard !eof, error == nil, let data, data.count == count else { return self.disconnectUSB() }
                if size == nil {
                    let length = data.reduce(0) { ($0 << 8) | Int($1) }
                    guard (1...262144).contains(length) else { return self.disconnectUSB() }
                    self.receiveLiveRoute(link, size: length)
                    return
                }
                if self.route != nil,
                    let update = try? JSONDecoder().decode(LiveRouteUpdate.self, from: data),
                    update.request == self.mapRequest, let line = update.polyline
                {
                    self.liveRoute = line
                    self.routeStatus =
                        update.rerouted ? "Mac route updated from your location." : "Showing the Mac route."
                }
                self.monitorUSB(link)
            }
        }
    }

    // Only a point goes to the local router. A null point clears the overlay.
    private func sendDestination(_ link: NWConnection) {
        guard listener != nil, link.state == .ready else { return }
        var point: Any = NSNull()
        if let item = route?.destination {
            let coordinate: CLLocationCoordinate2D
            if #available(iOS 26, *) {
                coordinate = item.location.coordinate
            } else {
                coordinate = item.placemark.coordinate
            }
            guard CLLocationCoordinate2DIsValid(coordinate) else {
                return stop("Invalid destination. Choose a different place.")
            }
            point = ["latitude": coordinate.latitude, "longitude": coordinate.longitude]
        }
        mapRequest += 1
        let packet: [String: Any] = [
            "type": "destination", "version": 1, "point": point,
            "map_request": mapRequest,
        ]
        guard var data = try? JSONSerialization.data(withJSONObject: packet) else {
            return stop("Cannot encode the selected destination.")
        }
        data.append(0x0A)
        routeStatus =
            route == nil
            ? "Live preview connected. Plan a route to add a ribbon."
            : "Sharing the destination with the Mac for local routing."
        link.send(
            content: data,
            completion: .contentProcessed { [weak self, weak link] error in
                MainActor.assumeIsolated {
                    guard let self, let link, self.connection === link else { return }
                    if error != nil { self.disconnectUSB() }
                }
            })
    }

    private func sendRouteSample(_ link: NWConnection) {
        guard listener != nil, link.state == .ready else { return }
        let sample = RouteSample(route?.route.polyline)
        guard var data = try? JSONEncoder().encode(sample) else {
            routeStatus = "Couldn’t encode route sample."
            return
        }
        data.append(0x0A)
        link.send(
            content: data,
            completion: .contentProcessed { [weak self, weak link] error in
                MainActor.assumeIsolated {
                    guard let self, let link, self.connection === link else { return }
                    if error != nil {
                        self.routeStatus = "Route sample failed."
                        self.disconnectUSB()
                    } else {
                        self.routeStatus =
                            sample.points.isEmpty
                            ? "No route selected for the USB check."
                            : "Sent \(sample.points.count) route points for the USB check."
                    }
                }
            })
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let link = connection, link.state == .ready else { return }
        for fix in locations {
            guard fix.timestamp >= started, fix.horizontalAccuracy >= 0,
                CLLocationCoordinate2DIsValid(fix.coordinate)
            else { continue }
            latest = fix
            sequence += 1
            guard var data = try? gpsPacket(fix, sequence: sequence) else { continue }
            if listener != nil { data.append(0x0A) }  // One JSON line per TCP fix.
            link.send(
                content: data,
                completion: .contentProcessed { [weak self, weak link] error in
                    MainActor.assumeIsolated {
                        guard let self, let link, self.connection === link else { return }
                        if let error {
                            if self.listener != nil {
                                self.disconnectUSB()
                            } else {
                                self.status = "Send failed. \(error.localizedDescription)"
                            }
                        } else {
                            self.sent += 1
                            self.status =
                                self.manager.accuracyAuthorization == .fullAccuracy
                                ? "Streaming" : "Streaming with reduced accuracy"
                        }
                    }
                })
        }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        guard running else { return }
        if (error as? CLError)?.code == .locationUnknown {
            status = "Searching for a location…"
        } else {
            stop(error.localizedDescription)
        }
    }
}

private func gpsPacket(_ fix: CLLocation, sequence: Int) throws -> Data {
    func reading(_ value: Double) -> Any {
        guard value.isFinite, value >= 0 else { return NSNull() }
        return value
    }
    let packet: [String: Any] = [
        "type": "gps",
        "version": 1,
        "sequence": sequence,
        "timestamp_ms": Int64((fix.timestamp.timeIntervalSince1970 * 1000).rounded()),
        "latitude": fix.coordinate.latitude,
        "longitude": fix.coordinate.longitude,
        "horizontal_accuracy_m": fix.horizontalAccuracy,
        "speed_m_s": reading(fix.speed),
        "course_deg": reading(fix.course),
        "speed_accuracy_m_s": reading(fix.speedAccuracy),
        "course_accuracy_deg": reading(fix.courseAccuracy),
    ]
    return try JSONSerialization.data(withJSONObject: packet)
}
